"""P3B Controlled End-to-End Latency & Accuracy Benchmark (`G6_p3b_fast_3core` vs P3A `G5_routed_v2`).

Measures the exact combined impact of all 6 P3B latency optimizations on sealed `test_p1` (`n=48`)
and sealed D2 `CampusSim` WorldState oracle (`n=36`):
1. DEV-calibrated CPU Cross-Encoder (`max_candidates=8, max_length=192, query_aware_window=True`)
2. Persistent HTTP keep-alive connection pooling (`httpx.AsyncClient` shared across turns)
3. Dynamic high-confidence evidence pruning (`max_chunks=2, max_chars=2400` when logit>=6.5 & margin>=3.0)
4. Upgraded Fast Core (`nvidia/nemotron-3.5-super-vl:free` with native `response_format=json_object`)
5. Zero-latency Verbatim Substring NLI Fast-Path + Risk-Selective NLI (`nli_mode="fast_and_high_risk"`)
6. Cross-Model Independent NLI + NLI-Triggered Fast -> Primary Escalation (`enable_nli_escalation=True`)
7. Warm VersionedAnswerCache repeat-query latency proof (< 5 ms).

All OpenRouter calls are strictly `:free`-only locked (`OPENROUTER_REQUIRE_FREE_ONLY=True`).
"""
from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.contracts import (
    AnswerEnvelope,
    AnswerStatus,
    Chunk,
    ProviderInfo,
    ScopeValue,
)
from app.rag.nli_verifier import SemanticEntailmentVerifier
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.openrouter import (
    DEFAULT_OPENROUTER_AUX_MODEL,
    DEFAULT_OPENROUTER_CORE_MODEL,
    DEFAULT_OPENROUTER_FAST_JSON_MODEL,
    DEFAULT_OPENROUTER_FAST_MODEL,
    OpenRouterProvider,
)
from app.rag.retrievers.dense import DenseRetriever, create_pinned_e5_small_embedder
from app.rag.retrievers.reranker import create_fast_mmarco_reranker
from app.rag.router import RouterConfig
from app.storage.bundle import validate_bundle
from benchmarks.uit_rag_bench.run_p1_suite import (
    ONNX_VARIANT,
    _collect_planned_queries,
    _prepare_dense_for_corpus,
)
from benchmarks.uit_rag_bench.run_p3a_suite import _build_cached_restorer, _percentiles
from benchmarks.uit_rag_bench.runner import _load_jsonl
from benchmarks.uit_rag_bench.scorer import score_end_to_end_run

CONCURRENCY = 3
PACING_SECONDS = 0.20


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _extract_e2e_latencies_from_predictions(pred_path: Path) -> Dict[str, Optional[float]]:
    if not pred_path.exists():
        return {"n": 0, "p50": None, "p95": None, "mean": None}
    rows = _load_jsonl(pred_path)
    return _percentiles([r["elapsed_ms"] for r in rows if r.get("elapsed_ms") is not None])


async def _run_p3b_fast_arm(
    *,
    run_id: str,
    arm_label: str,
    chunks: Sequence[Chunk],
    queries_path: Path,
    gold_path: Path,
    split: str,
    corpus_version: str,
    dataset_id: str,
    dense_ret: DenseRetriever,
    reranker: Any,
    restorer: Any,
    shared_http: httpx.AsyncClient,
    runs_root: Path,
) -> Dict[str, Any]:
    run_dir = runs_root / run_id
    man_path = run_dir / "run_manifest.json"
    if man_path.exists():
        print(f"  [Resume] Loaded completed P3B arm checkpoint: {run_id}")
        return json.loads(man_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    queries = [q for q in _load_jsonl(queries_path) if q.get("split") == split]
    pred_path = run_dir / "predictions.jsonl"

    snap = build_snapshot_from_chunks(
        chunks,
        corpus_version=corpus_version,
        bundle_id=dataset_id,
        accent_alias_weight=0.25,
        enable_tfidf=True,
        dense_retriever=dense_ret,
    )

    # Pre-warm reranker once BEFORE timing individual queries (realistic production serving!)
    reranker._ensure_loaded()

    sem = asyncio.Semaphore(CONCURRENCY)
    done_counter = {"n": 0}
    router_cfg = RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0)

    async def _eval_one(idx_q: int, q: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            primary_prov = OpenRouterProvider(
                model_id=DEFAULT_OPENROUTER_CORE_MODEL,
                mode="grounded_structured",
                max_tokens=1400,
                timeout_seconds=45.0,
                max_retries=3,
                http_client=shared_http,
            )
            fast_prov = OpenRouterProvider(
                model_id=DEFAULT_OPENROUTER_FAST_JSON_MODEL,
                mode="grounded_structured",
                use_json_response_format=True,
                max_tokens=1400,
                timeout_seconds=40.0,
                max_retries=3,
                http_client=shared_http,
            )
            # Cross-model independent NLI judges: Super-VL judges 550B; Lightning judges Super-VL!
            nli_main = SemanticEntailmentVerifier(
                model_id=DEFAULT_OPENROUTER_AUX_MODEL,
                use_json_response_format=True,
                enforce_reject_unsupported=True,
                enable_verbatim_fast_path=True,
                min_budget_seconds=5.0,
                timeout_seconds=20.0,
                max_retries=2,
                http_client=shared_http,
            )
            nli_sec = SemanticEntailmentVerifier(
                model_id=DEFAULT_OPENROUTER_FAST_MODEL,
                use_json_response_format=False,
                enforce_reject_unsupported=True,
                enable_verbatim_fast_path=True,
                min_budget_seconds=5.0,
                timeout_seconds=20.0,
                max_retries=2,
                http_client=shared_http,
            )
            orch = RagOrchestrator(
                snapshot=snap,
                provider=primary_prov,
                fast_provider=fast_prov,
                router_config=router_cfg,
                reranker=reranker,
                diacritic_restorer=restorer,
                skip_reranker_on_unaccented=True,
                enable_private_refusal=True,
                enable_self_repair=True,
                nli_verifier=nli_main,
                secondary_nli_verifier=nli_sec,
                nli_mode="fast_and_high_risk",
                enable_nli_escalation=True,
                enable_dynamic_pruning=True,
                pruning_min_logit=6.5,
                pruning_min_margin=3.0,
                min_repair_budget_seconds=6.0,
                concurrency_limit=2,
                request_deadline_seconds=65.0,
            )

            sid, tok = None, None
            history = q.get("history") or []
            if history:
                created = orch.session_store.create_session()
                sid, tok = created.session_id, created.owner_token
                for idx_h, turn in enumerate(history):
                    lease = orch.session_store.acquire_turn_lease(
                        session_id=sid,
                        owner_token=tok,
                        client_request_id=f"hist-{q['qid']}-{idx_h}",
                        request_body_for_hash={"q": turn.get("question", "")},
                    )
                    hist_env = AnswerEnvelope(
                        request_id=f"hist-req-{idx_h}",
                        turn_id=lease.turn_id,
                        status=AnswerStatus.ANSWERED,
                        answer=str(turn.get("answer", "")),
                        scope=[q.get("scope", "uit")],
                        as_of_date=q.get("as_of_date", "2026-12-05"),
                        corpus_version=corpus_version,
                        provider=ProviderInfo(mode="fixture_history", fixture_only=True),
                        trace_id=f"hist-trc-{idx_h}",
                    )
                    orch.session_store.commit_turn(
                        lease=lease,
                        question=str(turn.get("question", "")),
                        envelope=hist_env,
                        client_request_id=f"hist-{q['qid']}-{idx_h}",
                        request_body_for_hash={"q": turn.get("question", "")},
                    )

            t0 = time.perf_counter()
            try:
                env = await orch.handle_chat(
                    message=q["text"],
                    scope=ScopeValue(q.get("scope", "auto")),
                    session_id=sid,
                    owner_token=tok,
                    as_of_date=q.get("as_of_date"),
                )
            except Exception as exc:
                env = AnswerEnvelope(
                    request_id=f"err-{idx_q}",
                    turn_id=f"err-{idx_q}",
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    answer=f"Provider error: {type(exc).__name__}",
                    scope=[q.get("scope", "uit")],
                    as_of_date=q.get("as_of_date", "2026-12-05"),
                    corpus_version=corpus_version,
                    provider=primary_prov.describe(),
                    warnings=[f"provider_error:{type(exc).__name__}"],
                    trace_id=f"err-{idx_q}",
                )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            timings = dict(orch.last_turn_timings)

            tel = None
            if fast_prov.last_telemetry is not None and primary_prov.last_telemetry is None:
                tel = fast_prov.last_telemetry
            elif primary_prov.last_telemetry is not None:
                tel = primary_prov.last_telemetry
            elif fast_prov.last_telemetry is not None:
                tel = fast_prov.last_telemetry

            nli_tel = nli_main.last_telemetry or nli_sec.last_telemetry
            route_tier = "fast" if orch.metrics["route_fast"] > 0 else ("primary" if orch.metrics["route_primary"] > 0 else "single")

            row = {
                "qid": q["qid"],
                "family_id": q["family_id"],
                "category": q.get("category"),
                "variant": q.get("variant"),
                "run_id": run_id,
                "status": env.status.value,
                "freshness_state": env.freshness_state.value,
                "answer": env.answer,
                "claims": [c.model_dump(mode="json") for c in env.claims],
                "citations": [c.model_dump(mode="json") for c in env.citations],
                "cited_chunk_ids": [c.chunk_id for c in env.citations],
                "warnings": list(env.warnings),
                "provider_mode": env.provider.mode,
                "provider_model": env.provider.model,
                "route_tier": route_tier,
                "dynamic_pruned": orch.metrics["dynamic_pruned_turns"],
                "self_repair_attempted": orch.metrics["self_repair_attempted"],
                "self_repair_succeeded": orch.metrics["self_repair_succeeded"],
                "nli_escalations": orch.metrics["nli_escalations"],
                "nli_checked": bool(nli_tel and nli_tel.checked),
                "nli_verbatim_fast_path": nli_tel.claims_verbatim_fast_path if nli_tel else 0,
                "nli_supported": nli_tel.claims_supported if nli_tel else 0,
                "nli_partial": nli_tel.claims_partial if nli_tel else 0,
                "nli_unsupported": nli_tel.claims_unsupported if nli_tel else 0,
                "ttft_ms": tel.ttft_ms if tel else None,
                "gen_total_ms": tel.total_ms if tel else None,
                "rerank_ms": timings.get("rerank_ms"),
                "nli_ms": timings.get("nli_ms"),
                "timings_ms": timings,
                "elapsed_ms": elapsed,
            }

            done_counter["n"] += 1
            if done_counter["n"] % 12 == 0 or done_counter["n"] == len(queries):
                print(
                    f"    [{arm_label}] {done_counter['n']}/{len(queries)} done "
                    f"(tier={route_tier}, pruned={row['dynamic_pruned']}, rerank={row['rerank_ms']}ms, "
                    f"ttft={row['ttft_ms']}ms, e2e={elapsed}ms)"
                )
            await asyncio.sleep(PACING_SECONDS)
            return {"idx": idx_q, "row": row}

    raw_results = await asyncio.gather(*[_eval_one(i, q) for i, q in enumerate(queries)])
    raw_results.sort(key=lambda x: x["idx"])
    predictions = [r["row"] for r in raw_results]

    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    scored = score_end_to_end_run(run_dir=run_dir, gold_path=gold_path, split=split)
    route_fast_n = sum(1 for r in predictions if r["route_tier"] == "fast")
    route_primary_n = sum(1 for r in predictions if r["route_tier"] == "primary")
    routed_total = route_fast_n + route_primary_n

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "arm_name": arm_label,
        "dataset_id": dataset_id,
        "split": split,
        "corpus_version": corpus_version,
        "code_commit": _git_commit(),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "config": {
            "primary_model": DEFAULT_OPENROUTER_CORE_MODEL,
            "fast_model": DEFAULT_OPENROUTER_FAST_JSON_MODEL,
            "fast_use_json_response_format": True,
            "nli_primary_judge": DEFAULT_OPENROUTER_AUX_MODEL,
            "nli_secondary_judge": DEFAULT_OPENROUTER_FAST_MODEL,
            "nli_mode": "fast_and_high_risk",
            "enable_nli_escalation": True,
            "enable_dynamic_pruning": True,
            "reranker": reranker.reranker_id,
            "pooled_http": True,
            "require_free_only": True,
        },
        "telemetry": {
            "e2e_elapsed_ms": _percentiles([r["elapsed_ms"] for r in predictions]),
            "rerank_ms": _percentiles([r["rerank_ms"] for r in predictions if r.get("rerank_ms") is not None and r["rerank_ms"] > 0]),
            "ttft_ms": _percentiles([r["ttft_ms"] for r in predictions if r.get("ttft_ms") is not None]),
            "gen_total_ms": _percentiles([r["gen_total_ms"] for r in predictions if r.get("gen_total_ms") is not None]),
            "nli_ms": _percentiles([r["nli_ms"] for r in predictions if r.get("nli_ms") is not None]),
            "route_fast_count": route_fast_n,
            "route_primary_count": route_primary_n,
            "route_fast_share": round(route_fast_n / routed_total, 4) if routed_total else 0.0,
            "dynamic_pruned_turns": sum(r["dynamic_pruned"] for r in predictions),
            "self_repair_attempted": sum(r["self_repair_attempted"] for r in predictions),
            "self_repair_succeeded": sum(r["self_repair_succeeded"] for r in predictions),
            "nli_escalations": sum(r["nli_escalations"] for r in predictions),
            "nli_verbatim_fast_path_claims": sum(r["nli_verbatim_fast_path"] for r in predictions),
            "nli_claims_supported": sum(r["nli_supported"] for r in predictions),
            "nli_claims_partial": sum(r["nli_partial"] for r in predictions),
            "nli_claims_unsupported": sum(r["nli_unsupported"] for r in predictions),
        },
        "metrics": scored["metrics"],
        "denominators": scored["denominators"],
        "error_counts": scored["error_counts"],
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


async def _run_warm_cache_proof(
    chunks: Sequence[Chunk],
    corpus_version: str,
    dense_ret: DenseRetriever,
    reranker: Any,
    shared_http: httpx.AsyncClient,
) -> Dict[str, Any]:
    """Measure true repeat-query warm cache hit latency (must be < 5 ms & preserve routed model provenance)."""
    snap = build_snapshot_from_chunks(chunks, corpus_version=corpus_version, bundle_id="cache_proof", dense_retriever=dense_ret)
    orch = RagOrchestrator(
        snapshot=snap,
        provider=OpenRouterProvider(model_id=DEFAULT_OPENROUTER_CORE_MODEL, http_client=shared_http),
        fast_provider=OpenRouterProvider(
            model_id=DEFAULT_OPENROUTER_FAST_JSON_MODEL, use_json_response_format=True, http_client=shared_http
        ),
        reranker=reranker,
        router_config=RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0),
        enable_dynamic_pruning=True,
        request_deadline_seconds=45.0,
    )
    q = "Trường Đại học Công nghệ Thông tin được thành lập vào ngày tháng năm nào?"
    t0 = time.perf_counter()
    env_miss = await orch.handle_chat(message=q, scope=ScopeValue.UIT)
    miss_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    hit_lats: List[float] = []
    hit_models: List[str] = []
    hit_statuses: List[str] = []
    for _ in range(5):
        t1 = time.perf_counter()
        env_hit = await orch.handle_chat(message=q, scope=ScopeValue.UIT)
        hit_lats.append(round((time.perf_counter() - t1) * 1000.0, 3))
        hit_models.append(env_hit.provider.model)
        hit_statuses.append(env_hit.cache_status)

    return {
        "miss_ms": miss_ms,
        "miss_status": env_miss.status.value,
        "miss_model": env_miss.provider.model,
        "hit_latency_ms": _percentiles(hit_lats),
        "all_hits": all(s == "hit" for s in hit_statuses),
        "model_provenance_preserved": all(m == env_miss.provider.model for m in hit_models),
    }


async def main() -> None:
    runs_root = ROOT / "runs"
    vcache_dir = ROOT / "data" / "v2" / "runtime" / "vector_cache"
    d1_man, d1_chunks, _ = validate_bundle(ROOT / "data" / "v2" / "bundles" / "legacy_official_v1")
    d1_p1_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_rag_bench_p1"
    d2_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"
    d2_chunks = [Chunk(**r) for r in _load_jsonl(d2_dir / "corpus_chunks.jsonl")]
    d2_ver = json.loads((d2_dir / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]

    restorer, seed_map = _build_cached_restorer()
    print(f"Seeded GuardedDiacriticRestorer with {len(seed_map)} verified restorations.")

    # Step 1: Pre-encode queries with E5-small, then close E5 (single-model residency!)
    print("=== Preparing Pre-Encoded E5-small Dense Retrievers ===")
    d1_qtexts = set(_collect_planned_queries([(d1_p1_dir / "queries.jsonl", "test_p1")]))
    d1_qtexts.add("Trường Đại học Công nghệ Thông tin được thành lập vào ngày tháng năm nào?")
    d2_qtexts = set(_collect_planned_queries([(d2_dir / "queries.jsonl", "test")]))
    for q in _load_jsonl(d1_p1_dir / "queries.jsonl"):
        if q.get("split") == "test_p1" and q.get("variant") == "no_accent":
            dr = restorer.restore(q["text"])
            if dr.restoration_applied:
                d1_qtexts.add(dr.restored)
    for q in _load_jsonl(d2_dir / "queries.jsonl"):
        if q.get("split") == "test" and q.get("variant") == "no_accent":
            dr = restorer.restore(q["text"])
            if dr.restoration_applied:
                d2_qtexts.add(dr.restored)

    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    d1_dense, _, _ = _prepare_dense_for_corpus(chunks=d1_chunks, query_texts=sorted(d1_qtexts), cache_dir=vcache_dir, e5_embedder=e5)
    d2_dense, _, _ = _prepare_dense_for_corpus(chunks=d2_chunks, query_texts=sorted(d2_qtexts), cache_dir=vcache_dir, e5_embedder=e5)
    e5.close()

    # Step 2: Load FAST DEV-calibrated mMiniLMv2 (max_candidates=8, max_length=192, query_aware_window=True)
    print("=== Loading Fast DEV-Calibrated mMiniLMv2 (max_c=8, max_l=192, window=True) + Pooled HTTP ===")
    fast_ce = create_fast_mmarco_reranker(
        onnx_variant=ONNX_VARIANT,
        max_candidates=8,
        max_length=192,
        batch_size=8,
        local_files_only=True,
    )
    shared_http = httpx.AsyncClient(
        limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=30.0),
        timeout=httpx.Timeout(45.0),
    )

    try:
        print("=== Exp P3B-1: G6v2 Fast 3-Core (Post-RT-P3B Fixes) on Sealed test_p1 (n=48) ===")
        g6_test_p1 = await _run_p3b_fast_arm(
            run_id="p3b_g6v2_fast_3core_test_p1",
            arm_label="G6v2_p3b_fast_3core_test_p1",
            chunks=d1_chunks,
            queries_path=d1_p1_dir / "queries.jsonl",
            gold_path=d1_p1_dir / "gold.jsonl",
            split="test_p1",
            corpus_version=d1_man.corpus_version,
            dataset_id="uit_rag_bench_p1",
            dense_ret=d1_dense,
            reranker=fast_ce,
            restorer=restorer,
            shared_http=shared_http,
            runs_root=runs_root,
        )

        print("=== Exp P3B-2: G6v2 Fast 3-Core (Post-RT-P3B Fixes) on Sealed D2 Oracle (n=36) ===")
        g6_d2 = await _run_p3b_fast_arm(
            run_id="p3b_g6v2_fast_3core_d2",
            arm_label="G6v2_p3b_fast_3core_d2",
            chunks=d2_chunks,
            queries_path=d2_dir / "queries.jsonl",
            gold_path=d2_dir / "gold.jsonl",
            split="test",
            corpus_version=d2_ver,
            dataset_id="campussim_p0",
            dense_ret=d2_dense,
            reranker=fast_ce,
            restorer=restorer,
            shared_http=shared_http,
            runs_root=runs_root,
        )

        print("=== Exp P3B-3: Warm Repeat-Query Cache Hit Proof ===")
        cache_proof = await _run_warm_cache_proof(d1_chunks, d1_man.corpus_version, d1_dense, fast_ce, shared_http)
        print("  WARM CACHE PROOF:", cache_proof)
    finally:
        fast_ce.close()
        await shared_http.aclose()

    # Compare directly against P3A G5_routed_v2 E2E wall-clock latencies
    p3a_t1_e2e = _extract_e2e_latencies_from_predictions(runs_root / "p3a_g5_routed_v2_test_p1" / "predictions.jsonl")
    p3a_d2_e2e = _extract_e2e_latencies_from_predictions(runs_root / "p3a_g5_routed_v2_d2" / "predictions.jsonl")
    p3a_t1_man = json.loads((runs_root / "p3a_g5_routed_v2_test_p1" / "run_manifest.json").read_text(encoding="utf-8"))
    p3a_d2_man = json.loads((runs_root / "p3a_g5_routed_v2_d2" / "run_manifest.json").read_text(encoding="utf-8"))

    def _speedup(before: Optional[float], after: Optional[float]) -> Optional[float]:
        if before and after and after > 0:
            return round(before / after, 2)
        return None

    summary = {
        "schema_version": "2.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": _git_commit(),
        "before_vs_after_test_p1": {
            "before_p3a_g5_routed": {
                "strict_task_success": p3a_t1_man["metrics"]["strict_task_success"],
                "unanswerable_far": p3a_t1_man["metrics"]["unanswerable_false_answer_rate"],
                "e2e_elapsed_ms": p3a_t1_e2e,
                "gen_total_ms": p3a_t1_man["telemetry"]["gen_total_ms"],
                "ttft_ms": p3a_t1_man["telemetry"]["ttft_ms"],
            },
            "after_p3b_g6_fast_3core": g6_test_p1,
            "e2e_p50_speedup": _speedup(p3a_t1_e2e["p50"], g6_test_p1["telemetry"]["e2e_elapsed_ms"]["p50"]),
            "e2e_p95_speedup": _speedup(p3a_t1_e2e["p95"], g6_test_p1["telemetry"]["e2e_elapsed_ms"]["p95"]),
        },
        "before_vs_after_d2_oracle": {
            "before_p3a_g5_routed": {
                "strict_task_success": p3a_d2_man["metrics"]["strict_task_success"],
                "unanswerable_far": p3a_d2_man["metrics"]["unanswerable_false_answer_rate"],
                "e2e_elapsed_ms": p3a_d2_e2e,
                "gen_total_ms": p3a_d2_man["telemetry"]["gen_total_ms"],
                "ttft_ms": p3a_d2_man["telemetry"]["ttft_ms"],
            },
            "after_p3b_g6_fast_3core": g6_d2,
            "e2e_p50_speedup": _speedup(p3a_d2_e2e["p50"], g6_d2["telemetry"]["e2e_elapsed_ms"]["p50"]),
            "e2e_p95_speedup": _speedup(p3a_d2_e2e["p95"], g6_d2["telemetry"]["e2e_elapsed_ms"]["p95"]),
        },
        "warm_cache_proof": cache_proof,
    }
    out_path = ROOT / "benchmarks" / "reports" / "p3b_latency_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print("\n================ P3B BEFORE vs AFTER LATENCY SUMMARY ================")
    for name, blk in [
        ("test_p1 (n=48)", summary["before_vs_after_test_p1"]),
        ("D2 Oracle (n=36)", summary["before_vs_after_d2_oracle"]),
    ]:
        b = blk["before_p3a_g5_routed"]
        a = blk["after_p3b_g6_fast_3core"]
        at = a["telemetry"]
        am = a["metrics"]
        print(
            f"  {name}:\n"
            f"    E2E p50 : {b['e2e_elapsed_ms']['p50']} ms -> {at['e2e_elapsed_ms']['p50']} ms ({blk['e2e_p50_speedup']}x)\n"
            f"    E2E p95 : {b['e2e_elapsed_ms']['p95']} ms -> {at['e2e_elapsed_ms']['p95']} ms ({blk['e2e_p95_speedup']}x)\n"
            f"    Rerank  : p50={at['rerank_ms']['p50']} ms | p95={at['rerank_ms']['p95']} ms\n"
            f"    TTFT/Gen: ttft_p50={at['ttft_ms']['p50']} ms | gen_p50={at['gen_total_ms']['p50']} ms | gen_p95={at['gen_total_ms']['p95']} ms\n"
            f"    Quality : strict {b['strict_task_success']:.4f} -> {am['strict_task_success']:.4f} | "
            f"FAR={am['unanswerable_false_answer_rate']:.4f} | cite={am['citation_structural_validity']:.4f} | "
            f"fast={at['route_fast_share']*100:.1f}% | pruned={at['dynamic_pruned_turns']} | "
            f"nli_esc={at['nli_escalations']} | verbatim_nli={at['nli_verbatim_fast_path_claims']}"
        )
    print(f"  Warm Cache Hit: miss={cache_proof['miss_ms']}ms -> hit p50={cache_proof['hit_latency_ms']['p50']}ms (model_preserved={cache_proof['model_provenance_preserved']})")
    print(f"Saved P3B latency summary -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
