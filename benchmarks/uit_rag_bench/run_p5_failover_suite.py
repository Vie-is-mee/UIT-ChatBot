"""P5 Production-Parity Failover Benchmark (`G7_p5_failover`) on sealed `test_p1` (n=48) and D2 (n=36).

Unlike P3B, which built its providers inline, this suite builds the generation stack with
`app.rag.providers.factory.build_openrouter_stack`, the same function `app.main` uses in serving.
One stack (and one set of per-model circuit breakers) is shared across all queries of an arm,
exactly as in a long-running server process.

Arms:
- `G7_p5_failover_<split>`: live OpenRouter `:free` models behind the failover chain, under whatever
  upstream health holds at run time (recorded per query as `served_by`).
- `G7_p5_all_llm_down_<split>`: every LLM member forced to fail, so each answer comes from the local
  extractive fallback. Measures the degraded mode: coverage and, above all, false-answer rate.

Thresholds and prompts were not tuned on these sealed splits.
"""
from __future__ import annotations

import asyncio
import collections
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.config import settings
from app.core.contracts import AnswerEnvelope, AnswerStatus, Chunk, ProviderInfo, ScopeValue
from app.core.errors import ProviderUnavailableError
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.factory import build_openrouter_stack
from app.rag.retrievers.dense import DenseRetriever, create_pinned_e5_small_embedder
from app.rag.retrievers.reranker import create_fast_mmarco_reranker
from app.rag.router import RouterConfig
from app.storage.bundle import validate_bundle
from benchmarks.uit_rag_bench.run_p1_suite import ONNX_VARIANT, _collect_planned_queries, _prepare_dense_for_corpus
from benchmarks.uit_rag_bench.run_p3a_suite import _build_cached_restorer, _percentiles
from benchmarks.uit_rag_bench.run_p3b_latency_suite import _git_commit
from benchmarks.uit_rag_bench.runner import _load_jsonl
from benchmarks.uit_rag_bench.scorer import score_end_to_end_run

CONCURRENCY = 3
PACING_SECONDS = 0.20
REQUEST_DEADLINE_SECONDS = 45.0  # production value (render.yaml)


class _ForcedOutage:
    """Wraps a provider so every call fails like a stalled upstream (no network call is made)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def describe(self) -> ProviderInfo:
        return self._inner.describe()

    async def generate(self, *a, **kw):
        raise ProviderUnavailableError("timeout:ReadTimeout:first_token_timeout(forced)")

    async def repair(self, *a, **kw):
        raise ProviderUnavailableError("timeout:ReadTimeout:first_token_timeout(forced)")


async def _run_arm(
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
    member_wrapper: Optional[Callable[[Any], Any]] = None,
    degraded_gate: Optional[float] = None,
) -> Dict[str, Any]:
    run_dir = runs_root / run_id
    man_path = run_dir / "run_manifest.json"
    if man_path.exists():
        print(f"  [Resume] Loaded completed P5 arm checkpoint: {run_id}")
        return json.loads(man_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    queries = [q for q in _load_jsonl(queries_path) if q.get("split") == split]

    snap = build_snapshot_from_chunks(
        chunks, corpus_version=corpus_version, bundle_id=dataset_id,
        accent_alias_weight=0.25, enable_tfidf=True, dense_retriever=dense_ret,
    )
    reranker._ensure_loaded()
    stack = build_openrouter_stack(shared_http, member_wrapper=member_wrapper)
    router_cfg = RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0, allow_fast_without_ce_logit=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    done = {"n": 0}

    async def _eval_one(idx_q: int, q: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            orch = RagOrchestrator(
                snapshot=snap,
                provider=stack.primary,
                fast_provider=stack.fast,
                router_config=router_cfg,
                reranker=reranker,
                diacritic_restorer=restorer,
                skip_reranker_on_unaccented=True,
                enable_private_refusal=True,
                enable_self_repair=True,
                nli_verifier=stack.nli_main,
                secondary_nli_verifier=stack.nli_secondary,
                nli_mode="fast_and_high_risk",
                enable_nli_escalation=True,
                enable_dynamic_pruning=True,
                pruning_min_logit=6.5,
                pruning_min_margin=3.0,
                degraded_min_rerank_logit=degraded_gate,
                concurrency_limit=2,
                request_deadline_seconds=REQUEST_DEADLINE_SECONDS,
            )
            sid, tok = None, None
            history = q.get("history") or []
            if history:
                created = orch.session_store.create_session()
                sid, tok = created.session_id, created.owner_token
                for idx_h, turn in enumerate(history):
                    lease = orch.session_store.acquire_turn_lease(
                        session_id=sid, owner_token=tok, client_request_id=f"hist-{q['qid']}-{idx_h}",
                        request_body_for_hash={"q": turn.get("question", "")},
                    )
                    orch.session_store.commit_turn(
                        lease=lease,
                        question=str(turn.get("question", "")),
                        envelope=AnswerEnvelope(
                            request_id=f"hist-req-{idx_h}", turn_id=lease.turn_id, status=AnswerStatus.ANSWERED,
                            answer=str(turn.get("answer", "")), scope=[q.get("scope", "uit")],
                            as_of_date=q.get("as_of_date", "2026-12-05"), corpus_version=corpus_version,
                            provider=ProviderInfo(mode="fixture_history", fixture_only=True), trace_id=f"hist-trc-{idx_h}",
                        ),
                        client_request_id=f"hist-{q['qid']}-{idx_h}",
                        request_body_for_hash={"q": turn.get("question", "")},
                    )
            t0 = time.perf_counter()
            error = None
            try:
                env = await orch.handle_chat(
                    message=q["text"], scope=ScopeValue(q.get("scope", "auto")),
                    session_id=sid, owner_token=tok, as_of_date=q.get("as_of_date"),
                )
            except Exception as exc:  # recorded, scored as a non-answer
                error = type(exc).__name__
                env = AnswerEnvelope(
                    request_id=f"err-{idx_q}", turn_id=f"err-{idx_q}", status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    answer=f"Provider error: {error}", scope=[q.get("scope", "uit")],
                    as_of_date=q.get("as_of_date", "2026-12-05"), corpus_version=corpus_version,
                    provider=stack.primary.describe(), warnings=[f"provider_error:{error}"], trace_id=f"err-{idx_q}",
                )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            served = env.provider.model or env.provider.provider_id or env.provider.mode
            row = {
                "qid": q["qid"], "family_id": q["family_id"], "category": q.get("category"), "variant": q.get("variant"),
                "run_id": run_id, "status": env.status.value, "freshness_state": env.freshness_state.value,
                "answer": env.answer, "claims": [c.model_dump(mode="json") for c in env.claims],
                "citations": [c.model_dump(mode="json") for c in env.citations],
                "cited_chunk_ids": [c.chunk_id for c in env.citations], "warnings": list(env.warnings),
                "provider_mode": env.provider.mode, "provider_model": env.provider.model,
                "served_by": served, "degraded": bool(env.provider.degraded), "error": error,
                "route_tier": (env.telemetry.route_tier if env.telemetry else None),
                "ttft_ms": (env.telemetry.ttft_ms if env.telemetry else None), "elapsed_ms": elapsed,
                "top_rerank_logit": (env.telemetry.top_rerank_logit if env.telemetry else None),
            }
            done["n"] += 1
            if done["n"] % 12 == 0 or done["n"] == len(queries):
                print(f"    [{arm_label}] {done['n']}/{len(queries)} (served_by={served}, e2e={elapsed}ms) breakers={stack.primary.health()}")
            await asyncio.sleep(PACING_SECONDS)
            return {"idx": idx_q, "row": row}

    raw = await asyncio.gather(*[_eval_one(i, q) for i, q in enumerate(queries)])
    raw.sort(key=lambda x: x["idx"])
    preds = [r["row"] for r in raw]
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    scored = score_end_to_end_run(run_dir=run_dir, gold_path=gold_path, split=split)
    manifest = {
        "schema_version": "2.0", "run_id": run_id, "arm_name": arm_label, "dataset_id": dataset_id, "split": split,
        "corpus_version": corpus_version, "code_commit": _git_commit(), "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "config": {
            "stack": "app.rag.providers.factory.build_openrouter_stack (identical to serving)",
            "forced_outage": member_wrapper is not None,
            "degraded_min_rerank_logit": degraded_gate,
            "first_token_timeout_s": settings.LLM_FIRST_TOKEN_TIMEOUT_SECONDS,
            "attempt_timeout_s": settings.LLM_ATTEMPT_TIMEOUT_SECONDS,
            "breaker_cooldown_s": settings.LLM_BREAKER_COOLDOWN_SECONDS,
            "request_deadline_s": REQUEST_DEADLINE_SECONDS,
            "reranker": reranker.reranker_id, "require_free_only": True,
        },
        "telemetry": {
            "e2e_elapsed_ms": _percentiles([r["elapsed_ms"] for r in preds]),
            "ttft_ms": _percentiles([r["ttft_ms"] for r in preds if r.get("ttft_ms") is not None]),
            "served_by": dict(collections.Counter(r["served_by"] for r in preds)),
            "degraded_answers": sum(r["degraded"] for r in preds),
            "errors": dict(collections.Counter(r["error"] for r in preds if r["error"])),
            "deadline_exceeded": sum(1 for r in preds if r["error"] and "Budget" in r["error"]),
            "final_breaker_state": stack.primary.health(),
        },
        "metrics": scored["metrics"], "denominators": scored["denominators"], "error_counts": scored["error_counts"],
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


async def main() -> None:
    runs_root = ROOT / "runs"
    vcache_dir = ROOT / "data" / "v2" / "runtime" / "vector_cache"
    d1_man, d1_chunks, _ = validate_bundle(ROOT / "data" / "v2" / "bundles" / "legacy_official_v1")
    d1_p1_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_rag_bench_p1"
    d2_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"
    d2_chunks = [Chunk(**r) for r in _load_jsonl(d2_dir / "corpus_chunks.jsonl")]
    d2_ver = json.loads((d2_dir / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]

    restorer, _seed = _build_cached_restorer()
    d1_q = set(_collect_planned_queries([(d1_p1_dir / "queries.jsonl", "test_p1")]))
    d2_q = set(_collect_planned_queries([(d2_dir / "queries.jsonl", "test")]))
    for path, split, bag in ((d1_p1_dir / "queries.jsonl", "test_p1", d1_q), (d2_dir / "queries.jsonl", "test", d2_q)):
        for q in _load_jsonl(path):
            if q.get("split") == split and q.get("variant") == "no_accent":
                dr = restorer.restore(q["text"])
                if dr.restoration_applied:
                    bag.add(dr.restored)
    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    d1_dense, _, _ = _prepare_dense_for_corpus(chunks=d1_chunks, query_texts=sorted(d1_q), cache_dir=vcache_dir, e5_embedder=e5)
    d2_dense, _, _ = _prepare_dense_for_corpus(chunks=d2_chunks, query_texts=sorted(d2_q), cache_dir=vcache_dir, e5_embedder=e5)
    e5.close()
    ce = create_fast_mmarco_reranker(onnx_variant=ONNX_VARIANT, max_candidates=8, max_length=192, batch_size=8, local_files_only=True)
    shared_http = httpx.AsyncClient(
        limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=30.0),
        timeout=httpx.Timeout(40.0),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    common_d1 = dict(chunks=d1_chunks, queries_path=d1_p1_dir / "queries.jsonl", gold_path=d1_p1_dir / "gold.jsonl",
                     split="test_p1", corpus_version=d1_man.corpus_version, dataset_id="uit_rag_bench_p1",
                     dense_ret=d1_dense, reranker=ce, restorer=restorer, shared_http=shared_http, runs_root=runs_root)
    common_d2 = dict(chunks=d2_chunks, queries_path=d2_dir / "queries.jsonl", gold_path=d2_dir / "gold.jsonl",
                     split="test", corpus_version=d2_ver, dataset_id="campussim_p0",
                     dense_ret=d2_dense, reranker=ce, restorer=restorer, shared_http=shared_http, runs_root=runs_root)
    results: Dict[str, Any] = {}
    try:
        print("=== P5-1: failover stack, live OpenRouter, sealed test_p1 ===")
        results["g7_test_p1"] = await _run_arm(run_id=f"p5_g7_failover_test_p1_{stamp}", arm_label="G7_p5_failover_test_p1",
                                               degraded_gate=settings.LLM_DEGRADED_MIN_RERANK_LOGIT, **common_d1)
        print("=== P5-2: failover stack, live OpenRouter, sealed D2 ===")
        results["g7_d2"] = await _run_arm(run_id=f"p5_g7_failover_d2_{stamp}", arm_label="G7_p5_failover_d2",
                                          degraded_gate=settings.LLM_DEGRADED_MIN_RERANK_LOGIT, **common_d2)
        print("=== P5-3: all LLMs down (forced), sealed test_p1 ===")
        results["down_test_p1"] = await _run_arm(run_id=f"p5_all_llm_down_test_p1_gated_{stamp}", arm_label="G7_p5_all_llm_down_test_p1",
                                                 member_wrapper=_ForcedOutage, degraded_gate=settings.LLM_DEGRADED_MIN_RERANK_LOGIT, **common_d1)
        print("=== P5-4: all LLMs down (forced), sealed D2 ===")
        results["down_d2"] = await _run_arm(run_id=f"p5_all_llm_down_d2_gated_{stamp}", arm_label="G7_p5_all_llm_down_d2",
                                            member_wrapper=_ForcedOutage, degraded_gate=settings.LLM_DEGRADED_MIN_RERANK_LOGIT, **common_d2)
        for name, rid in (("down_test_p1_nogate", f"p5_all_llm_down_test_p1_{stamp}"), ("down_d2_nogate", f"p5_all_llm_down_d2_{stamp}")):
            mp = runs_root / rid / "run_manifest.json"
            if mp.exists():
                results[name] = json.loads(mp.read_text(encoding="utf-8"))
    finally:
        ce.close()
        await shared_http.aclose()

    keys = ("strict_task_success", "answerable_coverage", "unanswerable_false_answer_rate", "citation_structural_validity", "availability")
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": _git_commit(),
        "arms": {
            name: {
                "run_id": m["run_id"],
                "metrics": {k: m["metrics"].get(k) for k in keys},
                "denominators": m["denominators"],
                "telemetry": m["telemetry"],
            }
            for name, m in results.items()
        },
    }
    out = ROOT / "benchmarks" / "reports" / "p5_failover_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary["arms"], ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    asyncio.run(main())
