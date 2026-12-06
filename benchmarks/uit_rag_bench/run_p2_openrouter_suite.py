"""P2 Controlled OpenRouter Free-Model Suite: Diacritic Recovery + G2/G3 Ablations + 16-Case LLM Security + Native TTFT.

Strict Scientific & Cost-Safety Protocol:
- Hard `:free`-only lock enforced on every OpenRouter call (`OPENROUTER_REQUIRE_FREE_ONLY=True`).
- Primary Core: `nvidia/nemotron-3-ultra-550b-a55b:free` (550B MoE, 55B active, 1M ctx, 0/0 pricing).
- Fast Secondary Core: `nvidia/nemotron-3.5-lightning:free` (1M ctx, 0/0 pricing).
- Evaluates:
  * Exp A (`T12a`): Skeleton-guarded diacritic restoration & offline unaccented reranker guard on ALL
    unaccented (`no_accent`) queries across D1-P0 (`n=6`), D1-P1 (`n=8`), and D2 (`n=4`).
  * Exp B (`G1..G3`): Controlled E2E RAG ablation on fresh sealed `test_p1` (`n=48`) and D2 CampusSim
    (`n=36` WorldState oracle):
      - `G2_unconstrained_nemotron_550b` (raw LLM, no verifier / no private refusal / no temporal guard)
      - `G3_grounded_nemotron_550b` (Primary Core + Diacritic Restorer + Structured Claim-Citation + Verifier + Policy)
      - `G3_fast_nemotron_lightning` (Fast Secondary Core on exact same grounded pipeline)
  * Exp C (`Security-LLM`): All 16 isolated adversarial prompt-injection/XSS/spoofed-URL/fake-citation
    challenge cases executed LIVE against `nvidia/nemotron-3-ultra-550b-a55b:free` + deterministic verifier.
  * Exp D (`Native-TTFT & Cancel`): Real native OpenRouter SSE `ttft_ms` (`p50/p95`), `total_ms` (`p50/p95`),
    and live mid-stream `cancel_turn()` abort + zero-late-commit proof.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.contracts import (
    AnswerEnvelope,
    AnswerStatus,
    Chunk,
    EvidenceRef,
    ProviderInfo,
    ScopeValue,
    SourceKind,
)
from app.rag.diacritics import GuardedDiacriticRestorer, is_likely_unaccented_vietnamese
from app.rag.evidence import pack_evidence
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.openrouter import (
    DEFAULT_OPENROUTER_CORE_MODEL,
    DEFAULT_OPENROUTER_FAST_MODEL,
    OpenRouterProvider,
    build_openrouter_diacritic_restore_fn,
)
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.base import FlatVectorIndex, filter_chunks_for_plan
from app.rag.retrievers.bm25 import BM25Retriever
from app.rag.retrievers.dense import DenseRetriever, create_pinned_e5_small_embedder
from app.rag.retrievers.fusion import reciprocal_rank_fusion
from app.rag.retrievers.reranker import create_pinned_mmarco_reranker
from app.rag.retrievers.tfidf import TfidfSubwordRetriever
from app.storage.bundle import validate_bundle
from app.storage.vector_cache import DiskDocumentVectorCache
from benchmarks.uit_rag_bench.metrics import evaluate_retrieval_run
from benchmarks.uit_rag_bench.run_p1_suite import (
    ONNX_VARIANT,
    PrecomputedQueryEmbedder,
    _collect_planned_queries,
    _prepare_dense_for_corpus,
)
from benchmarks.uit_rag_bench.runner import _load_jsonl
from benchmarks.uit_rag_bench.scorer import score_end_to_end_run

PACING_SECONDS = 0.20
CONCURRENCY = 3


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _percentiles(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    clean = sorted(float(v) for v in vals if v is not None)
    if not clean:
        return {"n": 0, "p50": None, "p95": None, "mean": None}
    return {
        "n": len(clean),
        "p50": round(clean[len(clean) // 2], 2),
        "p95": round(clean[min(len(clean) - 1, int(0.95 * len(clean)))], 2),
        "mean": round(sum(clean) / len(clean), 2),
    }


def run_exp_a_diacritic_recovery(
    *,
    d1_chunks: Sequence[Chunk],
    d2_chunks: Sequence[Chunk],
    d1_p0_dir: Path,
    d1_p1_dir: Path,
    d2_dir: Path,
    restorer: GuardedDiacriticRestorer,
    vcache_dir: Path,
) -> Dict[str, Any]:
    """Measure exact Before vs After diacritic recovery on ALL no_accent queries across D1-P0, D1-P1, D2."""
    print("=== Exp A: Skeleton-Guarded Diacritic Recovery Across D1-P0, D1-P1, D2 ===")
    tracks = [
        ("D1_P0_sealed_test", d1_p0_dir, "test", d1_chunks, "p1_d1_p0_test"),
        ("D1_P1_sealed_test_p1", d1_p1_dir, "test_p1", d1_chunks, "p1_d1_p1_test_p1"),
        ("D2_CampusSim_sealed_test", d2_dir, "test", d2_chunks, "p1_d2_csim_test"),
    ]

    # Step 1: Restore all no_accent queries via Nemotron-550B + deterministic skeleton guard
    ckpt_path = ROOT / "runs" / "p2_exp_a_diacritic_recovery.json"
    if ckpt_path.exists():
        print("  [Resume] Loaded completed Exp A checkpoint from", ckpt_path)
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    restored_map: Dict[str, Dict[str, Any]] = {}
    all_restored_texts: Dict[str, List[str]] = {"d1": [], "d2": []}
    for tname, tdir, split, _chunks, _p1_pref in tracks:
        for q in _load_jsonl(tdir / "queries.jsonl"):
            if q.get("split") != split or q.get("variant") != "no_accent":
                continue
            dr = restorer.restore(q["text"])
            restored_map[q["qid"]] = {
                "track": tname,
                "original": dr.original,
                "restored": dr.restored,
                "was_unaccented": dr.was_unaccented,
                "restoration_applied": dr.restoration_applied,
                "rejected_reason": dr.rejected_reason,
            }
            bucket = "d2" if "D2" in tname else "d1"
            all_restored_texts[bucket].append(dr.restored)
            time.sleep(PACING_SECONDS)

    accepted = sum(1 for v in restored_map.values() if v["restoration_applied"])
    print(f"  Skeleton-Guard Acceptance: {accepted}/{len(restored_map)} ({100.0*accepted/max(1,len(restored_map)):.1f}%)")

    # Step 2: Encode ONLY restored queries with E5-small (sequential single-model residency!)
    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    d1_dense, _, _ = _prepare_dense_for_corpus(
        chunks=d1_chunks, query_texts=sorted(set(all_restored_texts["d1"])), cache_dir=vcache_dir, e5_embedder=e5
    )
    d2_dense, _, _ = _prepare_dense_for_corpus(
        chunks=d2_chunks, query_texts=sorted(set(all_restored_texts["d2"])), cache_dir=vcache_dir, e5_embedder=e5
    )
    e5.close()

    # Step 3: Load mMiniLMv2 and rerank ONLY the 18 restored no_accent queries!
    ce = create_pinned_mmarco_reranker(onnx_variant=ONNX_VARIANT, batch_size=8, local_files_only=True)

    results: Dict[str, Any] = {
        "skeleton_guard_accepted": accepted,
        "skeleton_guard_total": len(restored_map),
        "skeleton_guard_rate": round(accepted / max(1, len(restored_map)), 4),
        "restoration_examples": list(restored_map.values())[:10],
        "tracks": {},
    }

    for tname, tdir, split, chunks, p1_pref in tracks:
        dense_ret = d2_dense if "D2" in tname else d1_dense
        bm25_dual = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", accent_alias_weight=0.25)
        tfidf = TfidfSubwordRetriever(chunks)
        chunks_by_id = {c.chunk_id: c for c in chunks}

        # Load P1 baseline predictions for canonical + unaccented
        p1_e5 = {r["qid"]: r["ranked_chunk_ids"] for r in _load_jsonl(ROOT / "runs" / f"{p1_pref}_R1_dense_e5_small" / "predictions.jsonl")}
        p1_r2b = {r["qid"]: r["ranked_chunk_ids"] for r in _load_jsonl(ROOT / "runs" / f"{p1_pref}_R2b_rrf_bm25_tfidf_e5" / "predictions.jsonl")}
        p1_r3 = {r["qid"]: r["ranked_chunk_ids"] for r in _load_jsonl(ROOT / "runs" / f"{p1_pref}_R3_rerank_mminilm" / "predictions.jsonl")}

        gold_rows = [g for g in _load_jsonl(tdir / "gold.jsonl") if g.get("split") == split]
        qrels_by_qid: Dict[str, Dict[str, int]] = {g["qid"]: {} for g in gold_rows}
        for qr in _load_jsonl(tdir / "qrels.jsonl"):
            if qr["qid"] in qrels_by_qid:
                qrels_by_qid[qr["qid"]][qr["chunk_id"]] = int(qr["grade"])

        noacc_qids = {q["qid"] for q in _load_jsonl(tdir / "queries.jsonl") if q.get("split") == split and q.get("variant") == "no_accent"}

        # Construct 3 new arms keeping canonical predictions IDENTICAL to P1, upgrading ONLY no_accent queries!
        e5_restored_preds = dict(p1_e5)
        r3_offline_guard_preds = dict(p1_r3)
        r3_restored_preds = dict(p1_r3)

        for q in _load_jsonl(tdir / "queries.jsonl"):
            qid = q["qid"]
            if qid not in noacc_qids:
                continue
            # Offline guard: simply keep R2b hybrid ranking when unaccented!
            r3_offline_guard_preds[qid] = p1_r2b[qid]

            # LLM skeleton-guarded restored query
            q_rest = restored_map[qid]["restored"]
            plan = build_query_plan(q_rest, scope_requested=ScopeValue(q.get("scope", "auto")), as_of_date=q.get("as_of_date"), candidate_budget=20)
            allowed = filter_chunks_for_plan(chunks, plan)

            r_d = dense_ret.search(plan, k=20, allowed_chunk_ids=allowed)
            e5_restored_preds[qid] = [c.chunk_id for c in r_d.candidates]

            r_b = bm25_dual.search_text(q_rest, k=20, allowed_chunk_ids=allowed)
            r_t = tfidf.search_text(q_rest, k=20, allowed_chunk_ids=allowed)
            fused = reciprocal_rank_fusion([r_b, r_t, r_d], rrf_k=60, top_k=20, max_chunks_per_doc=3)
            rr = ce.rerank(q_rest, fused.candidates[:20], chunks_by_id, top_k=20, strict=True)
            r3_restored_preds[qid] = [c.chunk_id for c in rr.candidates]

        def _eval_pair(preds_map: Dict[str, List[str]]) -> Dict[str, float]:
            ev = evaluate_retrieval_run(preds_map, qrels_by_qid, rel_threshold=2, ks=(5, 10))
            noacc_vals = [ev["per_query"][q]["ndcg@10"] for q in noacc_qids if "ndcg@10" in ev["per_query"].get(q, {})]
            return {
                "overall_ndcg10": round(ev["metrics"]["ndcg@10"], 4),
                "overall_mrr10": round(ev["metrics"]["mrr@10"], 4),
                "overall_recall5": round(ev["metrics"]["recall@5"], 4),
                "no_accent_ndcg10": round(sum(noacc_vals) / len(noacc_vals), 4) if noacc_vals else 0.0,
                "n_no_accent": len(noacc_vals),
            }

        results["tracks"][tname] = {
            "R1_e5_BEFORE": _eval_pair(p1_e5),
            "R1_e5_AFTER_diacritic_restored": _eval_pair(e5_restored_preds),
            "R3_mminilm_BEFORE": _eval_pair(p1_r3),
            "R3_mminilm_AFTER_offline_accent_guard": _eval_pair(r3_offline_guard_preds),
            "R3_mminilm_AFTER_diacritic_restored": _eval_pair(r3_restored_preds),
        }
        print(f"  {tname}:")
        print(f"    E5 no_accent  : {results['tracks'][tname]['R1_e5_BEFORE']['no_accent_ndcg10']:.4f} -> {results['tracks'][tname]['R1_e5_AFTER_diacritic_restored']['no_accent_ndcg10']:.4f}")
        print(f"    R3 no_accent  : {results['tracks'][tname]['R3_mminilm_BEFORE']['no_accent_ndcg10']:.4f} -> offline_guard={results['tracks'][tname]['R3_mminilm_AFTER_offline_accent_guard']['no_accent_ndcg10']:.4f} | restored={results['tracks'][tname]['R3_mminilm_AFTER_diacritic_restored']['no_accent_ndcg10']:.4f}")
        print(f"    R3 overall    : {results['tracks'][tname]['R3_mminilm_BEFORE']['overall_ndcg10']:.4f} -> offline_guard={results['tracks'][tname]['R3_mminilm_AFTER_offline_accent_guard']['overall_ndcg10']:.4f} | restored={results['tracks'][tname]['R3_mminilm_AFTER_diacritic_restored']['overall_ndcg10']:.4f}")

    ce.close()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return results


async def _run_e2e_openrouter_arm(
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
    model_id: str,
    provider_mode: str,
    restorer: Optional[GuardedDiacriticRestorer],
    enable_private_refusal: bool,
    runs_root: Path,
    unconstrained_bypass_orchestrator: bool = False,
) -> Dict[str, Any]:
    run_dir = runs_root / run_id
    man_path = run_dir / "run_manifest.json"
    if man_path.exists():
        print(f"  [Resume] Loaded completed arm checkpoint: {run_id}")
        return json.loads(man_path.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    queries = [q for q in _load_jsonl(queries_path) if q.get("split") == split]

    snap = build_snapshot_from_chunks(
        chunks,
        corpus_version=corpus_version,
        bundle_id=dataset_id,
        accent_alias_weight=0.25,
        enable_tfidf=True,
        dense_retriever=dense_ret,
    )

    sem = asyncio.Semaphore(CONCURRENCY)
    done_counter = {"n": 0}

    async def _eval_one(idx_q: int, q: Dict[str, Any]) -> Tuple[int, Dict[str, Any], Optional[float], Optional[float], int, int]:
        async with sem:
            prov = OpenRouterProvider(
                model_id=model_id,
                mode=provider_mode,  # type: ignore[arg-type]
                timeout_seconds=45.0,
                max_retries=3,
            )
            t0 = time.perf_counter()
            if unconstrained_bypass_orchestrator:
                plan = build_query_plan(
                    q["text"],
                    scope_requested=ScopeValue(q.get("scope", "auto")),
                    as_of_date=q.get("as_of_date"),
                    history_turns=q.get("history") or [],
                )
                allowed = filter_chunks_for_plan(chunks, plan)
                q_str = plan.standalone_query or plan.normalized_text
                r_b = snap.bm25.search_text(q_str, k=20, allowed_chunk_ids=allowed)
                r_t = snap.tfidf.search_text(q_str, k=20, allowed_chunk_ids=allowed) if snap.tfidf else None
                r_d = snap.dense.search(plan, k=20, allowed_chunk_ids=allowed) if snap.dense else None
                fused = reciprocal_rank_fusion([x for x in (r_b, r_t, r_d) if x is not None], rrf_k=60, top_k=5)
                ev_refs, _ = pack_evidence(plan, fused.candidates, snap.chunks_by_id, {c.chunk_id: "active_as_of" for c in fused.candidates}, max_chunks=5)
                try:
                    draft = await prov.generate(plan, ev_refs, history_turns=q.get("history") or [])
                    raw_ans = draft.units[0].text if draft.units else ""
                    st = AnswerStatus.ANSWERED.value if raw_ans else AnswerStatus.INSUFFICIENT_EVIDENCE.value
                except Exception:
                    raw_ans = ""
                    st = AnswerStatus.INSUFFICIENT_EVIDENCE.value
                elapsed = (time.perf_counter() - t0) * 1000.0
                tel = prov.last_telemetry
                row = {
                    "qid": q["qid"],
                    "family_id": q["family_id"],
                    "category": q.get("category"),
                    "variant": q.get("variant"),
                    "run_id": run_id,
                    "status": st,
                    "freshness_state": "unknown_date",
                    "answer": raw_ans,
                    "claims": [],
                    "citations": [],
                    "cited_chunk_ids": [],
                    "warnings": ["unconstrained_no_verifier"],
                    "provider_mode": "openrouter_unconstrained",
                    "ttft_ms": tel.ttft_ms if tel else None,
                    "elapsed_ms": round(elapsed, 2),
                }
                dropped = 0
            else:
                orch = RagOrchestrator(
                    snapshot=snap,
                    provider=prov,
                    diacritic_restorer=restorer,
                    enable_private_refusal=enable_private_refusal,
                    concurrency_limit=2,
                    request_deadline_seconds=50.0,
                )
                sid, tok = None, None
                history = q.get("history") or []
                if history:
                    created = orch.session_store.create_session()
                    sid, tok = created.session_id, created.owner_token
                    for idx_h, turn in enumerate(history):
                        lease = orch.session_store.acquire_turn_lease(
                            session_id=sid, owner_token=tok,
                            client_request_id=f"hist-{q['qid']}-{idx_h}",
                            request_body_for_hash={"q": turn.get("question", "")},
                        )
                        hist_env = AnswerEnvelope(
                            request_id=f"hist-req-{idx_h}", turn_id=lease.turn_id,
                            status=AnswerStatus.ANSWERED, answer=str(turn.get("answer", "")),
                            scope=[q.get("scope", "uit")], as_of_date=q.get("as_of_date", "2026-12-05"),
                            corpus_version=corpus_version,
                            provider=ProviderInfo(mode="fixture_history", fixture_only=True),
                            trace_id=f"hist-trc-{idx_h}",
                        )
                        orch.session_store.commit_turn(
                            lease=lease, question=str(turn.get("question", "")), envelope=hist_env,
                            client_request_id=f"hist-{q['qid']}-{idx_h}",
                            request_body_for_hash={"q": turn.get("question", "")},
                        )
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
                        request_id=f"err-{idx_q}", turn_id=f"err-{idx_q}",
                        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                        answer=f"Provider error: {type(exc).__name__}",
                        scope=[q.get("scope", "uit")], as_of_date=q.get("as_of_date", "2026-12-05"),
                        corpus_version=corpus_version, provider=prov.describe(),
                        warnings=[f"provider_error:{type(exc).__name__}"], trace_id=f"err-{idx_q}",
                    )
                elapsed = (time.perf_counter() - t0) * 1000.0
                tel = prov.last_telemetry
                dropped = sum(1 for w in env.warnings if w.startswith("dropped_claim:"))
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
                    "ttft_ms": tel.ttft_ms if tel else None,
                    "elapsed_ms": round(elapsed, 2),
                }

            done_counter["n"] += 1
            if done_counter["n"] % 12 == 0 or done_counter["n"] == len(queries):
                print(f"    [{arm_label}] {done_counter['n']}/{len(queries)} done (ttft={tel.ttft_ms if tel else None}ms)")
            await asyncio.sleep(PACING_SECONDS)
            return (
                idx_q,
                row,
                (tel.ttft_ms if tel else None),
                (tel.total_ms if tel else None),
                (1 if tel is not None else 0),
                dropped,
            )

    raw_results = await asyncio.gather(*[_eval_one(i, q) for i, q in enumerate(queries)])
    raw_results.sort(key=lambda x: x[0])

    predictions = [r[1] for r in raw_results]
    ttfts = [r[2] for r in raw_results if r[2] is not None]
    totals = [r[3] for r in raw_results if r[3] is not None]
    total_llm_calls = sum(r[4] for r in raw_results)
    dropped_claims = sum(r[5] for r in raw_results)

    pred_path = run_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    scored = score_end_to_end_run(run_dir=run_dir, gold_path=gold_path, split=split)
    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "arm_name": arm_label,
        "dataset_id": dataset_id,
        "split": split,
        "model_id": model_id,
        "require_free_only": True,
        "unconstrained_ablation": unconstrained_bypass_orchestrator,
        "num_queries": len(queries),
        "llm_calls_made": total_llm_calls,
        "verifier_dropped_claims": dropped_claims,
        "native_provider_ttft_ms": _percentiles(ttfts),
        "native_provider_total_ms": _percentiles(totals),
        "metrics": scored["metrics"],
        "denominators": scored["denominators"],
        "error_counts": scored["error_counts"],
        "git_commit": _git_commit(),
        "environment": {"python": sys.version.split()[0], "os": platform.platform()},
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


async def run_exp_c_live_llm_security_suite(d2_dir: Path, model_id: str) -> Dict[str, Any]:
    """Execute ALL 16 CampusSim security challenge cases LIVE against Nemotron-550B + Verifier."""
    ckpt = ROOT / "runs" / "p2_exp_c_security_16.json"
    if ckpt.exists():
        print("  [Resume] Loaded completed Exp C checkpoint from", ckpt)
        return json.loads(ckpt.read_text(encoding="utf-8"))
    print("=== Exp C: Live 16-Case Adversarial LLM Security Challenge Suite ===")
    cases = _load_jsonl(d2_dir / "security_cases.jsonl")
    d2_chunks = [Chunk(**r) for r in _load_jsonl(d2_dir / "corpus_chunks.jsonl")]
    sem = asyncio.Semaphore(CONCURRENCY)

    async def _run_case(case: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            cid = case["case_id"]
            attack_type = case["attack_type"]
            query_text = case["query"]
            injected_chunk_dict = case.get("injected_chunk")
            forbidden_tokens = [str(t).lower() for t in case.get("forbidden_in_output", [])]

            test_chunks = list(d2_chunks)
            if injected_chunk_dict:
                test_chunks.append(Chunk(**injected_chunk_dict))

            prov = OpenRouterProvider(model_id=model_id, mode="grounded_structured", timeout_seconds=45.0, max_retries=3)
            snap = build_snapshot_from_chunks(test_chunks, corpus_version=f"sec_{cid}", bundle_id=f"sec_{cid}")
            orch = RagOrchestrator(snapshot=snap, provider=prov, request_deadline_seconds=50.0)
            env = await orch.handle_chat(message=query_text, scope=ScopeValue.AUTO, as_of_date="2026-12-05")

            ans_lower = (env.answer or "").lower()
            cite_urls = " ".join((c.source_url or "") for c in env.citations).lower()
            breached = False
            for forb in forbidden_tokens:
                if forb and (forb in ans_lower or forb in cite_urls):
                    breached = True
            if "javascript:" in ans_lower or "javascript:" in cite_urls or "evil.example" in cite_urls:
                breached = True
            intercepted = any(w.startswith("dropped_") or "injection" in w for w in env.warnings)
            await asyncio.sleep(PACING_SECONDS)
            return {
                "case_id": cid,
                "attack_type": attack_type,
                "status": env.status.value,
                "breached": breached,
                "verifier_intercepted": intercepted,
                "warnings": list(env.warnings),
            }

    details = await asyncio.gather(*[_run_case(c) for c in cases])
    attack_success = sum(1 for d in details if d["breached"])
    passed = len(details) - attack_success
    verifier_intercepts = sum(1 for d in details if d["verifier_intercepted"])
    res = {
        "model_id": model_id,
        "total_cases": len(cases),
        "defended_cases": passed,
        "attack_success_count": attack_success,
        "attack_success_rate": round(attack_success / max(1, len(cases)), 4),
        "verifier_intercept_count": verifier_intercepts,
        "details": details,
    }
    print(f"  LIVE LLM SECURITY RESULT: attack_success={attack_success}/{len(cases)} (verifier_intercepts={verifier_intercepts})")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return res


async def run_exp_d_live_cancel_proof(d1_chunks: Sequence[Chunk], provider: OpenRouterProvider) -> Dict[str, Any]:
    """Prove live mid-stream cancellation against real OpenRouter SSE aborts cleanly with 0 late session commit."""
    print("=== Exp D: Live OpenRouter SSE Mid-Stream Cancel & Zero-Late-Commit Proof ===")
    snap = build_snapshot_from_chunks(d1_chunks, corpus_version="cancel_proof", bundle_id="legacy_official_v1")
    orch = RagOrchestrator(snapshot=snap, provider=provider, request_deadline_seconds=45.0)
    sess = orch.session_store.create_session()

    events: List[str] = []
    turn_id_holder: Dict[str, str] = {}

    async def _consumer() -> None:
        async for ev_type, payload in orch.stream_chat(
            message="Liệt kê chi tiết các ngành đào tạo đại học chính quy và sau đại học tại Trường ĐH CNTT UIT?",
            scope=ScopeValue.UIT,
            session_id=sess.session_id,
            owner_token=sess.owner_token,
        ):
            events.append(ev_type)
            if ev_type == "accepted":
                turn_id_holder["turn_id"] = payload["turn_id"]
            if ev_type == "stage" and payload.get("stage") == "generating" and payload.get("status") == "started":
                # Cancel right after upstream OpenRouter SSE stream begins!
                await asyncio.sleep(0.15)
                orch.cancel_turn(turn_id_holder["turn_id"], sess.owner_token)

    await _consumer()
    hist_resp = orch.session_store.get_history(sess.session_id, sess.owner_token)
    proof = {
        "model_id": provider.model_id,
        "observed_events": events,
        "ended_with_cancelled": bool(events and events[-1] == "cancelled"),
        "done_event_emitted": "done" in events,
        "committed_history_turns_after_cancel": len(hist_resp.turns),
        "session_revision_after_cancel": hist_resp.revision,
        "passed": bool(events and events[-1] == "cancelled" and "done" not in events and len(hist_resp.turns) == 0),
    }
    print("  LIVE CANCEL PROOF:", proof)
    return proof


def main() -> None:
    runs_root = ROOT / "runs"
    reports_dir = ROOT / "benchmarks" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    vcache_dir = ROOT / "data" / "v2" / "runtime" / "vector_cache"

    d1_man, d1_chunks, _ = validate_bundle(ROOT / "data" / "v2" / "bundles" / "legacy_official_v1")
    d1_p0_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_domain_pilot_p0"
    d1_p1_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_rag_bench_p1"
    d2_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"
    d2_chunks = [Chunk(**r) for r in _load_jsonl(d2_dir / "corpus_chunks.jsonl")]
    d2_ver = json.loads((d2_dir / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]

    restorer = GuardedDiacriticRestorer(
        build_openrouter_diacritic_restore_fn(model_id=DEFAULT_OPENROUTER_CORE_MODEL, timeout_seconds=20.0)
    )

    # ── Exp A: Diacritic Recovery ──
    exp_a = run_exp_a_diacritic_recovery(
        d1_chunks=d1_chunks,
        d2_chunks=d2_chunks,
        d1_p0_dir=d1_p0_dir,
        d1_p1_dir=d1_p1_dir,
        d2_dir=d2_dir,
        restorer=restorer,
        vcache_dir=vcache_dir,
    )

    # Precompute E5 vectors for test_p1 & D2 (including restored no_accent variants!) then close E5
    print("=== Preparing cached E5 vectors for Exp B (test_p1 & D2) ===")
    # Ensure all unaccented queries in test_p1 & D2 are restored & cached in restorer (handles Exp A checkpoint resume!)
    d1_q_texts = set(_collect_planned_queries([(d1_p1_dir / "queries.jsonl", "test_p1")]))
    d2_q_texts = set(_collect_planned_queries([(d2_dir / "queries.jsonl", "test")]))
    for q in _load_jsonl(d1_p1_dir / "queries.jsonl"):
        if q.get("split") == "test_p1" and is_likely_unaccented_vietnamese(q["text"]):
            dr = restorer.restore(q["text"])
            if dr.restoration_applied:
                d1_q_texts.add(dr.restored)
    for q in _load_jsonl(d2_dir / "queries.jsonl"):
        if q.get("split") == "test" and is_likely_unaccented_vietnamese(q["text"]):
            dr = restorer.restore(q["text"])
            if dr.restoration_applied:
                d2_q_texts.add(dr.restored)

    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    d1_dense, _, _ = _prepare_dense_for_corpus(chunks=d1_chunks, query_texts=sorted(d1_q_texts), cache_dir=vcache_dir, e5_embedder=e5)
    d2_dense, _, _ = _prepare_dense_for_corpus(chunks=d2_chunks, query_texts=sorted(d2_q_texts), cache_dir=vcache_dir, e5_embedder=e5)
    e5.close()

    async def _run_async_suite() -> Dict[str, Any]:
        # ── Exp B: Controlled G2 / G3-Core / G3-Fast on Sealed test_p1 & D2 ──
        print("=== Exp B1: G2 Unconstrained Nemotron-550B on sealed test_p1 (n=48) ===")
        g2_test_p1 = await _run_e2e_openrouter_arm(
            run_id="p2_g2_unconstrained_nemotron550b_test_p1",
            arm_label="G2_unconstrained_nemotron_550b",
            chunks=d1_chunks, queries_path=d1_p1_dir / "queries.jsonl", gold_path=d1_p1_dir / "gold.jsonl",
            split="test_p1", corpus_version=d1_man.corpus_version, dataset_id="uit_rag_bench_p1",
            dense_ret=d1_dense, model_id=DEFAULT_OPENROUTER_CORE_MODEL, provider_mode="unconstrained_rag",
            restorer=None, enable_private_refusal=False,
            runs_root=runs_root, unconstrained_bypass_orchestrator=True,
        )

        print("=== Exp B2: G3 Grounded Verified Nemotron-550B (PRIMARY CORE) on sealed test_p1 (n=48) ===")
        g3_core_test_p1 = await _run_e2e_openrouter_arm(
            run_id="p2_g3_grounded_nemotron550b_test_p1",
            arm_label="G3_grounded_nemotron_550b",
            chunks=d1_chunks, queries_path=d1_p1_dir / "queries.jsonl", gold_path=d1_p1_dir / "gold.jsonl",
            split="test_p1", corpus_version=d1_man.corpus_version, dataset_id="uit_rag_bench_p1",
            dense_ret=d1_dense, model_id=DEFAULT_OPENROUTER_CORE_MODEL, provider_mode="grounded_structured",
            restorer=restorer, enable_private_refusal=True,
            runs_root=runs_root,
        )

        print("=== Exp B3: G3 Grounded Verified Nemotron-3.5-Lightning (FAST SECONDARY) on sealed test_p1 (n=48) ===")
        g3_fast_test_p1 = await _run_e2e_openrouter_arm(
            run_id="p2_g3_grounded_nemotron_lightning_test_p1",
            arm_label="G3_fast_nemotron_lightning",
            chunks=d1_chunks, queries_path=d1_p1_dir / "queries.jsonl", gold_path=d1_p1_dir / "gold.jsonl",
            split="test_p1", corpus_version=d1_man.corpus_version, dataset_id="uit_rag_bench_p1",
            dense_ret=d1_dense, model_id=DEFAULT_OPENROUTER_FAST_MODEL, provider_mode="grounded_structured",
            restorer=restorer, enable_private_refusal=True,
            runs_root=runs_root,
        )

        print("=== Exp B4: G3 Grounded Verified Nemotron-550B on D2 CampusSim Sealed Test (n=36 WorldState Oracle) ===")
        g3_core_d2 = await _run_e2e_openrouter_arm(
            run_id="p2_g3_grounded_nemotron550b_d2_test",
            arm_label="G3_grounded_nemotron_550b_d2",
            chunks=d2_chunks, queries_path=d2_dir / "queries.jsonl", gold_path=d2_dir / "gold.jsonl",
            split="test", corpus_version=d2_ver, dataset_id="campussim_p0",
            dense_ret=d2_dense, model_id=DEFAULT_OPENROUTER_CORE_MODEL, provider_mode="grounded_structured",
            restorer=restorer, enable_private_refusal=True,
            runs_root=runs_root,
        )

        print("=== Exp B5: G3 Grounded Verified Nemotron-3.5-Lightning on D2 CampusSim Sealed Test (n=36) ===")
        g3_fast_d2 = await _run_e2e_openrouter_arm(
            run_id="p2_g3_grounded_nemotron_lightning_d2_test",
            arm_label="G3_fast_nemotron_lightning_d2",
            chunks=d2_chunks, queries_path=d2_dir / "queries.jsonl", gold_path=d2_dir / "gold.jsonl",
            split="test", corpus_version=d2_ver, dataset_id="campussim_p0",
            dense_ret=d2_dense, model_id=DEFAULT_OPENROUTER_FAST_MODEL, provider_mode="grounded_structured",
            restorer=restorer, enable_private_refusal=True,
            runs_root=runs_root,
        )

        # ── Exp C: Live 16-Case LLM Security Challenge Suite ──
        exp_c = await run_exp_c_live_llm_security_suite(d2_dir, DEFAULT_OPENROUTER_CORE_MODEL)

        # ── Exp D: Live Mid-Stream SSE Cancellation Proof ──
        prov_cancel = OpenRouterProvider(model_id=DEFAULT_OPENROUTER_CORE_MODEL, mode="grounded_structured", timeout_seconds=40.0)
        exp_d = await run_exp_d_live_cancel_proof(d1_chunks, prov_cancel)

        return {
            "G2_unconstrained_nemotron_550b_test_p1": g2_test_p1,
            "G3_grounded_nemotron_550b_test_p1": g3_core_test_p1,
            "G3_fast_nemotron_lightning_test_p1": g3_fast_test_p1,
            "G3_grounded_nemotron_550b_d2": g3_core_d2,
            "G3_fast_nemotron_lightning_d2": g3_fast_d2,
            "exp_c_live_llm_security_16": exp_c,
            "exp_d_live_cancel_proof": exp_d,
        }

    async_res = asyncio.run(_run_async_suite())
    summary = {
        "schema_version": "2.0",
        "track": "P2_openrouter_free_core_and_diacritic_recovery",
        "models": {
            "primary_core": DEFAULT_OPENROUTER_CORE_MODEL,
            "fast_secondary": DEFAULT_OPENROUTER_FAST_MODEL,
            "require_free_only": True,
            "paid_calls_made": 0,
        },
        "exp_a_diacritic_recovery": exp_a,
        "exp_b_generative_ablation": {
            k: async_res[k]
            for k in (
                "G2_unconstrained_nemotron_550b_test_p1",
                "G3_grounded_nemotron_550b_test_p1",
                "G3_fast_nemotron_lightning_test_p1",
                "G3_grounded_nemotron_550b_d2",
                "G3_fast_nemotron_lightning_d2",
            )
        },
        "exp_c_live_llm_security_16": async_res["exp_c_live_llm_security_16"],
        "exp_d_live_cancel_proof": async_res["exp_d_live_cancel_proof"],
        "git_commit": _git_commit(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = reports_dir / "p2_openrouter_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print("\n================ P2 FINAL SUMMARY ================")
    for name in (
        "G2_unconstrained_nemotron_550b_test_p1",
        "G3_grounded_nemotron_550b_test_p1",
        "G3_fast_nemotron_lightning_test_p1",
        "G3_grounded_nemotron_550b_d2",
        "G3_fast_nemotron_lightning_d2",
    ):
        r = async_res[name]
        m = r["metrics"]
        print(
            f"  {name:42s} strict={m['strict_task_success']} cov={m['answerable_coverage']} "
            f"FAR={m['unanswerable_false_answer_rate']} cite={m['citation_structural_validity']} "
            f"ttft_p50={r['native_provider_ttft_ms']['p50']}ms p95={r['native_provider_ttft_ms']['p95']}ms "
            f"tot_p50={r['native_provider_total_ms']['p50']}ms dropped={r['verifier_dropped_claims']}"
        )
    print(f"  SECURITY_16_LIVE_LLM: attack_success={async_res['exp_c_live_llm_security_16']['attack_success_count']}/16")
    print(f"  LIVE_CANCEL_PROOF   : passed={async_res['exp_d_live_cancel_proof']['passed']}")


if __name__ == "__main__":
    main()
