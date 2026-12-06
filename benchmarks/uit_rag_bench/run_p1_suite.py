"""Controlled P1 Benchmark Suite (T08/T09/T10): Neural Dense + Hybrid + Reranker + Dev-Calibrated Abstention.

Strict Scientific & Hardware-Safe Protocol:
- Uses pinned local ONNX INT8 (`qint8_avx512_vnni`) models with sequential single-model residency
  (encodes corpus + queries with E5-small -> closes E5 -> loads mMiniLMv2 -> closes mMiniLMv2) so peak
  RAM stays well within an 8 GiB CPU host.
- Preserves real per-query latency (includes measured E5 query encoding time + search + rerank time).
- Evaluates retrieval arms `R0..R3` on:
  1. Frozen D1 P0 sealed test (`uit_domain_pilot_p0`, `split="test"`) for direct apples-to-apples vs P0.
  2. D1-P1 `dev_p1` (40 families / 48 queries) & fresh sealed `test_p1` (40 brand-new unseen families / 48 queries).
  3. Frozen D2 CampusSim sealed test (`campussim_p0`, `split="test"`).
- Calibrates T10 semantic abstention threshold `tau*` STRICTLY on `dev_p1`, locks `tau*`, and evaluates
  EXACTLY ONCE on fresh sealed `test_p1` (plus out-of-distribution transfer check on D2 CampusSim `test`).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.contracts import Chunk, EmbeddingFingerprint, PrivacyClass
from app.rag.abstention import check_private_record_refusal, compute_risk_coverage_curve
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.base import FlatVectorIndex
from app.rag.retrievers.dense import (
    DenseRetriever,
    PINNED_E5_SMALL_REPO,
    PINNED_E5_SMALL_REV,
    create_pinned_e5_small_embedder,
)
from app.rag.retrievers.reranker import (
    PINNED_MMARCO_CE_REPO,
    PINNED_MMARCO_CE_REV,
    create_pinned_mmarco_reranker,
)
from app.storage.bundle import validate_bundle
from app.storage.vector_cache import DiskDocumentVectorCache
from benchmarks.uit_rag_bench.domain_p1 import write_domain_p1_dataset
from benchmarks.uit_rag_bench.runner import (
    _load_jsonl,
    run_end_to_end_extractive_experiment,
    run_retrieval_experiment,
)
from benchmarks.uit_rag_bench.scorer import (
    compare_retrieval_runs,
    score_end_to_end_run,
    score_retrieval_run,
)

ONNX_VARIANT = "qint8_avx512_vnni"


class PrecomputedQueryEmbedder:
    """Serves exact E5-small precomputed query vectors during sequential single-model runs.

    Eliminates holding both E5-small and mMiniLMv2 ONNX sessions in RAM simultaneously on 8 GiB hosts,
    while preserving exact float32 vectors and honest measured per-query encoding latencies.
    """

    def __init__(self, fp: EmbeddingFingerprint, query_vectors: Dict[str, np.ndarray]) -> None:
        self._fp = fp
        self._vecs = query_vectors

    def describe(self) -> EmbeddingFingerprint:
        return self._fp

    def embed_query(self, text: str, *, privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS) -> np.ndarray:
        vec = self._vecs.get(text)
        if vec is None:
            raise KeyError(f"Query vector not precomputed for: {text[:80]!r}")
        return vec


def _collect_planned_queries(queries_paths_and_splits: Sequence[Tuple[Path, str]]) -> List[str]:
    unique_q: set[str] = set()
    for qpath, split in queries_paths_and_splits:
        for q in _load_jsonl(qpath):
            if q.get("split") != split:
                continue
            from app.core.contracts import ScopeValue

            plan = build_query_plan(
                q["text"],
                scope_requested=ScopeValue(q.get("scope", "auto")),
                as_of_date=q.get("as_of_date"),
                history_turns=q.get("history") or [],
            )
            unique_q.add(plan.normalized_text)
            if plan.standalone_query:
                unique_q.add(plan.standalone_query)
    return sorted(unique_q)


def _prepare_dense_for_corpus(
    *,
    chunks: Sequence[Chunk],
    query_texts: Sequence[str],
    cache_dir: Path,
    e5_embedder,
) -> Tuple[DenseRetriever, Dict[str, float], Dict[str, Any]]:
    vcache = DiskDocumentVectorCache(cache_dir)
    doc_vecs, stats = vcache.encode_chunks_incremental(chunks, e5_embedder, include_title=True, use_cache=True)
    vec_index = FlatVectorIndex(doc_vecs, [c.chunk_id for c in chunks], metric="ip")

    # Warm up 1 query outside timing
    if query_texts:
        _ = e5_embedder.embed_query(query_texts[0])
    q_vecs: Dict[str, np.ndarray] = {}
    q_ms: Dict[str, float] = {}
    for qt in query_texts:
        t0 = time.perf_counter()
        q_vecs[qt] = e5_embedder.embed_query(qt)
        q_ms[qt] = (time.perf_counter() - t0) * 1000.0

    fp = e5_embedder.describe()
    precomp = PrecomputedQueryEmbedder(fp, q_vecs)
    dense_ret = DenseRetriever(
        chunks=chunks,
        vector_index=vec_index,
        index_fingerprint=fp,
        embedder=precomp,
        retriever_id=f"dense_e5_small_{ONNX_VARIANT}",
    )
    info = {
        "total_chunks": stats.total_chunks,
        "reused_vectors": stats.reused_vectors,
        "newly_encoded_vectors": stats.newly_encoded_vectors,
        "doc_encode_elapsed_ms": stats.elapsed_ms,
        "query_encode_p50_ms": round(sorted(q_ms.values())[len(q_ms) // 2], 2) if q_ms else 0.0,
        "query_encode_p95_ms": round(sorted(q_ms.values())[min(len(q_ms) - 1, int(0.95 * len(q_ms)))], 2) if q_ms else 0.0,
    }
    return dense_ret, q_ms, info


def _run_retrieval_arms_for_track(
    *,
    prefix: str,
    dataset_id: str,
    dataset_dir: Path,
    split: str,
    chunks: Sequence[Chunk],
    corpus_version: str,
    dense_ret: DenseRetriever,
    q_ms: Dict[str, float],
    reranker,
    runs_root: Path,
) -> Dict[str, Any]:
    qpath = dataset_dir / "queries.jsonl"
    qrels_path = dataset_dir / "qrels.jsonl"
    gold_path = dataset_dir / "gold.jsonl"

    arms = [
        "R0_bm25_canonical",
        "R0c_bm25_dual_accent",
        "R0d_tfidf_word_char",
        "R2_rrf_bm25_tfidf",
        "R1_dense_e5_small",
        "R2_rrf_bm25_e5",
        "R2b_rrf_bm25_tfidf_e5",
        "R3_rerank_mminilm",
    ]
    run_dirs: Dict[str, Path] = {}
    scored: Dict[str, Dict[str, Any]] = {}
    latencies: Dict[str, Dict[str, float]] = {}

    for arm in arms:
        run_id = f"{prefix}_{split}_{arm}"
        rdir = run_retrieval_experiment(
            run_id=run_id,
            arm_name=arm,
            chunks=chunks,
            queries_path=qpath,
            split=split,
            runs_root=runs_root,
            corpus_version=corpus_version,
            dataset_id=dataset_id,
            top_k=20,
            rrf_k=60,
            accent_alias_weight=0.25,
            dense_retriever=dense_ret,
            query_encode_ms_map=q_ms,
            reranker=reranker if arm == "R3_rerank_mminilm" else None,
            rerank_pool_k=20,
            extra_config={"onnx_variant": ONNX_VARIANT},
        )
        run_dirs[arm] = rdir
        scored[arm] = score_retrieval_run(run_dir=rdir, qrels_path=qrels_path, gold_path=gold_path, split=split)
        man = json.loads((rdir / "run_manifest.json").read_text(encoding="utf-8"))
        latencies[arm] = man["latency_ms"]

    comparisons = {
        "R1_e5_vs_R0_bm25": compare_retrieval_runs(run_dirs["R0_bm25_canonical"], run_dirs["R1_dense_e5_small"], metric_name="ndcg@10"),
        "R2_bm25_e5_vs_R0_bm25": compare_retrieval_runs(run_dirs["R0_bm25_canonical"], run_dirs["R2_rrf_bm25_e5"], metric_name="ndcg@10"),
        "R2b_hybrid_vs_R0_bm25": compare_retrieval_runs(run_dirs["R0_bm25_canonical"], run_dirs["R2b_rrf_bm25_tfidf_e5"], metric_name="ndcg@10"),
        "R3_rerank_vs_R0_bm25": compare_retrieval_runs(run_dirs["R0_bm25_canonical"], run_dirs["R3_rerank_mminilm"], metric_name="ndcg@10"),
        "R3_rerank_vs_R2_bm25_tfidf": compare_retrieval_runs(run_dirs["R2_rrf_bm25_tfidf"], run_dirs["R3_rerank_mminilm"], metric_name="ndcg@10"),
        "R3_rerank_vs_R2b_hybrid": compare_retrieval_runs(run_dirs["R2b_rrf_bm25_tfidf_e5"], run_dirs["R3_rerank_mminilm"], metric_name="ndcg@10"),
    }

    return {
        "dataset_id": dataset_id,
        "split": split,
        "arms": {
            arm: {
                "metrics": scored[arm]["metrics"],
                "denominators": scored[arm]["denominators"],
                "by_variant_ndcg@10": scored[arm]["by_variant_ndcg@10"],
                "by_category_ndcg@10": scored[arm]["by_category_ndcg@10"],
                "error_counts": scored[arm]["error_counts"],
                "latency_ms": latencies[arm],
                "run_dir": str(run_dirs[arm].relative_to(ROOT)),
            }
            for arm in arms
        },
        "paired_bootstrap_ci_ndcg10": comparisons,
    }


def main() -> None:
    runs_root = ROOT / "runs"
    reports_dir = ROOT / "benchmarks" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    vcache_dir = ROOT / "data" / "v2" / "runtime" / "vector_cache"

    # Load frozen D1 official bundle and frozen D2 CampusSim corpus
    d1_man, d1_chunks, _ = validate_bundle(ROOT / "data" / "v2" / "bundles" / "legacy_official_v1")
    d2_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"
    d2_chunks = [Chunk(**r) for r in _load_jsonl(d2_dir / "corpus_chunks.jsonl")]
    d2_corpus_version = json.loads((d2_dir / "manifest.json").read_text(encoding="utf-8"))["corpus_version"]

    d1_p0_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_domain_pilot_p0"
    d1_p1_dir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_rag_bench_p1"

    # Ensure D1-P1 dataset is materialized & verified
    write_domain_p1_dataset(d1_p1_dir, d1_chunks)

    # ── Stage A: E5-small encoding (ONLY E5 loaded in RAM) ──
    print("=== Stage A: Loading E5-small ONNX INT8 & encoding corpora/queries ===")
    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    d1_q_texts = _collect_planned_queries([
        (d1_p0_dir / "queries.jsonl", "test"),
        (d1_p1_dir / "queries.jsonl", "dev_p1"),
        (d1_p1_dir / "queries.jsonl", "test_p1"),
    ])
    d2_q_texts = _collect_planned_queries([(d2_dir / "queries.jsonl", "test")])

    d1_dense, d1_q_ms, d1_dense_info = _prepare_dense_for_corpus(
        chunks=d1_chunks, query_texts=d1_q_texts, cache_dir=vcache_dir, e5_embedder=e5
    )
    d2_dense, d2_q_ms, d2_dense_info = _prepare_dense_for_corpus(
        chunks=d2_chunks, query_texts=d2_q_texts, cache_dir=vcache_dir, e5_embedder=e5
    )
    e5.close()
    print("E5 closed. D1 dense info:", d1_dense_info)
    print("D2 dense info:", d2_dense_info)

    # ── Stage B: Load mMiniLMv2 Cross-Encoder (ONLY CE loaded in RAM) ──
    print("=== Stage B: Loading mMiniLMv2 Cross-Encoder ONNX INT8 & running R0..R3 ===")
    ce = create_pinned_mmarco_reranker(onnx_variant=ONNX_VARIANT, batch_size=8, local_files_only=True)
    # Warm up 1 pair outside timing
    _ = ce.score_pairs([("UIT thành lập năm nào?", d1_chunks[0].text)])

    d1_p0_test_res = _run_retrieval_arms_for_track(
        prefix="p1_d1_p0",
        dataset_id="uit_domain_pilot_p0",
        dataset_dir=d1_p0_dir,
        split="test",
        chunks=d1_chunks,
        corpus_version=d1_man.corpus_version,
        dense_ret=d1_dense,
        q_ms=d1_q_ms,
        reranker=ce,
        runs_root=runs_root,
    )
    d1_p1_dev_res = _run_retrieval_arms_for_track(
        prefix="p1_d1_p1",
        dataset_id="uit_rag_bench_p1",
        dataset_dir=d1_p1_dir,
        split="dev_p1",
        chunks=d1_chunks,
        corpus_version=d1_man.corpus_version,
        dense_ret=d1_dense,
        q_ms=d1_q_ms,
        reranker=ce,
        runs_root=runs_root,
    )
    d1_p1_test_res = _run_retrieval_arms_for_track(
        prefix="p1_d1_p1",
        dataset_id="uit_rag_bench_p1",
        dataset_dir=d1_p1_dir,
        split="test_p1",
        chunks=d1_chunks,
        corpus_version=d1_man.corpus_version,
        dense_ret=d1_dense,
        q_ms=d1_q_ms,
        reranker=ce,
        runs_root=runs_root,
    )
    d2_test_res = _run_retrieval_arms_for_track(
        prefix="p1_d2_csim",
        dataset_id="campussim_p0",
        dataset_dir=d2_dir,
        split="test",
        chunks=d2_chunks,
        corpus_version=d2_corpus_version,
        dense_ret=d2_dense,
        q_ms=d2_q_ms,
        reranker=ce,
        runs_root=runs_root,
    )

    # ── Stage C (T10): Calibrate Abstention Threshold STRICTLY on `dev_p1` ──
    print("=== Stage C: T10 Risk-Coverage Calibration STRICTLY on dev_p1 ===")
    dev_e2e_uncal_dir = asyncio.run(
        run_end_to_end_extractive_experiment(
            run_id="p1_t10_dev_p1_uncalibrated_r3",
            chunks=d1_chunks,
            queries_path=d1_p1_dir / "queries.jsonl",
            split="dev_p1",
            runs_root=runs_root,
            corpus_version=d1_man.corpus_version,
            dataset_id="uit_rag_bench_p1",
            dense_retriever=d1_dense,
            reranker=ce,
            min_rerank_logit=None,
            enable_private_refusal=True,
            arm_label="E2E_R3_uncalibrated_dev_p1",
        )
    )
    dev_e2e_uncal_metrics = score_end_to_end_run(
        run_dir=dev_e2e_uncal_dir, gold_path=d1_p1_dir / "gold.jsonl", split="dev_p1"
    )

    # Build DEV calibration records from R3 retrieval traces + E2E per-query results
    r3_dev_preds = {
        r["qid"]: r
        for r in _load_jsonl(runs_root / "p1_d1_p1_dev_p1_R3_rerank_mminilm" / "predictions.jsonl")
    }
    e2e_dev_perq = {r["qid"]: r for r in _load_jsonl(dev_e2e_uncal_dir / "per_query.jsonl")}
    dev_gold = {g["qid"]: g for g in _load_jsonl(d1_p1_dir / "gold.jsonl") if g["split"] == "dev_p1"}
    dev_queries = {q["qid"]: q for q in _load_jsonl(d1_p1_dir / "queries.jsonl") if q["split"] == "dev_p1"}

    dev_cal_records: List[Dict[str, Any]] = []
    dev_logit_summary_ans: List[float] = []
    dev_logit_summary_unans: List[float] = []
    for qid, g in sorted(dev_gold.items()):
        if g["answerability"] == "needs_clarification":
            continue  # Handled pre-retrieval by clarification gate
        is_ans = g["answerability"] == "answerable"
        scores = r3_dev_preds.get(qid, {}).get("scores") or []
        top_logit = float(scores[0]) if scores else float("-inf")
        priv = check_private_record_refusal(dev_queries[qid]["text"]) is not None
        base_ok = float(e2e_dev_perq.get(qid, {}).get("strict_success", 0.0)) >= 1.0
        dev_cal_records.append({
            "qid": qid,
            "answerable": is_ans,
            "top_logit": top_logit,
            "base_correct_if_answered": base_ok,
            "private_refused": priv,
        })
        if is_ans:
            dev_logit_summary_ans.append(top_logit)
        elif not priv:
            dev_logit_summary_unans.append(top_logit)

    sweep_grid = [-6.0, -5.0, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    rc_curve, locked_tau = compute_risk_coverage_curve(
        dev_cal_records, sweep_grid, max_false_answer_rate=0.20
    )

    dev_cal_report = {
        "schema_version": "2.0",
        "calibration_split": "uit_rag_bench_p1:dev_p1",
        "zero_test_leakage": True,
        "selection_policy": "Maximize strict_task_success subject to DEV unanswerable_false_answer_rate <= 0.20, tie-break lower FAR then higher coverage",
        "locked_tau_logit": locked_tau,
        "dev_answerable_logits": {
            "n": len(dev_logit_summary_ans),
            "min": round(min(dev_logit_summary_ans), 3) if dev_logit_summary_ans else None,
            "median": round(sorted(dev_logit_summary_ans)[len(dev_logit_summary_ans) // 2], 3) if dev_logit_summary_ans else None,
            "max": round(max(dev_logit_summary_ans), 3) if dev_logit_summary_ans else None,
        },
        "dev_unanswerable_non_private_logits": {
            "n": len(dev_logit_summary_unans),
            "min": round(min(dev_logit_summary_unans), 3) if dev_logit_summary_unans else None,
            "median": round(sorted(dev_logit_summary_unans)[len(dev_logit_summary_unans) // 2], 3) if dev_logit_summary_unans else None,
            "max": round(max(dev_logit_summary_unans), 3) if dev_logit_summary_unans else None,
        },
        "dev_uncalibrated_e2e_metrics": dev_e2e_uncal_metrics["metrics"],
        "risk_coverage_curve": rc_curve,
    }
    (reports_dir / "p1_abstention_dev_calibration.json").write_text(
        json.dumps(dev_cal_report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"LOCKED DEV tau* = {locked_tau:.3f} (ans median={dev_cal_report['dev_answerable_logits']['median']}, unans median={dev_cal_report['dev_unanswerable_non_private_logits']['median']})")

    # ── Stage D (T10 Sealed Evaluation — EXACTLY ONCE on fresh sealed `test_p1`!) ──
    print("=== Stage D: ONE-SHOT Sealed Evaluation on fresh test_p1 & D2 transfer ===")
    t1_before_dir = asyncio.run(
        run_end_to_end_extractive_experiment(
            run_id="p1_t10_test_p1_before_p0_baseline",
            chunks=d1_chunks,
            queries_path=d1_p1_dir / "queries.jsonl",
            split="test_p1",
            runs_root=runs_root,
            corpus_version=d1_man.corpus_version,
            dataset_id="uit_rag_bench_p1",
            dense_retriever=None,
            reranker=None,
            min_rerank_logit=None,
            enable_private_refusal=False,
            arm_label="E2E_P0_bm25_tfidf_uncalibrated",
        )
    )
    t1_before_metrics = score_end_to_end_run(
        run_dir=t1_before_dir, gold_path=d1_p1_dir / "gold.jsonl", split="test_p1"
    )

    t1_after_dir = asyncio.run(
        run_end_to_end_extractive_experiment(
            run_id="p1_t10_test_p1_after_p1_calibrated",
            chunks=d1_chunks,
            queries_path=d1_p1_dir / "queries.jsonl",
            split="test_p1",
            runs_root=runs_root,
            corpus_version=d1_man.corpus_version,
            dataset_id="uit_rag_bench_p1",
            dense_retriever=d1_dense,
            reranker=ce,
            min_rerank_logit=locked_tau,
            enable_private_refusal=True,
            arm_label=f"E2E_P1_R3_calibrated_tau_{locked_tau:.2f}",
        )
    )
    t1_after_metrics = score_end_to_end_run(
        run_dir=t1_after_dir, gold_path=d1_p1_dir / "gold.jsonl", split="test_p1"
    )

    # Out-of-distribution transfer check on D2 CampusSim sealed test
    d2_e2e_cal_dir = asyncio.run(
        run_end_to_end_extractive_experiment(
            run_id="p1_t10_d2_campussim_test_p1_calibrated",
            chunks=d2_chunks,
            queries_path=d2_dir / "queries.jsonl",
            split="test",
            runs_root=runs_root,
            corpus_version=d2_corpus_version,
            dataset_id="campussim_p0",
            dense_retriever=d2_dense,
            reranker=ce,
            min_rerank_logit=locked_tau,
            enable_private_refusal=True,
            arm_label=f"E2E_P1_R3_calibrated_tau_{locked_tau:.2f}",
        )
    )
    d2_e2e_cal_metrics = score_end_to_end_run(
        run_dir=d2_e2e_cal_dir, gold_path=d2_dir / "gold.jsonl", split="test"
    )

    ce.close()

    # Save master P1 retrieval + abstention summary
    master = {
        "schema_version": "2.0",
        "models": {
            "dense_encoder": {"repo": PINNED_E5_SMALL_REPO, "revision": PINNED_E5_SMALL_REV, "onnx_variant": ONNX_VARIANT},
            "reranker": {"repo": PINNED_MMARCO_CE_REPO, "revision": PINNED_MMARCO_CE_REV, "onnx_variant": ONNX_VARIANT},
        },
        "dense_build_info": {"D1_official_182": d1_dense_info, "D2_campussim": d2_dense_info},
        "retrieval": {
            "D1_P0_sealed_test": d1_p0_test_res,
            "D1_P1_dev_p1": d1_p1_dev_res,
            "D1_P1_sealed_test_p1": d1_p1_test_res,
            "D2_CampusSim_sealed_test": d2_test_res,
        },
        "abstention_t10": {
            "locked_tau_logit_from_dev_p1": locked_tau,
            "D1_P1_sealed_test_p1_BEFORE_P0": t1_before_metrics,
            "D1_P1_sealed_test_p1_AFTER_P1_CALIBRATED": t1_after_metrics,
            "D2_CampusSim_sealed_test_OOD_TRANSFER": d2_e2e_cal_metrics,
        },
    }
    (reports_dir / "p1_retrieval_and_abstention_summary.json").write_text(
        json.dumps(master, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("\n=== SUMMARY: D1 P0 SEALED TEST ===")
    for arm, info in d1_p0_test_res["arms"].items():
        m = info["metrics"]
        print(f"  {arm:24s} nDCG@10={m['ndcg@10']:.4f} MRR@10={m['mrr@10']:.4f} R@5={m['recall@5']:.4f} p95={info['latency_ms']['p95']}ms")
    print("\n=== SUMMARY: D1-P1 FRESH SEALED test_p1 ===")
    for arm, info in d1_p1_test_res["arms"].items():
        m = info["metrics"]
        print(f"  {arm:24s} nDCG@10={m['ndcg@10']:.4f} MRR@10={m['mrr@10']:.4f} R@5={m['recall@5']:.4f} p95={info['latency_ms']['p95']}ms")
    print("\n=== SUMMARY: D2 CAMPUSSIM SEALED TEST ===")
    for arm, info in d2_test_res["arms"].items():
        m = info["metrics"]
        print(f"  {arm:24s} nDCG@10={m['ndcg@10']:.4f} MRR@10={m['mrr@10']:.4f} R@5={m['recall@5']:.4f} p95={info['latency_ms']['p95']}ms")
    print("\n=== SUMMARY: T10 SEALED test_p1 BEFORE vs AFTER ===")
    print("  BEFORE (P0):", t1_before_metrics["metrics"])
    print("  AFTER  (P1):", t1_after_metrics["metrics"])
    print("  D2 OOD (P1):", d2_e2e_cal_metrics["metrics"])


if __name__ == "__main__":
    main()
