"""Calibrate `LLM_DEGRADED_MIN_RERANK_LOGIT` on the DEV split (`dev_p1`) only.

Runs the forced all-LLM-down arm on dev_p1 with the gate disabled, then picks the smallest
cross-encoder logit threshold at which no unanswerable DEV question is answered (FAR = 0),
which keeps as much answerable coverage as that constraint allows. The sealed test split is
never read here.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.rag.retrievers.dense import create_pinned_e5_small_embedder
from app.rag.retrievers.reranker import create_fast_mmarco_reranker
from app.storage.bundle import validate_bundle
from benchmarks.uit_rag_bench.run_p1_suite import ONNX_VARIANT, _collect_planned_queries, _prepare_dense_for_corpus
from benchmarks.uit_rag_bench.run_p3a_suite import _build_cached_restorer
from benchmarks.uit_rag_bench.run_p5_failover_suite import _ForcedOutage, _run_arm
from benchmarks.uit_rag_bench.runner import _load_jsonl

MARGIN = 0.25  # safety margin above the highest unanswerable logit that would otherwise be served


async def main() -> None:
    runs_root = ROOT / "runs"
    man, chunks, _ = validate_bundle(ROOT / "data" / "v2" / "bundles" / "legacy_official_v1")
    ddir = ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_rag_bench_p1"
    restorer, _ = _build_cached_restorer()
    qtexts = set(_collect_planned_queries([(ddir / "queries.jsonl", "dev_p1")]))
    for q in _load_jsonl(ddir / "queries.jsonl"):
        if q.get("split") == "dev_p1" and q.get("variant") == "no_accent":
            dr = restorer.restore(q["text"])
            if dr.restoration_applied:
                qtexts.add(dr.restored)
    e5 = create_pinned_e5_small_embedder(onnx_variant=ONNX_VARIANT, batch_size=16, local_files_only=True)
    dense, _, _ = _prepare_dense_for_corpus(chunks=chunks, query_texts=sorted(qtexts),
                                            cache_dir=ROOT / "data" / "v2" / "runtime" / "vector_cache", e5_embedder=e5)
    e5.close()
    ce = create_fast_mmarco_reranker(onnx_variant=ONNX_VARIANT, max_candidates=8, max_length=192, batch_size=8, local_files_only=True)
    http = httpx.AsyncClient()
    try:
        m = await _run_arm(
            run_id="p5_calib_all_llm_down_dev_p1_nogate", arm_label="P5_calib_dev_p1", chunks=chunks,
            queries_path=ddir / "queries.jsonl", gold_path=ddir / "gold.jsonl", split="dev_p1",
            corpus_version=man.corpus_version, dataset_id="uit_rag_bench_p1", dense_ret=dense, reranker=ce,
            restorer=restorer, shared_http=http, runs_root=runs_root, member_wrapper=_ForcedOutage, degraded_gate=None,
        )
    finally:
        ce.close()
        await http.aclose()

    gold = {g["qid"]: g for g in _load_jsonl(ddir / "gold.jsonl") if g.get("split") == "dev_p1"}
    preds = _load_jsonl(runs_root / m["run_id"] / "predictions.jsonl")
    served = [p for p in preds if p["degraded"] and p["status"] in ("answered", "partial")]
    unans = [p["top_rerank_logit"] for p in served if gold[p["qid"]]["answerability"] != "answerable"]
    ans = [p["top_rerank_logit"] for p in served if gold[p["qid"]]["answerability"] == "answerable"]
    unans_f = [x for x in unans if x is not None]
    tau = round((max(unans_f) + MARGIN) if unans_f else 0.0, 2)
    n_ans_gold = sum(1 for g in gold.values() if g["answerability"] == "answerable")
    kept = sum(1 for x in ans if x is not None and x >= tau)
    report = {
        "split": "dev_p1",
        "source_run": m["run_id"],
        "rule": f"smallest tau with zero unanswerable DEV answers served in degraded mode, plus margin {MARGIN}",
        "degraded_served_unanswerable_logits": sorted(unans, key=lambda v: (v is None, v)),
        "degraded_served_answerable_logits": sorted(ans, key=lambda v: (v is None, v)),
        "selected_tau": tau,
        "dev_answerable_total": n_ans_gold,
        "dev_answerable_still_served_at_tau": kept,
        "dev_unanswerable_served_at_tau": sum(1 for x in unans_f if x >= tau),
    }
    out = ROOT / "benchmarks" / "reports" / "p5_degraded_gate_calibration.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
