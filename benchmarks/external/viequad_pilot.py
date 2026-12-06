"""Track D3 External Vietnamese Retrieval Pilot on `mteb/VieQuADRetrieval` (Local-Only, Non-Redistributed).

Honest Scientific Protocol (Spec §9.3, §12.4, ADR-006):
- Dataset: `mteb/VieQuADRetrieval` @ revision `1700b6dc1c2d9415fcb6f0350b9493db825e2337` (local gitignored
  `data/external/viequad_retrieval/`; upstream UIT-ViQuAD2.0 attribution respected; ZERO raw data committed).
- Split: `validation` (only split published in HF repo: 2,490 corpus passages, 2,048 queries, 4,096 qrels).
- Searchable Corpus: FULL 2,490 passages (NEVER subsampled!).
- Query Pilot: Deterministic seeded sample of `n=200` positive queries (`seed=20261205`) with exact `qid`
  list saved in the run manifest. Explicitly labeled a `200-query validation pilot` — NOT an official
  full-split MTEB leaderboard score.
- Sequential single-model residency on 8 GiB CPU laptop: encodes corpus + queries with pinned E5-small
  ONNX INT8 (cached on disk in gitignored `data/external/viequad_cache/`), closes E5 session, then runs
  pinned mMiniLMv2 ONNX INT8 cross-encoder reranking over top-20 hybrid candidates.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.contracts import Chunk, EmbeddingFingerprint, RightsStatus, sha256_text
from app.rag.retrievers.base import FlatVectorIndex
from app.rag.retrievers.bm25 import BM25Retriever
from app.rag.retrievers.dense import (
    PINNED_E5_SMALL_REPO,
    PINNED_E5_SMALL_REV,
    create_pinned_e5_small_embedder,
)
from app.rag.retrievers.fusion import reciprocal_rank_fusion
from app.rag.retrievers.reranker import (
    PINNED_MMARCO_CE_REPO,
    PINNED_MMARCO_CE_REV,
    create_pinned_mmarco_reranker,
)
from app.rag.retrievers.tfidf import TfidfSubwordRetriever
from app.storage.vector_cache import DiskDocumentVectorCache
from benchmarks.uit_rag_bench.metrics import evaluate_retrieval_run, paired_cluster_bootstrap

VIEQUAD_REPO = "mteb/VieQuADRetrieval"
VIEQUAD_REV = "1700b6dc1c2d9415fcb6f0350b9493db825e2337"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def load_viequad_local(
    external_dir: Path,
    *,
    sample_queries: int = 200,
    seed: int = 20261205,
) -> Tuple[List[Chunk], List[Dict[str, str]], Dict[str, Dict[str, int]], Dict[str, Any]]:
    corpus_pf = next((external_dir / "corpus").glob("*.parquet"))
    queries_pf = next((external_dir / "queries").glob("*.parquet"))
    qrels_pf = next((external_dir / "qrels").glob("*.parquet"))

    c_tbl = pq.read_table(corpus_pf).to_pydict()
    q_tbl = pq.read_table(queries_pf).to_pydict()
    r_tbl = pq.read_table(qrels_pf).to_pydict()

    chunks: List[Chunk] = []
    for cid, text, title in zip(c_tbl["id"], c_tbl["text"], c_tbl["title"]):
        txt = str(text or "")
        ttl = str(title or "")
        chunks.append(
            Chunk(
                chunk_id=str(cid),
                doc_id=str(cid),
                version_id="viequad_val_v1",
                source_id="mteb_viequad_retrieval",
                scope=["uit"],  # schema placeholder; scope filter disabled for D3 external benchmark
                title=ttl,
                text=txt,
                start_char=0,
                end_char=len(txt),
                token_count=len(txt.split()),
                content_hash=sha256_text(txt),
                rights_status=RightsStatus.LIMITED,
            )
        )

    qrels_all: Dict[str, Dict[str, int]] = {}
    for qid, cid, score in zip(r_tbl["query-id"], r_tbl["corpus-id"], r_tbl["score"]):
        sc = int(score)
        if sc > 0:
            qrels_all.setdefault(str(qid), {})[str(cid)] = sc

    all_pos_queries = [
        {"qid": str(qid), "text": str(text)}
        for qid, text in zip(q_tbl["id"], q_tbl["text"])
        if str(qid) in qrels_all and len(qrels_all[str(qid)]) > 0
    ]
    all_pos_queries.sort(key=lambda x: x["qid"])

    rng = random.Random(seed)
    if sample_queries < len(all_pos_queries):
        sampled = rng.sample(all_pos_queries, sample_queries)
        sampled.sort(key=lambda x: x["qid"])
    else:
        sampled = list(all_pos_queries)

    qrels_sampled = {q["qid"]: qrels_all[q["qid"]] for q in sampled}
    meta = {
        "dataset_repo": VIEQUAD_REPO,
        "dataset_revision": VIEQUAD_REV,
        "split": "validation",
        "full_corpus_passages": len(chunks),
        "total_validation_queries": len(all_pos_queries),
        "pilot_queries": len(sampled),
        "seed": seed,
        "note": "Seeded 200-query validation pilot over the FULL 2,490-passage corpus (NOT an official full-split MTEB leaderboard score).",
        "sampled_qids_sha256": hashlib.sha256(json.dumps([q["qid"] for q in sampled]).encode("utf-8")).hexdigest(),
    }
    return chunks, sampled, qrels_sampled, meta


def run_viequad_pilot(
    *,
    external_dir: Path = ROOT / "data" / "external" / "viequad_retrieval",
    cache_dir: Path = ROOT / "data" / "external" / "viequad_cache",
    runs_root: Path = ROOT / "runs",
    report_path: Path = ROOT / "benchmarks" / "reports" / "p1_d3_viequad_summary.json",
    sample_queries: int = 200,
    seed: int = 20261205,
    onnx_variant: str = "qint8_avx512_vnni",
) -> Dict[str, Any]:
    chunks, queries, qrels, meta = load_viequad_local(
        external_dir, sample_queries=sample_queries, seed=seed
    )
    chunks_by_id = {c.chunk_id: c for c in chunks}
    chunk_ids = [c.chunk_id for c in chunks]
    corpus_ver = f"viequad_val_2490:{VIEQUAD_REV[:12]}"

    # Stage 1: Lexical indexes
    bm25_canon = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", accent_alias_weight=0.0, index_fingerprint=corpus_ver)
    bm25_dual = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", accent_alias_weight=0.25, index_fingerprint=corpus_ver)
    tfidf = TfidfSubwordRetriever(chunks, index_fingerprint=corpus_ver)

    # Stage 2: E5-small encoding (cached to disk, then closed to keep RAM low)
    t_enc0 = time.perf_counter()
    e5 = create_pinned_e5_small_embedder(onnx_variant=onnx_variant, batch_size=8, local_files_only=True)
    vcache = DiskDocumentVectorCache(cache_dir)
    doc_vecs, inc_stats = vcache.encode_chunks_incremental(chunks, e5, include_title=True, use_cache=True)
    vec_index = FlatVectorIndex(doc_vecs, chunk_ids, metric="ip")

    q_vecs: Dict[str, np.ndarray] = {}
    q_enc_ms: Dict[str, float] = {}
    # Warm up 1 query outside timing
    _ = e5.embed_query(queries[0]["text"])
    for q in queries:
        tq0 = time.perf_counter()
        q_vecs[q["qid"]] = e5.embed_query(q["text"])
        q_enc_ms[q["qid"]] = (time.perf_counter() - tq0) * 1000.0
    e5_fp = e5.describe().model_dump(mode="json")
    e5.close()
    total_dense_prep_s = round(time.perf_counter() - t_enc0, 2)

    # Stage 3: Execute lexical, dense, and hybrid RRF arms
    arm_preds: Dict[str, Dict[str, List[str]]] = {}
    arm_latencies: Dict[str, List[float]] = {}
    fused_cands_by_qid: Dict[str, List[Any]] = {}

    for arm in [
        "R0_bm25_canonical",
        "R0c_bm25_dual_accent",
        "R0d_tfidf_word_char",
        "R1_dense_e5_small",
        "R2_rrf_bm25_e5",
        "R2b_rrf_bm25_tfidf_e5",
    ]:
        preds: Dict[str, List[str]] = {}
        lats: List[float] = []
        for q in queries:
            qid = q["qid"]
            qtxt = q["text"]
            t0 = time.perf_counter()
            if arm == "R0_bm25_canonical":
                res = bm25_canon.search_text(qtxt, k=20)
                dt = (time.perf_counter() - t0) * 1000.0
            elif arm == "R0c_bm25_dual_accent":
                res = bm25_dual.search_text(qtxt, k=20)
                dt = (time.perf_counter() - t0) * 1000.0
            elif arm == "R0d_tfidf_word_char":
                res = tfidf.search_text(qtxt, k=20)
                dt = (time.perf_counter() - t0) * 1000.0
            elif arm == "R1_dense_e5_small":
                hits = vec_index.search(q_vecs[qid], top_k=20)
                preds[qid] = [cid for cid, _ in hits]
                dt = (time.perf_counter() - t0) * 1000.0 + q_enc_ms[qid]
                lats.append(dt)
                continue
            elif arm in {"R2_rrf_bm25_e5", "R2b_rrf_bm25_tfidf_e5"}:
                from app.core.contracts import Candidate, RetrievalResult, RetrievalStatus

                r_b = bm25_dual.search_text(qtxt, k=20)
                hits = vec_index.search(q_vecs[qid], top_k=20)
                d_cands = [
                    Candidate(
                        chunk_id=cid,
                        doc_id=cid,
                        version_id="viequad_val_v1",
                        retriever="dense_e5_small",
                        rank=rk,
                        raw_score=float(sc),
                        score_type="cosine",
                    )
                    for rk, (cid, sc) in enumerate(hits, start=1)
                ]
                r_d = RetrievalResult(status=RetrievalStatus.OK, candidates=d_cands, retriever_id="dense_e5_small")
                inputs = [r_b, r_d]
                if arm == "R2b_rrf_bm25_tfidf_e5":
                    r_t = tfidf.search_text(qtxt, k=20)
                    inputs.append(r_t)
                res = reciprocal_rank_fusion(inputs, rrf_k=60, top_k=20, max_chunks_per_doc=3, retriever_id=arm)
                if arm == "R2b_rrf_bm25_tfidf_e5":
                    fused_cands_by_qid[qid] = list(res.candidates)
                dt = (time.perf_counter() - t0) * 1000.0 + q_enc_ms[qid]
            preds[qid] = [c.chunk_id for c in res.candidates]
            lats.append(dt)
        arm_preds[arm] = preds
        arm_latencies[arm] = lats

    # Stage 4: Cross-Encoder Reranking (R3 over R2b top-20; max_length=384 covers >98% of VieQuAD passages)
    ce = create_pinned_mmarco_reranker(onnx_variant=onnx_variant, max_length=384, batch_size=8, local_files_only=True)
    # Warm up 1 pair outside timing
    _ = ce.score_pairs([(queries[0]["text"], chunks[0].text)])
    r3_preds: Dict[str, List[str]] = {}
    r3_lats: List[float] = []
    for idx_q, q in enumerate(queries):
        qid = q["qid"]
        t0 = time.perf_counter()
        rr = ce.rerank(q["text"], fused_cands_by_qid[qid][:20], chunks_by_id, top_k=20, strict=True)
        rerank_ms = (time.perf_counter() - t0) * 1000.0
        r3_preds[qid] = [c.chunk_id for c in rr.candidates]
        # Total end-to-end retrieval latency = R2b latency + rerank latency
        r3_lats.append(arm_latencies["R2b_rrf_bm25_tfidf_e5"][idx_q] + rerank_ms)
    ce_id = ce.reranker_id
    ce.close()
    arm_preds["R3_rerank_mminilm"] = r3_preds
    arm_latencies["R3_rerank_mminilm"] = r3_lats

    # Stage 5: Score all arms & compute paired bootstrap 95% CIs vs R0_bm25_canonical and R2b
    eval_by_arm: Dict[str, Dict[str, Any]] = {}
    arm_summary: Dict[str, Any] = {}
    for arm, preds in arm_preds.items():
        ev = evaluate_retrieval_run(preds, qrels, required_groups_by_qid=None, rel_threshold=1, ks=(1, 3, 5, 10, 20))
        eval_by_arm[arm] = ev
        sl = sorted(arm_latencies[arm])
        p50 = sl[len(sl) // 2]
        p95 = sl[min(len(sl) - 1, int(0.95 * len(sl)))]
        arm_summary[arm] = {
            "metrics": {k: (round(v, 4) if v is not None else None) for k, v in ev["metrics"].items()},
            "denominators": ev["denominators"],
            "latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "mean": round(sum(sl) / len(sl), 2)},
        }

    def _paired(arm_a: str, arm_b: str, metric: str = "ndcg@10") -> Dict[str, Any]:
        pa = eval_by_arm[arm_a]["per_query"]
        pb = eval_by_arm[arm_b]["per_query"]
        qids = sorted(q for q in pa if metric in pa[q] and metric in pb.get(q, {}))
        ci = paired_cluster_bootstrap(
            {q: float(pa[q][metric]) for q in qids},
            {q: float(pb[q][metric]) for q in qids},
            {q: q for q in qids},  # 1 query = 1 independent cluster in VieQuADRetrieval
            n_resamples=2000,
            seed=20261205,
        )
        return {
            "metric": metric,
            "baseline": arm_a,
            "candidate": arm_b,
            "shared_qids": len(qids),
            "n_clusters": ci.n_clusters,
            "mean_delta": round(ci.mean_delta, 4),
            "ci_95_low": round(ci.ci_low, 4),
            "ci_95_high": round(ci.ci_high, 4),
            "exploratory": ci.exploratory,
            "seed": 20261205,
        }

    comparisons = {
        "R1_e5_vs_R0_bm25_ndcg10": _paired("R0_bm25_canonical", "R1_dense_e5_small", "ndcg@10"),
        "R2_bm25_e5_vs_R0_bm25_ndcg10": _paired("R0_bm25_canonical", "R2_rrf_bm25_e5", "ndcg@10"),
        "R2b_bm25_tfidf_e5_vs_R0_bm25_ndcg10": _paired("R0_bm25_canonical", "R2b_rrf_bm25_tfidf_e5", "ndcg@10"),
        "R3_rerank_vs_R0_bm25_ndcg10": _paired("R0_bm25_canonical", "R3_rerank_mminilm", "ndcg@10"),
        "R3_rerank_vs_R2b_hybrid_ndcg10": _paired("R2b_rrf_bm25_tfidf_e5", "R3_rerank_mminilm", "ndcg@10"),
    }

    run_dir = runs_root / f"d3_viequad_pilot_n{sample_queries}_{onnx_variant}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "2.0",
        "track": "D3_external_viequad_pilot",
        "dataset": meta,
        "models": {
            "dense_encoder": {"repo": PINNED_E5_SMALL_REPO, "revision": PINNED_E5_SMALL_REV, "onnx_variant": onnx_variant, "fingerprint": e5_fp},
            "reranker": {"repo": PINNED_MMARCO_CE_REPO, "revision": PINNED_MMARCO_CE_REV, "onnx_variant": onnx_variant, "reranker_id": ce_id},
        },
        "dense_corpus_build": {
            "total_passages": inc_stats.total_chunks,
            "reused_vectors": inc_stats.reused_vectors,
            "newly_encoded_vectors": inc_stats.newly_encoded_vectors,
            "prep_seconds": total_dense_prep_s,
        },
        "arms": arm_summary,
        "paired_bootstrap_ci": comparisons,
        "git_commit": _git_commit(),
        "environment": {"python": sys.version.split()[0], "os": platform.platform(), "network": "OFF"},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_viequad_pilot()
    for arm, info in rep["arms"].items():
        m = info["metrics"]
        print(f"D3 {arm:24s} nDCG@10={m['ndcg@10']:.4f} MRR@10={m['mrr@10']:.4f} R@5={m['recall@5']:.4f} R@10={m['recall@10']:.4f} p95={info['latency_ms']['p95']}ms")
    print("COMPARISONS:", json.dumps(rep["paired_bootstrap_ci"], indent=2))
