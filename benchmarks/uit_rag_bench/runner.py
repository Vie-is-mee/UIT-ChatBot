"""Isolated Benchmark Runner (Spec §12.5).

STRICT ISOLATION INVARIANT:
- Runner reads ONLY `queries.jsonl` and frozen corpus chunks/bundles.
- Runner NEVER reads `gold.jsonl` or `qrels.jsonl`.
- Writes immutable `runs/<run_id>/run_manifest.json`, `predictions.jsonl`, `retrieval_trace.jsonl`.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.core.contracts import Chunk, EmbeddingFingerprint, RetrievalResult, ScopeValue
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.base import FlatVectorIndex, filter_chunks_for_plan
from app.rag.retrievers.bm25 import BM25Retriever
from app.rag.retrievers.dense import DenseRetriever
from app.rag.retrievers.fusion import reciprocal_rank_fusion
from app.rag.retrievers.tfidf import TfidfSubwordRetriever


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_retrieval_experiment(
    *,
    run_id: str,
    arm_name: str,
    chunks: Sequence[Chunk],
    queries_path: Path,
    split: str,
    runs_root: Path,
    corpus_version: str,
    dataset_id: str,
    top_k: int = 20,
    rrf_k: int = 60,
    accent_alias_weight: float = 0.25,
    use_query_rewrite: bool = True,
    respect_scope_filter: bool = True,
    dense_retriever: Optional[DenseRetriever] = None,
    query_encode_ms_map: Optional[Dict[str, float]] = None,
    reranker: Any = None,
    rerank_pool_k: int = 20,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Execute a controlled retrieval arm on `queries.jsonl` (ZERO access to gold/qrels)."""
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()

    all_queries = _load_jsonl(queries_path)
    queries = [q for q in all_queries if q.get("split") == split]
    if not queries:
        raise ValueError(f"No queries found for split={split!r} in {queries_path}")

    # Build configured real offline retriever(s)
    bm25_canon = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", accent_alias_weight=0.0, index_fingerprint=corpus_version)
    bm25_seg = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="underthesea", accent_alias_weight=0.0, index_fingerprint=corpus_version) if arm_name == "R0b_bm25_underthesea" else None
    need_bm25_dual = arm_name in {
        "R0c_bm25_dual_accent",
        "R2_rrf_bm25_tfidf",
        "R2_rrf_bm25_e5",
        "R2b_rrf_bm25_tfidf_e5",
        "R3_rerank_mminilm",
    }
    bm25_dual = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", accent_alias_weight=accent_alias_weight, index_fingerprint=corpus_version) if need_bm25_dual else None
    need_tfidf = arm_name in {"R0d_tfidf_word_char", "R2_rrf_bm25_tfidf", "R2b_rrf_bm25_tfidf_e5", "R3_rerank_mminilm"}
    tfidf = TfidfSubwordRetriever(chunks, index_fingerprint=corpus_version) if need_tfidf else None
    chunks_by_id = {c.chunk_id: c for c in chunks}

    predictions: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for q in queries:
        t0 = time.perf_counter()
        scope_val = ScopeValue(q.get("scope", "auto")) if respect_scope_filter else ScopeValue.AUTO
        plan = build_query_plan(
            q["text"],
            scope_requested=scope_val,
            as_of_date=q.get("as_of_date"),
            history_turns=q.get("history") if use_query_rewrite else [],
            candidate_budget=top_k,
        )
        q_str = (plan.standalone_query or plan.normalized_text) if use_query_rewrite else plan.normalized_text
        allowed = filter_chunks_for_plan(chunks, plan) if respect_scope_filter else None
        extra_encode_ms = float(query_encode_ms_map.get(q_str, 0.0)) if query_encode_ms_map else 0.0

        res: RetrievalResult
        if arm_name == "R0_bm25_canonical":
            res = bm25_canon.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
        elif arm_name == "R0b_bm25_underthesea":
            assert bm25_seg is not None
            res = bm25_seg.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
        elif arm_name == "R0c_bm25_dual_accent":
            assert bm25_dual is not None
            res = bm25_dual.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
        elif arm_name == "R0d_tfidf_word_char":
            assert tfidf is not None
            res = tfidf.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
        elif arm_name == "R1_dense_e5_small":
            if dense_retriever is None:
                raise ValueError("R1_dense_e5_small requires dense_retriever.")
            res = dense_retriever.search(plan, k=top_k, allowed_chunk_ids=allowed)
        elif arm_name == "R2_rrf_bm25_tfidf":
            assert bm25_dual is not None and tfidf is not None
            r_b = bm25_dual.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
            r_t = tfidf.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
            fuse_list = [r_b, r_t]
            if plan.rewrite_used and plan.standalone_query and plan.standalone_query != plan.normalized_text:
                fuse_list.append(bm25_dual.search_text(plan.normalized_text, k=top_k, allowed_chunk_ids=allowed))
            res = reciprocal_rank_fusion(
                fuse_list,
                rrf_k=rrf_k,
                top_k=top_k,
                max_chunks_per_doc=3,
                retriever_id="R2_rrf_bm25_tfidf",
                strict_all_arms=True,
            )
        elif arm_name == "R2_rrf_bm25_e5":
            assert bm25_dual is not None and dense_retriever is not None
            r_b = bm25_dual.search_text(q_str, k=top_k, allowed_chunk_ids=allowed)
            r_d = dense_retriever.search(plan, k=top_k, allowed_chunk_ids=allowed)
            fuse_list = [r_b, r_d]
            if plan.rewrite_used and plan.standalone_query and plan.standalone_query != plan.normalized_text:
                fuse_list.append(bm25_dual.search_text(plan.normalized_text, k=top_k, allowed_chunk_ids=allowed))
            res = reciprocal_rank_fusion(
                fuse_list,
                rrf_k=rrf_k,
                top_k=top_k,
                max_chunks_per_doc=3,
                retriever_id="R2_rrf_bm25_e5",
                strict_all_arms=True,
            )
        elif arm_name in {"R2b_rrf_bm25_tfidf_e5", "R3_rerank_mminilm"}:
            assert bm25_dual is not None and tfidf is not None and dense_retriever is not None
            pool_k = max(top_k, rerank_pool_k)
            r_b = bm25_dual.search_text(q_str, k=pool_k, allowed_chunk_ids=allowed)
            r_t = tfidf.search_text(q_str, k=pool_k, allowed_chunk_ids=allowed)
            r_d = dense_retriever.search(plan, k=pool_k, allowed_chunk_ids=allowed)
            fuse_list = [r_b, r_t, r_d]
            if plan.rewrite_used and plan.standalone_query and plan.standalone_query != plan.normalized_text:
                fuse_list.append(bm25_dual.search_text(plan.normalized_text, k=pool_k, allowed_chunk_ids=allowed))
            fused = reciprocal_rank_fusion(
                fuse_list,
                rrf_k=rrf_k,
                top_k=pool_k,
                max_chunks_per_doc=3,
                retriever_id="R2b_rrf_bm25_tfidf_e5",
                strict_all_arms=True,
            )
            if arm_name == "R3_rerank_mminilm":
                if reranker is None:
                    raise ValueError("R3_rerank_mminilm requires reranker.")
                res = reranker.rerank(
                    q_str,
                    fused.candidates[:rerank_pool_k],
                    chunks_by_id,
                    top_k=top_k,
                    strict=True,
                )
            else:
                res = fused
        else:
            raise ValueError(f"Unsupported offline retrieval arm: {arm_name}")

        elapsed = (time.perf_counter() - t0) * 1000.0 + (
            extra_encode_ms if arm_name in {"R1_dense_e5_small", "R2_rrf_bm25_e5", "R2b_rrf_bm25_tfidf_e5", "R3_rerank_mminilm"} else 0.0
        )
        latencies_ms.append(elapsed)

        predictions.append({
            "qid": q["qid"],
            "family_id": q["family_id"],
            "category": q.get("category"),
            "variant": q.get("variant"),
            "run_id": run_id,
            "arm_name": arm_name,
            "retrieval_status": res.status.value,
            "ranked_chunk_ids": [c.chunk_id for c in res.candidates],
            "ranked_doc_ids": [c.doc_id for c in res.candidates],
            "scores": [c.raw_score for c in res.candidates],
            "elapsed_ms": round(elapsed, 3),
        })
        traces.append({
            "qid": q["qid"],
            "rewrite_used": plan.rewrite_used,
            "standalone_query": plan.standalone_query,
            "scope_effective": list(plan.scope_effective),
            "as_of_date": plan.as_of_date,
            "candidates": [c.model_dump(mode="json") for c in res.candidates[:10]],
            "elapsed_ms": round(elapsed, 3),
        })

    pred_path = run_dir / "predictions.jsonl"
    trace_path = run_dir / "retrieval_trace.jsonl"
    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with trace_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in traces:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "run_type": "retrieval_only",
        "arm_name": arm_name,
        "dataset_id": dataset_id,
        "split": split,
        "num_queries": len(queries),
        "corpus_version": corpus_version,
        "num_corpus_chunks": len(chunks),
        "config": {
            "top_k": top_k,
            "rrf_k": rrf_k,
            "accent_alias_weight": accent_alias_weight,
            "use_query_rewrite": use_query_rewrite,
            "respect_scope_filter": respect_scope_filter,
            "rerank_pool_k": rerank_pool_k if arm_name == "R3_rerank_mminilm" else None,
            **(extra_config or {}),
        },
        "latency_ms": {"p50": round(p50, 3), "p95": round(p95, 3), "mean": round(sum(latencies_ms) / len(latencies_ms), 3)},
        "git_commit": _git_commit(),
        "environment": {"python": sys.version.split()[0], "os": platform.platform(), "network": "OFF"},
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": {"queries.jsonl": _sha256_file(queries_path)},
        "outputs_sha256": {
            "predictions.jsonl": _sha256_file(pred_path),
            "retrieval_trace.jsonl": _sha256_file(trace_path),
        },
        "gold_isolated": True,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return run_dir


async def run_end_to_end_extractive_experiment(
    *,
    run_id: str,
    chunks: Sequence[Chunk],
    queries_path: Path,
    split: str,
    runs_root: Path,
    corpus_version: str,
    dataset_id: str,
    accent_alias_weight: float = 0.25,
    dense_retriever: Any = None,
    reranker: Any = None,
    min_rerank_logit: Optional[float] = None,
    enable_private_refusal: bool = False,
    arm_label: str = "E2E_rrf_temporal_extractive_demo",
) -> Path:
    """Execute end-to-end grounded ExtractiveDemoProvider pipeline on `queries.jsonl` (zero gold access)."""
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()

    all_queries = _load_jsonl(queries_path)
    queries = [q for q in all_queries if q.get("split") == split]
    snap = build_snapshot_from_chunks(
        chunks,
        corpus_version=corpus_version,
        bundle_id=dataset_id,
        accent_alias_weight=accent_alias_weight,
        enable_tfidf=True,
        dense_retriever=dense_retriever,
    )
    orch = RagOrchestrator(
        snapshot=snap,
        provider=ExtractiveDemoProvider(),
        reranker=reranker,
        min_rerank_logit=min_rerank_logit,
        enable_private_refusal=enable_private_refusal,
    )

    predictions: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for q in queries:
        t0 = time.perf_counter()
        # For multi-turn queries, create a fresh isolated session and pre-populate prior user turns safely
        sid = None
        tok = None
        history = q.get("history") or []
        if history:
            created = orch.session_store.create_session()
            sid = created.session_id
            tok = created.owner_token
            # Inject prior verified history directly into session store for faithful multi-turn replay
            for idx_h, turn in enumerate(history):
                lease = orch.session_store.acquire_turn_lease(
                    session_id=sid,
                    owner_token=tok,
                    client_request_id=f"hist-{q['qid']}-{idx_h}",
                    request_body_for_hash={"q": turn.get("question", "")},
                )
                from app.core.contracts import AnswerEnvelope, AnswerStatus, ProviderInfo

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

        env = await orch.handle_chat(
            message=q["text"],
            scope=ScopeValue(q.get("scope", "auto")),
            session_id=sid,
            owner_token=tok,
            as_of_date=q.get("as_of_date"),
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed)

        predictions.append({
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
            "elapsed_ms": round(elapsed, 3),
        })

    pred_path = run_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    lat_sorted = sorted(latencies_ms)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0

    manifest = {
        "schema_version": "2.0",
        "run_id": run_id,
        "run_type": "end_to_end_extractive_demo",
        "arm_name": arm_label,
        "dataset_id": dataset_id,
        "split": split,
        "num_queries": len(queries),
        "corpus_version": corpus_version,
        "provider_mode": "extractive_demo",
        "abstention_config": {
            "enable_private_refusal": enable_private_refusal,
            "min_rerank_logit": min_rerank_logit,
            "reranker_id": getattr(reranker, "reranker_id", "noop_reranker") if reranker else "noop_reranker",
        },
        "note": "Deterministic no-key extractive baseline with temporal/conflict/verifier pipeline; NOT a generative LLM.",
        "latency_ms": {"p50": round(p50, 3), "p95": round(p95, 3), "mean": round(sum(latencies_ms) / len(latencies_ms), 3)},
        "git_commit": _git_commit(),
        "environment": {"python": sys.version.split()[0], "os": platform.platform(), "network": "OFF"},
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": {"queries.jsonl": _sha256_file(queries_path)},
        "outputs_sha256": {"predictions.jsonl": _sha256_file(pred_path)},
        "gold_isolated": True,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return run_dir
