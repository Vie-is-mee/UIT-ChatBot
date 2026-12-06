"""Reciprocal Rank Fusion (Cormack, Clarke, Büttcher, SIGIR 2009) with strict contracts."""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

from app.core.contracts import Candidate, RetrievalResult, RetrievalStatus


def reciprocal_rank_fusion(
    results: Sequence[RetrievalResult],
    *,
    rrf_k: int = 60,
    top_k: int = 20,
    max_chunks_per_doc: int = 3,
    retriever_id: str = "rrf_hybrid",
    strict_all_arms: bool = False,
) -> RetrievalResult:
    """Fuse multiple ranked candidate lists via RRF(d) = sum_{r: d in r} 1 / (k + rank_r(d)).

    - Ranks are strictly 1-based.
    - Missing candidates contribute 0.0 (never rank 0).
    - Deterministic tie-breaking: (-rrf_score, chunk_id ascending).
    - Caps chunks per doc_id to preserve multi-document coverage.
    - If strict_all_arms=True (controlled evaluation), any unavailable/incompatible arm fails fusion.
    """
    t0 = time.perf_counter()
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")

    warnings: List[str] = []
    degraded = False
    usable_results: List[RetrievalResult] = []

    for res in results:
        if res.status in {RetrievalStatus.UNAVAILABLE, RetrievalStatus.INCOMPATIBLE, RetrievalStatus.ERROR, RetrievalStatus.TIMEOUT}:
            if strict_all_arms:
                return RetrievalResult(
                    status=res.status,
                    candidates=[],
                    retriever_id=retriever_id,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    reason_code=f"arm_failed:{res.retriever_id}:{res.reason_code or res.status.value}",
                    warnings=[f"strict_arm_failure:{res.retriever_id}"],
                    degraded=True,
                )
            degraded = True
            warnings.append(f"arm_degraded:{res.retriever_id}:{res.status.value}")
            continue
        usable_results.append(res)

    if not usable_results:
        return RetrievalResult(
            status=RetrievalStatus.UNAVAILABLE,
            candidates=[],
            retriever_id=retriever_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reason_code="no_available_retrieval_arms",
            warnings=warnings,
            degraded=True,
        )

    scores: Dict[str, float] = {}
    meta: Dict[str, Candidate] = {}
    arm_ranks: Dict[str, Dict[str, int]] = {}

    for res in usable_results:
        seen_in_arm: set[str] = set()
        effective_rank = 0
        for cand in res.candidates:
            if cand.chunk_id in seen_in_arm:
                continue
            seen_in_arm.add(cand.chunk_id)
            effective_rank += 1
            scores[cand.chunk_id] = scores.get(cand.chunk_id, 0.0) + (1.0 / (rrf_k + effective_rank))
            if cand.chunk_id not in meta:
                meta[cand.chunk_id] = cand
            arm_ranks.setdefault(cand.chunk_id, {})[res.retriever_id] = effective_rank

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))

    doc_counts: Dict[str, int] = {}
    fused: List[Candidate] = []
    for cid in ranked_ids:
        base = meta[cid]
        if max_chunks_per_doc > 0 and doc_counts.get(base.doc_id, 0) >= max_chunks_per_doc:
            continue
        doc_counts[base.doc_id] = doc_counts.get(base.doc_id, 0) + 1
        fused.append(
            Candidate(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                version_id=base.version_id,
                retriever=retriever_id,
                rank=len(fused) + 1,
                raw_score=float(scores[cid]),
                score_type="rrf",
                provenance={
                    "rrf_k": rrf_k,
                    "arm_ranks": arm_ranks[cid],
                },
            )
        )
        if len(fused) >= max(1, int(top_k)):
            break

    return RetrievalResult(
        status=RetrievalStatus.OK if fused else RetrievalStatus.EMPTY,
        candidates=fused,
        retriever_id=retriever_id,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        reason_code=None if fused else "empty_fusion",
        warnings=warnings,
        degraded=degraded,
    )
