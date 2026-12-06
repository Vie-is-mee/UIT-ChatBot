"""Typed retrieval service compatibility wrapper (fixes F03, F05, F06, F13).

- Zero import-time DB loading (explicit lifecycle load via `load_all_dbs()`).
- Works with or without `faiss-cpu` installed via verified read-only `IxF2` / `FlatVectorIndex`.
- Consistent typed contract across ALL branches (no 2-tuple vs 3-tuple drift).
- Provenance comes strictly from chunk metadata (never mutating metadata dict, never trusting prose links).
- Enforces finite/dim/ntotal/non-empty chunk invariants.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from app.config import settings
from app.core.contracts import Candidate, RetrievalResult, RetrievalStatus
from app.core.errors import IndexIncompatibleError
from app.rag.retrievers.base import FlatVectorIndex, load_legacy_faiss_ixf2
from app.utils.logger import app_logger

_SAFE_SOURCE_SCHEMES = {"http", "https"}

dbs: Dict[str, Dict[str, Any]] = {
    "uit": {"index": None, "chunks": [], "status": RetrievalStatus.UNAVAILABLE.value},
    "cnpm": {"index": None, "chunks": [], "status": RetrievalStatus.UNAVAILABLE.value},
}


def _extract_source_info(metadata: Any) -> Optional[Dict[str, str]]:
    """Pure, non-mutating extraction of provenance metadata URL (fixes F05)."""
    if metadata is None:
        return None
    raw_url = ""
    title = ""
    if isinstance(metadata, dict):
        raw_url = str(metadata.get("url") or metadata.get("source") or metadata.get("link") or "").strip()
        title = str(metadata.get("title") or raw_url).strip()
    elif isinstance(metadata, str):
        raw_url = metadata.strip()
        title = raw_url
    else:
        return None

    if not raw_url:
        return None
    parsed = urlparse(raw_url)
    if parsed.scheme.lower() not in _SAFE_SOURCE_SCHEMES or not parsed.netloc:
        return None
    return {"url": raw_url, "title": title or raw_url, "source_type": "local"}


def load_all_dbs() -> List[str]:
    """Explicit lifecycle loader for read-only legacy vector indexes (never invoked at import time)."""
    errors: List[str] = []
    for scope, faiss_path_str, data_path_str in [
        ("uit", settings.FAISS_UIT_PATH, settings.DATA_UIT_PATH),
        ("cnpm", settings.FAISS_CNPM_PATH, settings.DATA_CNPM_PATH),
    ]:
        faiss_path = Path(faiss_path_str)
        data_path = Path(data_path_str)
        try:
            if not faiss_path.exists() or not data_path.exists():
                raise FileNotFoundError(f"Missing artifact for scope={scope}")
            with data_path.open("r", encoding="utf-8") as f:
                chunks = json.load(f)
            vecs, dim, ntotal, _metric_type = load_legacy_faiss_ixf2(faiss_path)
            if ntotal != len(chunks):
                raise IndexIncompatibleError(
                    f"Legacy index/chunk count mismatch for {scope}: {ntotal} vectors vs {len(chunks)} chunks."
                )
            chunk_ids = [f"legacy:{scope}:{i:04d}" for i in range(len(chunks))]
            index = FlatVectorIndex(vecs, chunk_ids, metric="l2_squared")
            dbs[scope] = {
                "index": index,
                "chunks": chunks,
                "dim": dim,
                "status": RetrievalStatus.OK.value,
            }
            app_logger.info("Loaded legacy read-only index scope=%s vectors=%d dim=%d", scope, ntotal, dim)
        except FileNotFoundError as exc:
            dbs[scope] = {"index": None, "chunks": [], "status": RetrievalStatus.UNAVAILABLE.value}
            errors.append(f"{scope}: {exc}")
        except Exception as exc:
            dbs[scope] = {"index": None, "chunks": [], "status": RetrievalStatus.INCOMPATIBLE.value}
            errors.append(f"{scope}: {exc}")
            app_logger.error("Failed loading legacy index scope=%s: %s", scope, type(exc).__name__)
    return errors


def get_db_status() -> Dict[str, Dict[str, Any]]:
    return {
        scope: {
            "loaded": dbs[scope]["index"] is not None,
            "status": dbs[scope].get("status", RetrievalStatus.UNAVAILABLE.value),
            "total_vectors": dbs[scope]["index"].ntotal if dbs[scope]["index"] is not None else 0,
            "total_chunks": len(dbs[scope]["chunks"]),
        }
        for scope in ("uit", "cnpm")
    }


def search_vector_db_typed(
    query_vector: Any,
    scope: str,
    *,
    top_k: Optional[int] = None,
    max_l2_distance: Optional[float] = None,
) -> Tuple[RetrievalResult, str, List[Dict[str, str]]]:
    """Typed search returning (RetrievalResult, context_text, provenance_sources) across ALL branches."""
    k = top_k if top_k is not None else settings.TOP_K_RETRIEVAL
    db = dbs.get(scope)
    if db is None or db["index"] is None:
        return (
            RetrievalResult(
                status=RetrievalStatus.UNAVAILABLE,
                candidates=[],
                retriever_id=f"legacy_vector:{scope}",
                reason_code="index_not_loaded",
            ),
            "",
            [],
        )

    index: FlatVectorIndex = db["index"]
    chunks: List[Dict[str, Any]] = db["chunks"]
    if index.ntotal != len(chunks):
        return (
            RetrievalResult(
                status=RetrievalStatus.INCOMPATIBLE,
                candidates=[],
                retriever_id=f"legacy_vector:{scope}",
                reason_code="vector_chunk_count_mismatch",
            ),
            "",
            [],
        )

    try:
        hits = index.search(np.asarray(query_vector, dtype=np.float32), top_k=k)
    except IndexIncompatibleError as exc:
        return (
            RetrievalResult(
                status=RetrievalStatus.INCOMPATIBLE,
                candidates=[],
                retriever_id=f"legacy_vector:{scope}",
                reason_code=str(exc),
            ),
            "",
            [],
        )

    # Note: for unit-norm vectors L2^2 in [0, 4]; default calibrated cutoff 1.2 unless overridden.
    cutoff = max_l2_distance if max_l2_distance is not None else 1.2
    candidates: List[Candidate] = []
    context_parts: List[str] = []
    sources: List[Dict[str, str]] = []
    seen_urls: set[str] = set()

    for cid, dist in hits:
        if dist > cutoff:
            continue
        idx_num = int(cid.rsplit(":", 1)[-1])
        if idx_num < 0 or idx_num >= len(chunks):
            continue
        chunk = chunks[idx_num]
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        context_parts.append(text)
        candidates.append(
            Candidate(
                chunk_id=cid,
                doc_id=cid,
                version_id="legacy_v1",
                retriever=f"legacy_vector:{scope}",
                rank=len(candidates) + 1,
                raw_score=float(dist),
                score_type="l2_squared",
            )
        )
        # Provenance strictly from ingestion metadata, NEVER outgoing URLs inside chunk prose (F05)
        src = _extract_source_info(chunk.get("metadata"))
        if src and src["url"] not in seen_urls:
            seen_urls.add(src["url"])
            sources.append(src)

    status = RetrievalStatus.OK if candidates else RetrievalStatus.EMPTY
    return (
        RetrievalResult(
            status=status,
            candidates=candidates,
            retriever_id=f"legacy_vector:{scope}",
            reason_code=None if candidates else "no_non_empty_candidate_within_cutoff",
        ),
        "\n\n".join(context_parts),
        sources,
    )


def search_vector_db(query_vector: Any, scope: str, top_k: Optional[int] = None) -> Tuple[str, List[Dict[str, str]], bool]:
    """Always returns a consistent 3-tuple (context, sources, found_relevant) — fixes F03 arity bug."""
    res, context, sources = search_vector_db_typed(query_vector, scope, top_k=top_k)
    found_relevant = res.status == RetrievalStatus.OK and bool(context.strip())
    return context, sources, found_relevant
