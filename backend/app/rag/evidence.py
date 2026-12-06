"""Bounded evidence selection, sentence-safe packing, and server-resolved EvidenceRef construction."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from app.core.contracts import (
    Candidate,
    Chunk,
    EvidenceRef,
    QueryPlan,
    normalize_nfc,
)


def _trim_at_sentence_boundary(text: str, max_chars: int) -> Tuple[str, int, int]:
    """Return an exact NFC substring of `text` bounded by `max_chars` along sentence boundaries."""
    nfc = normalize_nfc(text)
    if len(nfc) <= max_chars:
        return nfc, 0, len(nfc)

    prefix = nfc[:max_chars]
    # Look for last sentence terminator in latter half of allowed window
    matches = list(re.finditer(r"[.!?。\n]", prefix))
    cut = max_chars
    if matches:
        last_end = matches[-1].end()
        if last_end >= max_chars // 2:
            cut = last_end
    sub = nfc[:cut].rstrip()
    return sub, 0, len(sub)


def pack_evidence(
    plan: QueryPlan,
    candidates: Sequence[Candidate],
    chunks_by_id: Dict[str, Chunk],
    applicability_by_chunk: Dict[str, str],
    *,
    max_chunks: int = 5,
    max_total_chars: int = 4500,
    max_chunk_chars: int = 1200,
) -> Tuple[List[EvidenceRef], List[str]]:
    """Select bounded, non-duplicate evidence refs with exact absolute normalized document spans."""
    evidence: List[EvidenceRef] = []
    warnings: List[str] = []
    seen_chunks: set[str] = set()
    used_chars = 0

    for cand in candidates:
        if len(evidence) >= max_chunks:
            break
        if cand.chunk_id in seen_chunks:
            continue
        ch = chunks_by_id.get(cand.chunk_id)
        if ch is None or not ch.text.strip():
            continue

        remaining = max_total_chars - used_chars
        if remaining < 80:
            warnings.append("evidence_context_budget_reached")
            break

        budget_for_chunk = min(max_chunk_chars, remaining)
        quote, rel_start, rel_end = _trim_at_sentence_boundary(ch.text, budget_for_chunk)
        if not quote.strip():
            continue
        if len(quote) < len(normalize_nfc(ch.text)):
            warnings.append(f"evidence_truncated:{ch.chunk_id}")

        ev_id = f"E{len(evidence) + 1:02d}"
        evidence.append(
            EvidenceRef(
                evidence_id=ev_id,
                chunk_id=ch.chunk_id,
                doc_id=ch.doc_id,
                version_id=ch.version_id,
                span_start=ch.start_char + rel_start,
                span_end=ch.start_char + rel_end,
                quote=quote,
                source_id=ch.source_id,
                source_kind=ch.source_kind,
                source_url=ch.source_url,  # server-resolved from registry/ingestion, never model-invented
                title=ch.title or ch.doc_id,
                page=ch.page,
                published_at=ch.published_at,
                effective_from=ch.effective_from,
                effective_to=ch.effective_to,
                retrieved_at=ch.retrieved_at,
                last_verified_at=ch.last_verified_at,
                as_of=plan.as_of_date,
                applicability=applicability_by_chunk.get(ch.chunk_id, "applicable"),
            )
        )
        seen_chunks.add(ch.chunk_id)
        used_chars += len(quote)

    return evidence, warnings
