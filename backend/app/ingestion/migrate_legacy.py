"""Deterministic legacy corpus migration, rights quarantine, and structure-aware chunking (T04)."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from app.core.contracts import (
    Chunk,
    DocStatus,
    DocumentVersion,
    QuarantineEntry,
    QuarantineReport,
    SourceRecord,
    normalize_nfc,
    sha256_canonical,
    sha256_text,
)
from app.ingestion.registry import SourceRegistry

_EXPLICIT_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
_YEAR_TITLE_RE = re.compile(r"\b(20\d{2})\b")


@dataclass
class MigrationOutput:
    sources: List[SourceRecord]
    documents: List[DocumentVersion]
    chunks: List[Chunk]
    quarantine_report: QuarantineReport
    corpus_version: str


def _extract_metadata_url(meta) -> Optional[str]:
    if isinstance(meta, dict):
        for k in ("url", "source", "link"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    elif isinstance(meta, str) and meta.strip():
        return meta.strip()
    return None


def _derive_title(text: str, url: str) -> str:
    first_line = normalize_nfc(text).strip().splitlines()[0].strip() if text.strip() else ""
    if 6 <= len(first_line) <= 120:
        return first_line
    parsed = urlparse(url)
    slug = parsed.path.strip("/").split("/")[-1] if parsed.path.strip("/") else parsed.netloc
    return slug.replace("-", " ").strip()[:120] or parsed.netloc


def _extract_conservative_date(text: str) -> Tuple[Optional[str], str, str]:
    """Extract only explicit dd/mm/yyyy dates when clearly stated; otherwise return unknown."""
    m = _EXPLICIT_DATE_RE.search(text)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}", "day", "explicit_text_date"
    return None, "unknown", "unknown"


def migrate_legacy_corpus(
    *,
    raw_uit_path: Path,
    raw_cnpm_path: Path,
    registry: SourceRegistry,
    splitter_version: str = "legacy_fixed_chunks_v1",
    allow_limited_local: bool = True,
) -> MigrationOutput:
    """Deterministically migrate frozen legacy raw JSONs into versioned contracts + quarantine report.

    Preserves original raw files untouched. Never invents URLs or merges unrelated chunks.
    """
    sources_by_url: Dict[str, SourceRecord] = {}
    documents: List[DocumentVersion] = []
    chunks: List[Chunk] = []
    quarantine_entries: List[QuarantineEntry] = []
    reason_counts: Counter[str] = Counter()
    host_counts: Counter[str] = Counter()
    total_rows = 0

    for legacy_scope, raw_path in (("uit", raw_uit_path), ("cnpm", raw_cnpm_path)):
        with raw_path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        for idx, row in enumerate(rows):
            total_rows += 1
            raw_text = str(row.get("text") or "")
            text_nfc = normalize_nfc(raw_text).strip()
            text_hash = sha256_text(text_nfc)
            if not text_nfc:
                quarantine_entries.append(
                    QuarantineEntry(
                        legacy_scope=legacy_scope,  # type: ignore[arg-type]
                        row_index=idx,
                        reason_code="empty_text",
                        host=None,
                        content_hash=text_hash,
                    )
                )
                reason_counts["empty_text"] += 1
                continue

            meta_url = _extract_metadata_url(row.get("metadata"))
            src_rec, q_reason, host = registry.classify_url(meta_url, fallback_scope=legacy_scope)

            if src_rec is None or (not allow_limited_local and src_rec.rights_status.value != "allowed"):
                reason = q_reason or "rights_restricted_for_public_profile"
                quarantine_entries.append(
                    QuarantineEntry(
                        legacy_scope=legacy_scope,  # type: ignore[arg-type]
                        row_index=idx,
                        reason_code=reason,
                        host=host,
                        content_hash=text_hash,
                    )
                )
                reason_counts[reason] += 1
                host_counts[host or "<missing>"] += 1
                continue

            assert src_rec.canonical_url is not None
            sources_by_url.setdefault(src_rec.canonical_url, src_rec)

            # Stable content-addressed IDs deterministic across rebuilds
            doc_id = f"doc_{sha256_canonical({'scope': legacy_scope, 'url': src_rec.canonical_url, 'row': idx})[:16]}"
            version_id = f"ver_{sha256_canonical({'doc_id': doc_id, 'text_hash': text_hash, 'parser': 'legacy_json_v1'})[:16]}"
            chunk_id = f"chk_{sha256_canonical({'version_id': version_id, 'splitter': splitter_version, 'start': 0, 'end': len(text_nfc), 'hash': text_hash})[:16]}"

            title = _derive_title(text_nfc, src_rec.canonical_url)
            pub_date, date_prec, date_src = _extract_conservative_date(text_nfc)
            scopes: List[str] = [legacy_scope]

            doc = DocumentVersion(
                doc_id=doc_id,
                version_id=version_id,
                source_id=src_rec.source_id,
                content_hash=text_hash,
                title=title,
                language="vi",
                published_at=pub_date,
                effective_from=None,
                effective_to=None,
                retrieved_at=None,
                last_verified_at=None,
                date_precision=date_prec,  # type: ignore[arg-type]
                date_source=date_src,
                status=DocStatus.ACTIVE,
                scope=scopes,  # type: ignore[arg-type]
                parser_version="legacy_json_v1",
                raw_checksum=text_hash,
                sections=["sec-0"],
                source_url=src_rec.canonical_url,
                source_kind=src_rec.source_kind,
                authority_tier=src_rec.authority_tier,
                rights_status=src_rec.rights_status,
            )
            documents.append(doc)

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    version_id=version_id,
                    section_id="sec-0",
                    heading_path=[title],
                    start_char=0,
                    end_char=len(text_nfc),
                    text=text_nfc,
                    token_count=len(text_nfc.split()),
                    content_hash=text_hash,
                    scope=scopes,  # type: ignore[arg-type]
                    rights_status=src_rec.rights_status,
                    source_id=src_rec.source_id,
                    source_url=src_rec.canonical_url,
                    source_kind=src_rec.source_kind,
                    title=title,
                    authority_tier=src_rec.authority_tier,
                    doc_status=DocStatus.ACTIVE,
                    published_at=pub_date,
                )
            )

    # Deterministic ordering
    sources = sorted(sources_by_url.values(), key=lambda s: (s.source_id, s.canonical_url or ""))
    documents.sort(key=lambda d: (d.doc_id, d.version_id))
    chunks.sort(key=lambda c: c.chunk_id)

    corpus_version = "sha256:" + sha256_canonical({
        "splitter_version": splitter_version,
        "allow_limited_local": allow_limited_local,
        "docs": [(d.doc_id, d.version_id, d.content_hash) for d in documents],
    })[:24]

    report = QuarantineReport(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        total_raw_rows=total_rows,
        eligible_rows=len(chunks),
        quarantined_rows=len(quarantine_entries),
        counts_by_reason=dict(sorted(reason_counts.items())),
        counts_by_host=dict(sorted(host_counts.items())),
        entries=quarantine_entries,
    )
    return MigrationOutput(
        sources=sources,
        documents=documents,
        chunks=chunks,
        quarantine_report=report,
        corpus_version=corpus_version,
    )


def rechunk_structure_aware(
    chunks: Sequence[Chunk],
    *,
    target_words: int = 180,
    max_words: int = 280,
    overlap_words: int = 32,
    splitter_version: str = "structure_aware_v1",
) -> List[Chunk]:
    """Split long documents along paragraph/sentence boundaries with exact character offsets and overlap."""
    out: List[Chunk] = []
    for base in chunks:
        text = normalize_nfc(base.text)
        words = text.split()
        if len(words) <= max_words:
            new_cid = f"chk_{sha256_canonical({'version_id': base.version_id, 'splitter': splitter_version, 'start': base.start_char, 'end': base.end_char, 'hash': base.content_hash})[:16]}"
            out.append(base.model_copy(update={"chunk_id": new_cid}))
            continue

        # Split into sentence spans with exact char positions in `text`
        sent_spans = [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+(?:[.!?\n]+|$)", text) if text[m.start():m.end()].strip()]
        if not sent_spans:
            sent_spans = [(0, len(text))]

        i = 0
        part_idx = 0
        while i < len(sent_spans):
            start_pos = sent_spans[i][0]
            end_pos = sent_spans[i][1]
            cur_words = len(text[start_pos:end_pos].split())
            j = i + 1
            while j < len(sent_spans):
                cand_end = sent_spans[j][1]
                cand_words = len(text[start_pos:cand_end].split())
                if cand_words > max_words and cur_words >= target_words:
                    break
                end_pos = cand_end
                cur_words = cand_words
                j += 1

            sub_text = text[start_pos:end_pos].strip()
            if sub_text:
                # Re-align exact trimmed offset
                exact_start = text.find(sub_text, start_pos)
                if exact_start < 0:
                    exact_start = start_pos
                exact_end = exact_start + len(sub_text)
                sub_hash = sha256_text(sub_text)
                new_cid = f"chk_{sha256_canonical({'version_id': base.version_id, 'splitter': splitter_version, 'start': base.start_char + exact_start, 'end': base.start_char + exact_end, 'hash': sub_hash})[:16]}"
                out.append(
                    base.model_copy(
                        update={
                            "chunk_id": new_cid,
                            "section_id": f"{base.section_id}-p{part_idx}",
                            "start_char": base.start_char + exact_start,
                            "end_char": base.start_char + exact_end,
                            "text": sub_text,
                            "token_count": len(sub_text.split()),
                            "content_hash": sub_hash,
                        }
                    )
                )
                part_idx += 1

            if j >= len(sent_spans):
                break
            # Backtrack slightly for sentence-boundary overlap
            back = j - 1
            ov_words = 0
            while back > i and ov_words < overlap_words:
                ov_words += len(text[sent_spans[back][0] : sent_spans[back][1]].split())
                back -= 1
            i = max(i + 1, back + 1)

    out.sort(key=lambda c: c.chunk_id)
    return out
