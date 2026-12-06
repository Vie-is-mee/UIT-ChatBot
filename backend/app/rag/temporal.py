"""Temporal applicability, cohort matching, authority ordering, and conflict detection (Spec §6)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple

from app.core.contracts import (
    Candidate,
    Chunk,
    DocStatus,
    FreshnessState,
    QueryPlan,
    TemporalMode,
)
from app.rag.retrievers.tokenizer import extract_exact_codes, strip_vietnamese_accents

_NUMBER_UNIT_RE = re.compile(
    r"(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2}|\d+(?:[.,]\d+)?\s*(?:tín chỉ|tin chi|triệu|trieu|đồng|dong|đơn vị|don vi|ngày|ngay|năm|nam|%))",
    re.IGNORECASE,
)

_ROMAN_TO_INT = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
}

_SEMESTER_SLOT_RE = re.compile(
    r"\b(?:hoc\s*ky|hk)\s*([1-9]\d?|viii|vii|vi|iv|ix|iii|ii|i|v|x|he)\b",
    re.IGNORECASE,
)
_ACAD_YEAR_SLOT_RE = re.compile(
    r"\b(?:nam\s*hoc|nien\s*khoa)\s*(20\d{2})\s*[-–/]\s*(20\d{2})\b",
    re.IGNORECASE,
)
_STUDY_YEAR_SLOT_RE = re.compile(
    r"\b(?:nam\s+thu\s*([1-6])|(?:sinh\s*vien|sv)\s+nam\s*(?:thu\s*)?([1-6]))\b",
    re.IGNORECASE,
)
_ROUND_SLOT_RE = re.compile(r"\b(?:dot|giai\s*doan|lan)\s*([1-9]\d?)\b", re.IGNORECASE)
_LEGAL_SEC_SLOT_RE = re.compile(
    r"\b(?:dieu|chuong|muc|phan)\s*([1-9]\d?|viii|vii|vi|iv|ix|iii|ii|i|v|x)\b",
    re.IGNORECASE,
)
_PROGRAM_TRACK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("tien_tien", re.compile(r"\b(?:chuong\s*trinh\s*tien\s*tien|cttt)\b", re.IGNORECASE)),
    ("chat_luong_cao", re.compile(r"\b(?:chat\s*luong\s*cao|clc)\b", re.IGNORECASE)),
    ("tai_nang", re.compile(r"\b(?:cu\s*nhan\s*tai\s*nang|cntn|tai\s*nang)\b", re.IGNORECASE)),
    ("chinh_quy", re.compile(r"\b(?:he\s*chinh\s*quy|dai\s*tra|chinh\s*quy)\b", re.IGNORECASE)),
    ("tu_xa", re.compile(r"\b(?:dao\s*tao\s*tu\s*xa|he\s*tu\s*xa)\b", re.IGNORECASE)),
    ("lien_thong", re.compile(r"\blien\s*thong\b", re.IGNORECASE)),
    ("sau_dai_hoc", re.compile(r"\b(?:sau\s*dai\s*hoc|thac\s*si|tien\s*si)\b", re.IGNORECASE)),
)


def _norm_slot_num(val: str) -> str:
    low = val.strip().lower()
    return _ROMAN_TO_INT.get(low, low.lstrip("0") or low)


def extract_partition_slots(text: str) -> Dict[str, set[str]]:
    """Extract administrative partition slots (semester, academic year, round, legal section, program track).

    Two documents that explicitly specify disjoint values on any partition slot describe
    complementary partitions (e.g., Semester 6 vs Semester 7, Round 1 vs Round 2) rather than
    conflicting assertions about the same proposition.
    """
    folded = strip_vietnamese_accents((text or "").lower())
    slots: Dict[str, set[str]] = {
        "semester": set(),
        "academic_year": set(),
        "study_year": set(),
        "round_phase": set(),
        "legal_section": set(),
        "program_track": set(),
    }
    for m in _SEMESTER_SLOT_RE.finditer(folded):
        slots["semester"].add(_norm_slot_num(m.group(1)))
    for m in _ACAD_YEAR_SLOT_RE.finditer(folded):
        slots["academic_year"].add(f"{m.group(1)}-{m.group(2)}")
    for m in _STUDY_YEAR_SLOT_RE.finditer(folded):
        val = m.group(1) or m.group(2)
        if val:
            slots["study_year"].add(_norm_slot_num(val))
    for m in _ROUND_SLOT_RE.finditer(folded):
        slots["round_phase"].add(_norm_slot_num(m.group(1)))
    for m in _LEGAL_SEC_SLOT_RE.finditer(folded):
        slots["legal_section"].add(_norm_slot_num(m.group(1)))
    for label, pat in _PROGRAM_TRACK_PATTERNS:
        if pat.search(folded):
            slots["program_track"].add(label)
    return slots


def _slots_disjoint(s1: Dict[str, set[str]], s2: Dict[str, set[str]]) -> bool:
    for dim in s1:
        if s1[dim] and s2[dim] and not (s1[dim] & s2[dim]):
            return True
    return False


def are_disjoint_partitions(c1: Chunk, c2: Chunk) -> bool:
    """Return True if two chunks belong to strictly disjoint structural/administrative partitions."""
    # Tier 1: Explicit structural metadata (title + heading path)
    meta1 = f"{c1.title} {' '.join(c1.heading_path)}"
    meta2 = f"{c2.title} {' '.join(c2.heading_path)}"
    if _slots_disjoint(extract_partition_slots(meta1), extract_partition_slots(meta2)):
        return True

    # Tier 2: Primary opening clause of each chunk (handles generic titles + prerequisite cross-mentions)
    lead1 = (c1.text.splitlines()[0] if c1.text.splitlines() else c1.text)[:64]
    lead2 = (c2.text.splitlines()[0] if c2.text.splitlines() else c2.text)[:64]
    if _slots_disjoint(extract_partition_slots(lead1), extract_partition_slots(lead2)):
        return True

    # Tier 3: Full-text partition slots
    full1 = f"{meta1} {c1.text}"
    full2 = f"{meta2} {c2.text}"
    return _slots_disjoint(extract_partition_slots(full1), extract_partition_slots(full2))


def parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", value.strip())
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def check_chunk_temporal_applicability(chunk: Chunk, plan: QueryPlan) -> Tuple[bool, str]:
    """Check whether chunk is applicable at plan.as_of_date under half-open [effective_from, effective_to)."""
    if chunk.doc_status == DocStatus.QUARANTINED:
        return False, "quarantined"

    as_of = parse_iso_date(plan.as_of_date)
    eff_from = parse_iso_date(chunk.effective_from)
    eff_to = parse_iso_date(chunk.effective_to)

    if chunk.doc_status == DocStatus.WITHDRAWN:
        return False, "withdrawn"

    if chunk.doc_status == DocStatus.SUPERSEDED and plan.temporal_mode != TemporalMode.HISTORICAL:
        return False, "superseded_for_current_query"

    if as_of is not None:
        if eff_from is not None and as_of < eff_from:
            return False, f"not_yet_effective:{chunk.effective_from}"
        if eff_to is not None and as_of >= eff_to:
            return False, f"expired_before_as_of:{chunk.effective_to}"

    if plan.requested_cohort and chunk.cohort:
        if plan.requested_cohort.upper() != chunk.cohort.upper():
            return False, f"cohort_mismatch:{chunk.cohort}!={plan.requested_cohort}"

    if eff_from is not None or eff_to is not None:
        if plan.temporal_mode == TemporalMode.HISTORICAL:
            return True, f"historical_valid:{chunk.effective_from or '?'}..{chunk.effective_to or 'open'}"
        return True, f"effective_at:{plan.as_of_date}"

    if chunk.published_at:
        return True, f"published:{chunk.published_at}"
    return True, "date_unknown"


@dataclass
class TemporalDecision:
    freshness_state: FreshnessState
    applicable_candidates: List[Candidate] = field(default_factory=list)
    excluded_reasons: Dict[str, str] = field(default_factory=dict)
    applicability_by_chunk: Dict[str, str] = field(default_factory=dict)
    conflict_chunk_ids: List[str] = field(default_factory=list)
    ambiguous_cohorts: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _extract_factual_signatures(text: str) -> set[str]:
    return {re.sub(r"\s+", " ", m.group(1).strip().lower()) for m in _NUMBER_UNIT_RE.finditer(text or "")}


def evaluate_temporal_policy(
    plan: QueryPlan,
    candidates: Sequence[Candidate],
    chunks_by_id: Dict[str, Chunk],
) -> TemporalDecision:
    """Filter candidates by effective interval, status, cohort, authority, and detect conflicts/ambiguity."""
    applicable: List[Candidate] = []
    excluded: Dict[str, str] = {}
    app_labels: Dict[str, str] = {}
    warnings: List[str] = []

    saw_withdrawn = False
    saw_expired = False

    for cand in candidates:
        ch = chunks_by_id.get(cand.chunk_id)
        if ch is None:
            excluded[cand.chunk_id] = "chunk_missing"
            continue
        ok, reason = check_chunk_temporal_applicability(ch, plan)
        if not ok:
            excluded[cand.chunk_id] = reason
            if reason == "withdrawn":
                saw_withdrawn = True
            if reason.startswith(("expired", "superseded")):
                saw_expired = True
            continue
        applicable.append(cand)
        app_labels[cand.chunk_id] = reason

    if not applicable:
        if saw_withdrawn:
            warnings.append("all_matching_documents_withdrawn")
        if saw_expired:
            warnings.append("only_superseded_or_expired_documents_found")
        state = FreshnessState.STALE if (saw_expired or saw_withdrawn) else FreshnessState.UNAVAILABLE
        return TemporalDecision(
            freshness_state=state,
            applicable_candidates=[],
            excluded_reasons=excluded,
            applicability_by_chunk=app_labels,
            warnings=warnings,
        )

    # Check cohort ambiguity: ONLY when the top-ranked applicable document itself is cohort-specific
    # and another top candidate for the SAME entity/topic specifies a DIFFERENT active cohort!
    if not plan.requested_cohort and applicable:
        top_ch = chunks_by_id[applicable[0].chunk_id]
        if top_ch.cohort:
            q_codes = {c.upper() for c in plan.exact_terms if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
            top_codes = {c.upper() for c in extract_exact_codes(f"{top_ch.title} {top_ch.text}") if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
            cohorts_seen: Dict[str, List[Chunk]] = {top_ch.cohort.upper(): [top_ch]}
            for cand in applicable[1:6]:
                ch = chunks_by_id[cand.chunk_id]
                if not ch.cohort:
                    continue
                ch_codes = {c.upper() for c in extract_exact_codes(f"{ch.title} {ch.text}") if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
                if q_codes and not (ch_codes & q_codes):
                    continue
                if (top_codes or ch_codes) and not (top_codes & ch_codes):
                    continue
                cohorts_seen.setdefault(ch.cohort.upper(), []).append(ch)
            if len(cohorts_seen) >= 2:
                sig_sets = [
                    set().union(*(_extract_factual_signatures(c.text) for c in clist))
                    for clist in cohorts_seen.values()
                ]
                if any(sig_sets) and len({frozenset(s) for s in sig_sets if s}) >= 2:
                    return TemporalDecision(
                        freshness_state=FreshnessState.UNKNOWN_DATE,
                        applicable_candidates=applicable,
                        excluded_reasons=excluded,
                        applicability_by_chunk=app_labels,
                        ambiguous_cohorts=sorted(cohorts_seen.keys()),
                        warnings=["cohort_ambiguity_detected"],
                    )

    # Authority-aware sorting (preserve retrieval rank within same authority tier)
    applicable.sort(
        key=lambda c: (
            chunks_by_id[c.chunk_id].authority_tier,
            c.rank,
            c.chunk_id,
        )
    )

    # Same-authority conflict detection for same cohort & overlapping applicability
    top_tier = chunks_by_id[applicable[0].chunk_id].authority_tier
    same_tier_docs: List[Chunk] = []
    seen_doc_versions: set[Tuple[str, str]] = set()
    for cand in applicable[:5]:
        ch = chunks_by_id[cand.chunk_id]
        if ch.authority_tier != top_tier:
            continue
        key = (ch.doc_id, ch.version_id)
        if key not in seen_doc_versions:
            seen_doc_versions.add(key)
            same_tier_docs.append(ch)

    conflict_ids: List[str] = []
    if len(same_tier_docs) >= 2:
        q_codes = {c.upper() for c in plan.exact_terms if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
        # Check if two distinct docs at same authority tier & same cohort & SAME entity/code state conflicting values
        for i in range(len(same_tier_docs)):
            for j in range(i + 1, len(same_tier_docs)):
                c1, c2 = same_tier_docs[i], same_tier_docs[j]
                if c1.doc_id == c2.doc_id:
                    continue
                if (c1.cohort or "").upper() != (c2.cohort or "").upper():
                    continue
                codes1 = {c.upper() for c in extract_exact_codes(f"{c1.title} {c1.text}") if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
                codes2 = {c.upper() for c in extract_exact_codes(f"{c2.title} {c2.text}") if not re.match(r"^(?:K\d{2}|SIM\d{2})$", c.upper())}
                # Different policy/course codes NEVER conflict with each other!
                if (codes1 or codes2) and not (codes1 & codes2):
                    continue
                # If query specifies a specific policy/course code, both conflicting docs must refer to it
                if q_codes and not ((codes1 & q_codes) and (codes2 & q_codes)):
                    continue
                # Strictly disjoint administrative partitions (e.g., Semester 6 vs Semester 7,
                # Academic Year 2023-2024 vs 2024-2025, Round 1 vs Round 2, Track A vs Track B)
                # are complementary documents, NEVER conflicts!
                if are_disjoint_partitions(c1, c2):
                    continue
                # High-precision same-proposition check: strip numbers/dates and require strong
                # structural token Jaccard similarity (>= 0.55) so complementary documents
                # (e.g., Semester 1 vs Semester 2, or two different events) NEVER false-trigger conflict!
                body1_nonum = re.sub(r"\d+(?:[/.\-,]\d+)*", " ", c1.text.lower())
                body2_nonum = re.sub(r"\d+(?:[/.\-,]\d+)*", " ", c2.text.lower())
                t1 = set(re.findall(r"[^\W_\d]{2,}", body1_nonum))
                t2 = set(re.findall(r"[^\W_\d]{2,}", body2_nonum))
                union_len = len(t1 | t2)
                jaccard = (len(t1 & t2) / union_len) if union_len else 0.0
                if jaccard < 0.55:
                    continue
                sig1 = _extract_factual_signatures(c1.text)
                sig2 = _extract_factual_signatures(c2.text)
                if (sig1 and sig2 and sig1 != sig2 and not sig1.issubset(sig2) and not sig2.issubset(sig1)):
                    def _cats(sigs: set[str]) -> set[str]:
                        cats = set()
                        for s in sigs:
                            if "/" in s or re.match(r"^\d{4}-\d{2}-\d{2}$", s):
                                cats.add("date")
                            for unit in ("tín chỉ", "tin chi", "triệu", "trieu", "đồng", "dong", "đơn vị", "don vi", "%"):
                                if unit in s:
                                    cats.add(unit)
                        return cats

                    if _cats(sig1) & _cats(sig2):
                        conflict_ids.extend([c1.chunk_id, c2.chunk_id])

    if conflict_ids:
        dedup_conflicts = list(dict.fromkeys(conflict_ids))
        return TemporalDecision(
            freshness_state=FreshnessState.CONFLICT,
            applicable_candidates=applicable,
            excluded_reasons=excluded,
            applicability_by_chunk=app_labels,
            conflict_chunk_ids=dedup_conflicts,
            warnings=["conflicting_same_authority_evidence"],
        )

    # Determine freshness state
    top_chunk = chunks_by_id[applicable[0].chunk_id]
    if plan.temporal_mode == TemporalMode.HISTORICAL and (top_chunk.effective_from or top_chunk.published_at):
        state = FreshnessState.HISTORICAL_VALID
    elif top_chunk.effective_from or top_chunk.last_verified_at:
        state = FreshnessState.FRESH_ENOUGH
    else:
        state = FreshnessState.UNKNOWN_DATE
        if plan.temporal_mode == TemporalMode.CURRENT:
            warnings.append("current_query_matched_undated_source")

    return TemporalDecision(
        freshness_state=state,
        applicable_candidates=applicable,
        excluded_reasons=excluded,
        applicability_by_chunk=app_labels,
        warnings=warnings,
    )
