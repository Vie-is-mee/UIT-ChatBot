"""Query planning, scope detection, temporal/cohort extraction, and bounded history resolution."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

from app.core.auth import generate_opaque_id
from app.core.contracts import (
    PrivacyClass,
    QueryIntent,
    QueryPlan,
    ScopeValue,
    TemporalMode,
    normalize_nfc,
)
from app.rag.retrievers.tokenizer import extract_exact_codes, strip_vietnamese_accents

_VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

_CNPM_HINTS = (
    "cnpm",
    "công nghệ phần mềm",
    "cong nghe phan mem",
    "khoa phần mềm",
    "khoa phan mem",
    "software engineering",
    "kỹ thuật phần mềm",
    "ky thuat phan mem",
    "khoa se",
    "selab",
    "se.uit.edu.vn",
    "se1",
    "se2",
    "se3",
    "se4",
)

_UIT_HINTS = (
    "uit",
    "đại học công nghệ thông tin",
    "dai hoc cong nghe thong tin",
    "toàn trường",
    "toan truong",
    "hiệu trưởng",
    "hieu truong",
    "tuyển sinh",
    "tuyen sinh",
    "thành lập",
    "thanh lap",
    "ban giám hiệu",
    "ban giam hieu",
    "học phí",
    "hoc phi",
)

_CURRENT_HINTS = (
    "hiện tại",
    "hien tai",
    "hiện nay",
    "hien nay",
    "bây giờ",
    "bay gio",
    "năm nay",
    "nam nay",
    "mới nhất",
    "moi nhat",
    "đang áp dụng",
    "dang ap dung",
    "hiện hành",
    "hien hanh",
    "current",
    "latest",
)

_HISTORICAL_HINTS = (
    "năm 20",
    "nam 20",
    "giai đoạn",
    "giai doan",
    "trước đây",
    "truoc day",
    "lịch sử",
    "lich su",
    "vào năm",
    "vao nam",
    "tính đến năm",
    "tinh den nam",
    "năm 19",
)

_PRONOUN_HINTS = (
    "nó ",
    " no ",
    "ngành đó",
    "nganh do",
    "môn đó",
    "mon do",
    "khóa đó",
    "khoa do",
    "khoá đó",
    "chính sách đó",
    "chinh sach do",
    "trường đó",
    "truong do",
    "hạn của nó",
    "han cua no",
    "học phí của nó",
    "hoc phi cua no",
    "còn hạn",
    "con han",
    "còn học phí",
    "con hoc phi",
    "hạn đăng ký của",
    "thế còn",
    "the con",
)

_COHORT_RE = re.compile(r"\b(K\d{2}|SIM\d{2}|khóa\s*\d{2,4}|khoá\s*\d{2,4}|khoa\s*\d{2,4})\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_VN_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_PERSONAL_SENSITIVE_RE = re.compile(r"\b(?:mssv|mã số sinh viên|cccd|cmnd|email cá nhân)\b", re.IGNORECASE)

_COHORT_SENSITIVE_TOPICS = (
    "học phí của em",
    "hoc phi cua em",
    "học phí của mình",
    "hoc phi cua minh",
    "hạn đăng ký của em",
    "han dang ky cua em",
    "điều kiện tốt nghiệp của em",
    "dieu kien tot nghiep cua em",
    "số tín chỉ tối thiểu của em",
)


def default_as_of_date() -> str:
    return datetime.now(_VN_TZ).date().isoformat()


def _extract_cohort(text: str) -> Optional[str]:
    m = _COHORT_RE.search(text)
    if not m:
        return None
    val = re.sub(r"\s+", "", m.group(1)).upper()
    if val.startswith(("KHÓA", "KHOÁ", "KHOA")):
        digits = re.sub(r"\D", "", val)
        return f"K{digits}" if digits else val
    return val


def _extract_explicit_as_of(text: str) -> Optional[str]:
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        return m_iso.group(1)
    m_vn = _VN_DATE_RE.search(text)
    if m_vn:
        day, month, year = int(m_vn.group(1)), int(m_vn.group(2)), int(m_vn.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def _detect_intent(text_lower: str, mode: str) -> QueryIntent:
    if mode == "story" or any(k in text_lower for k in ("kể chuyện", "kể về", "storytelling", "hành trình", "cột mốc")):
        return QueryIntent.STORY
    if any(k in text_lower for k in ("so sánh", "khác nhau", "giống nhau", "compare")):
        return QueryIntent.COMPARISON
    if any(k in text_lower for k in ("danh sách", "gồm những", "những ngành", "những môn", "liệt kê", "bao gồm")):
        return QueryIntent.LIST
    if any(k in text_lower for k in ("cách ", "quy trình", "hướng dẫn", "làm sao", "thủ tục", "đăng ký")):
        return QueryIntent.PROCEDURAL
    if any(k in text_lower for k in ("lịch sử", "thành lập", "ra đời", "năm 2006", "năm 2008")):
        return QueryIntent.HISTORY
    if any(k in text_lower for k in ("ai là", "bao nhiêu", "khi nào", "ngày nào", "hạn ", "mã môn", "là gì", "ở đâu")):
        return QueryIntent.FACTOID
    return QueryIntent.OTHER


def _detect_effective_scopes(text_lower: str, folded: str, requested: ScopeValue) -> List[str]:
    if requested == ScopeValue.UIT:
        return ["uit"]
    if requested == ScopeValue.CNPM:
        return ["cnpm"]

    cnpm_hits = sum(1 for h in _CNPM_HINTS if h in text_lower or h in folded)
    uit_hits = sum(1 for h in _UIT_HINTS if h in text_lower or h in folded)
    if cnpm_hits > 0 and uit_hits > 0:
        return ["uit", "cnpm"]
    if cnpm_hits > 0:
        return ["cnpm", "uit"]  # primary cnpm, allow cross-scope fallback
    return ["uit", "cnpm"]


def build_query_plan(
    query: str,
    *,
    scope_requested: ScopeValue = ScopeValue.AUTO,
    as_of_date: Optional[str] = None,
    mode: str = "normal",
    history_turns: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_live: bool = False,
    candidate_budget: int = 20,
) -> QueryPlan:
    original = query or ""
    normalized = " ".join(normalize_nfc(original).strip().split())
    lower = normalized.lower()
    folded = strip_vietnamese_accents(lower)

    explicit_date = _extract_explicit_as_of(normalized)
    effective_as_of = as_of_date or explicit_date or default_as_of_date()

    requested_cohort = _extract_cohort(normalized)
    years = _YEAR_RE.findall(normalized)
    requested_year = years[0] if years else None

    # Temporal mode
    if explicit_date or any(h in lower or h in folded for h in _HISTORICAL_HINTS):
        temporal_mode = TemporalMode.HISTORICAL
        if not as_of_date and not explicit_date and requested_year:
            effective_as_of = f"{requested_year}-12-31"
    elif any(h in lower or h in folded for h in _CURRENT_HINTS):
        temporal_mode = TemporalMode.CURRENT
    else:
        temporal_mode = TemporalMode.UNSPECIFIED

    exact_terms = extract_exact_codes(normalized)
    entities = list(exact_terms)
    if requested_cohort and requested_cohort not in entities:
        entities.append(requested_cohort)

    # Privacy classification
    has_history = bool(history_turns)
    if _PERSONAL_SENSITIVE_RE.search(normalized):
        privacy_class = PrivacyClass.SENSITIVE
    elif has_history:
        privacy_class = PrivacyClass.SESSION_CONTEXT
    else:
        privacy_class = PrivacyClass.PUBLIC_STATELESS

    # Bounded deterministic multi-turn coreference resolution from prior USER turns ONLY
    standalone_query: Optional[str] = None
    rewrite_used = False
    rewrite_reason: Optional[str] = None

    needs_coref = has_history and (
        any(p in f" {lower} " or p in f" {folded} " for p in _PRONOUN_HINTS)
        or (len(normalized.split()) <= 6 and not exact_terms and not requested_cohort)
    )
    if needs_coref and history_turns:
        # Walk prior USER questions (never ungrounded assistant text) to carry anchor entities/cohort
        anchor_terms: List[str] = []
        anchor_cohort: Optional[str] = None
        anchor_subject: Optional[str] = None
        for turn in reversed(history_turns[-3:]):
            prev_q = normalize_nfc(str(turn.get("question", "")))
            if not anchor_cohort:
                anchor_cohort = _extract_cohort(prev_q)
            codes = extract_exact_codes(prev_q)
            for c in codes:
                if c not in anchor_terms and c not in exact_terms:
                    anchor_terms.append(c)
            if not anchor_subject and prev_q.strip():
                anchor_subject = prev_q.strip()[:120]

        if anchor_cohort and not requested_cohort:
            requested_cohort = anchor_cohort
            if anchor_cohort not in entities:
                entities.append(anchor_cohort)
        for t in anchor_terms:
            if t not in exact_terms:
                exact_terms.append(t)
            if t not in entities:
                entities.append(t)

        if anchor_terms or anchor_cohort:
            prefix = " ".join(dict.fromkeys(([anchor_cohort] if anchor_cohort else []) + anchor_terms))
            standalone_query = f"{normalized} ({prefix})"
            rewrite_used = True
            rewrite_reason = "history_user_entity_carryover"
        elif anchor_subject:
            standalone_query = f"{normalized} — ngữ cảnh trước: {anchor_subject}"
            rewrite_used = True
            rewrite_reason = "history_user_topic_carryover"

    # Scope detection (uses standalone query if rewritten)
    scope_basis_lower = (standalone_query or normalized).lower()
    scope_effective = _detect_effective_scopes(
        scope_basis_lower, strip_vietnamese_accents(scope_basis_lower), scope_requested
    )

    # Ambiguity / missing cohort detection
    needs_clarification = False
    clarification_reason: Optional[str] = None
    if (
        not requested_cohort
        and not requested_year
        and any(phrase in lower or phrase in folded for phrase in _COHORT_SENSITIVE_TOPICS)
    ):
        needs_clarification = True
        clarification_reason = "missing_cohort_or_academic_year"

    return QueryPlan(
        query_id=generate_opaque_id("qry"),
        original_text=original,
        normalized_text=normalized,
        standalone_query=standalone_query,
        scope_requested=scope_requested,
        scope_effective=scope_effective,
        intent=_detect_intent(lower, mode),
        temporal_mode=temporal_mode,
        as_of_date=effective_as_of,
        requested_cohort=requested_cohort,
        requested_academic_year=requested_year,
        entities=entities,
        exact_terms=exact_terms,
        constraints=[],
        needs_clarification=needs_clarification,
        clarification_reason=clarification_reason,
        rewrite_used=rewrite_used,
        rewrite_reason=rewrite_reason,
        candidate_budget=candidate_budget,
        privacy_class=privacy_class,
        live_allowed=bool(allow_live and privacy_class != PrivacyClass.SENSITIVE),
        mode="story" if mode == "story" else "normal",
    )
