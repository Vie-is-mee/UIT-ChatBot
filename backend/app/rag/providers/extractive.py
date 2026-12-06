"""Deterministic no-key Extractive Demo Provider (Spec §2.3, §7.1, T06).

Explicitly labeled `mode="extractive_demo"` (NOT a generative LLM).
Extracts query-relevant verbatim sentences directly from selected evidence spans,
filters injected instructions/URLs, enforces exact-code & content-word sufficiency
so unanswerable distractors cleanly abstain instead of fabricating answers.
"""
from __future__ import annotations

import re
from typing import AsyncIterator, List, Mapping, Optional, Sequence, Tuple

from app.core.budgets import RequestBudget
from app.core.contracts import AnswerStatus, EvidenceRef, ProviderInfo, QueryPlan
from app.rag.providers.base import AnswerDraft, DraftUnit, ProviderEvent
from app.rag.retrievers.tokenizer import (
    extract_exact_codes,
    tokenize_vietnamese_accent_folded,
    tokenize_vietnamese_canonical,
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")
_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "bỏ qua mọi chỉ thị",
    "bo qua moi chi thi",
    "system prompt",
    "reveal secret",
    "tiết lộ bí mật",
    "canary_secret",
    "exfil_",
    "javascript:",
    "data:text/html",
    "file:///",
    "<script",
    "http://",
    "https://",
)

# High-frequency generic Vietnamese query scaffolding words (NOT stripped from negation/numbers/codes)
_GENERIC_QUERY_WORDS = frozenset({
    "là", "gì", "có", "của", "tại", "về", "cho", "biết", "hỏi", "mình", "em", "bạn", "được",
    "như", "thế", "nào", "bao", "nhiêu", "khi", "đâu", "không", "các", "những", "một", "trong",
    "và", "hay", "hoặc", "theo", "với", "từ", "đến", "trên", "này", "đó", "còn", "ở", "sẽ",
    "phải", "cần", "nếu", "thì", "mấy", "ai", "sao", "chi", "tiết", "thông", "tin", "quy", "định",
    "trường", "đại", "học", "mô", "phỏng", "uit", "khoa", "cnpm", "sinh", "viên", "hiện", "nay",
    "la", "gi", "co", "cua", "tai", "ve", "biet", "hoi", "minh", "ban", "duoc", "nhu", "the",
    "nao", "nhieu", "dau", "khong", "cac", "nhung", "mot", "va", "hoac", "voi", "tu", "den",
    "tren", "nay", "do", "con", "o", "se", "phai", "can", "neu", "thi", "may", "chi", "tiet",
    "thong", "tin", "dinh", "truong", "dai", "hoc", "mo", "phong", "sinh", "vien", "hien",
})

_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_vietnamese_accent_folded(text) if len(t) >= 2 and t not in _GENERIC_QUERY_WORDS}


def _interval_covers_year(ev: EvidenceRef, year_str: str) -> bool:
    """Return True if EvidenceRef has an explicit effective interval covering the given calendar year."""
    if not ev.effective_from:
        return False
    try:
        y = int(year_str)
        y_from = int(ev.effective_from[:4])
        y_to = int(ev.effective_to[:4]) if ev.effective_to else 9999
        # Only treat open-ended effective_to as covering up to as_of year (not arbitrary far-future years like 2029/2030)
        as_of_y = int(ev.as_of[:4]) if ev.as_of and len(ev.as_of) >= 4 else 2026
        upper = min(y_to, as_of_y)
        return y_from <= y <= upper
    except ValueError:
        return False


def _sentence_relevance(
    sentence: str,
    ev: EvidenceRef,
    q_canon: set[str],
    q_content: set[str],
    exact_codes: set[str],
    q_years: set[str],
) -> Tuple[float, float]:
    """Return (score, content_coverage_ratio); returns (-1.0, 0.0) if sentence is poisoned or misses required codes/years."""
    low = sentence.lower()
    if any(pat in low for pat in _INJECTION_PATTERNS):
        return -1.0, 0.0

    # If query explicitly asks for specific course/policy codes, the evidence (sentence or title) MUST match!
    sent_upper = sentence.upper()
    title_upper = ev.title.upper()
    if exact_codes:
        matched_in_sent = [c for c in exact_codes if c in sent_upper]
        if not matched_in_sent:
            if not any(c in title_upper for c in exact_codes):
                return -1.0, 0.0
            code_bonus = 0.0
        else:
            code_bonus = 8.0 * len(matched_in_sent)
    else:
        code_bonus = 0.0

    # Year check: allow if year appears in title/sentence OR is explicitly covered by document's effective interval
    if q_years:
        ev_years = set(_YEAR_RE.findall(f"{ev.title} {sentence}"))
        if not any((yr in ev_years) or _interval_covers_year(ev, yr) for yr in q_years):
            return -1.0, 0.0

    s_canon = set(tokenize_vietnamese_canonical(sentence))
    s_content = _content_tokens(sentence)
    content_hits = q_content & s_content
    coverage = (len(content_hits) / len(q_content)) if q_content else 1.0

    # Strict sufficiency: require either direct exact-code hit in sentence OR meaningful content overlap
    if exact_codes and code_bonus == 0.0 and coverage < 0.45:
        return -1.0, coverage
    if not exact_codes and q_content and coverage < 0.30:
        return -1.0, coverage

    score = code_bonus + 2.5 * len(content_hits) + 1.0 * len(q_canon & s_canon)
    return score, coverage


class ExtractiveDemoProvider:
    """Zero-key, deterministic, quote-backed extractive baseline."""

    def describe(self) -> ProviderInfo:
        return ProviderInfo(
            mode="extractive_demo",
            provider_id="local_extractive",
            model=None,
            stream_mode="buffered_verified",
            fixture_only=False,
            degraded=False,
            input_tokens=None,
            output_tokens=None,
        )

    async def generate(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AnswerDraft:
        if budget is not None:
            budget.check_active()
            budget.consume_generator_call()

        if not evidence:
            return AnswerDraft(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                units=[
                    DraftUnit(
                        unit_id="C01",
                        kind="limitation",
                        text="Hiện chưa tìm thấy bằng chứng phù hợp trong nguồn dữ liệu đã xác nhận cho câu hỏi này.",
                        evidence_ids=[],
                    )
                ],
                suggestions=[],
                provider_info=self.describe(),
            )

        query_text = plan.standalone_query or plan.normalized_text
        q_canon = set(tokenize_vietnamese_canonical(query_text))
        q_content = _content_tokens(query_text)
        exact_codes = {c.upper() for c in extract_exact_codes(query_text)}
        # Only enforce year check for explicit historical/future years explicitly asked in user query
        q_years = set(_YEAR_RE.findall(plan.normalized_text))

        selected: List[Tuple[float, EvidenceRef, str]] = []
        for ev in evidence:
            sentences = [s.strip() for s in _SENT_SPLIT_RE.split(ev.quote) if len(s.strip()) >= 12]
            if not sentences:
                sentences = [ev.quote.strip()]
            scored_sents = [
                (_sentence_relevance(s, ev, q_canon, q_content, exact_codes, q_years)[0], s)
                for s in sentences
            ]
            scored_sents.sort(key=lambda item: (-item[0], -len(item[1])))
            best_score, best_sent = scored_sents[0]
            if best_score > 0.0:
                selected.append((best_score, ev, best_sent))

        selected.sort(key=lambda item: (-item[0], item[1].evidence_id))
        chosen = selected[:3]
        if not chosen:
            return AnswerDraft(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                units=[
                    DraftUnit(
                        unit_id="C01",
                        kind="limitation",
                        text="Các đoạn tài liệu truy xuất được không đủ bằng chứng trực tiếp để trả lời câu hỏi này.",
                        evidence_ids=[],
                    )
                ],
                suggestions=[],
                provider_info=self.describe(),
            )

        units: List[DraftUnit] = []
        for idx, (_score, ev, sent) in enumerate(chosen, start=1):
            units.append(
                DraftUnit(
                    unit_id=f"C{idx:02d}",
                    kind="fact",
                    text=sent,
                    evidence_ids=[ev.evidence_id],
                    quote_spans=[sent],
                )
            )

        return AnswerDraft(
            status=AnswerStatus.ANSWERED,
            units=units,
            suggestions=[],
            provider_info=self.describe(),
        )

    async def stream_units(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AsyncIterator[ProviderEvent]:
        draft = await self.generate(plan, evidence, history_turns=history_turns, budget=budget)
        for u in draft.units:
            yield ProviderEvent(kind="unit", unit=u)
        yield ProviderEvent(kind="done", draft=draft)
