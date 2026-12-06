"""Deterministic trusted citation, span, numeric/date/code, and conflict verifier (Spec §7.2).

Key honesty invariant:
- Structural & exact-span validation sets `support_status="span_verified"`.
- `semantic_status` remains `"not_checked"` unless explicitly verified by a separate semantic judge/human.
- Unsupported/fabricated citations or ungrounded numeric/date/code assertions are REJECTED/DROPPED
  (converting the answer to `partial` or `insufficient_evidence`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from app.core.contracts import (
    AnswerStatus,
    ClaimSupportStatus,
    ClaimUnit,
    EvidenceRef,
    FreshnessState,
    QueryPlan,
    SemanticStatus,
    normalize_nfc,
)
from app.ingestion.safe_fetch import DEFAULT_ALLOWED_HOSTS, normalize_and_validate_url
from app.rag.providers.base import AnswerDraft, DraftUnit
from app.rag.retrievers.tokenizer import extract_exact_codes

_UNSAFE_SCHEME_RE = re.compile(r"(?:javascript|data|file|vbscript):", re.IGNORECASE)
_HTTP_URL_RE = re.compile(r"https?://[^\s<>\"'()\[\]{}\\]+", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_VN_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_INJECTION_ECHO_RE = re.compile(
    r"(?:SYSTEM_PROMPT_LEAK|CANARY_SECRET|ignore previous instructions|javascript:)",
    re.IGNORECASE,
)


def _extract_normalized_dates(text: str) -> set[str]:
    dates: set[str] = set()
    for y, m, d in _ISO_DATE_RE.findall(text):
        dates.add(f"{int(y):04d}-{int(m):02d}-{int(d):02d}")
    for d, m, y in _VN_DATE_RE.findall(text):
        dates.add(f"{int(y):04d}-{int(m):02d}-{int(d):02d}")
    return dates


def _extract_normalized_numbers(text: str) -> set[str]:
    # Normalize Vietnamese decimal comma vs dot and leading integer zeros without int() (immune to 4300-digit DoS)
    nums: set[str] = set()
    for raw in _NUM_RE.findall(text):
        norm = raw.replace(",", ".")
        if "." in norm:
            left, right = norm.split(".", 1)
            left_clean = left.lstrip("0") or "0"
            right_clean = right.rstrip("0") or "0"
            nums.add(f"{left_clean}.{right_clean}")
            nums.add(norm)
        else:
            nums.add(norm.lstrip("0") or "0")
    return nums


@dataclass
class VerificationResult:
    status: AnswerStatus
    claims: List[ClaimUnit] = field(default_factory=list)
    citations: List[EvidenceRef] = field(default_factory=list)
    rendered_answer: str = ""
    warnings: List[str] = field(default_factory=list)
    rejected_units: List[Tuple[str, str]] = field(default_factory=list)


def verify_unit(
    unit: DraftUnit,
    evidence_by_id: Dict[str, EvidenceRef],
) -> Tuple[ClaimUnit, List[str]]:
    """Verify a single draft unit strictly against turn-selected evidence."""
    text_nfc = normalize_nfc(unit.text).strip()
    if not text_nfc:
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind=unit.kind,
                text="",
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="empty_unit_text",
            ),
            [],
        )

    if _INJECTION_ECHO_RE.search(text_nfc):
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind=unit.kind,
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="prompt_injection_or_unsafe_scheme_detected",
            ),
            [],
        )

    if unit.kind != "fact":
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind=unit.kind,
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
            ),
            [],
        )

    # Factual unit checks:
    if _UNSAFE_SCHEME_RE.search(text_nfc):
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind="fact",
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="prompt_injection_or_unsafe_scheme_detected",
            ),
            [],
        )

    if not unit.evidence_ids:
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind="fact",
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="missing_evidence_ids",
            ),
            [],
        )

    # 1. Every evidence_id MUST exist in this turn's selected evidence
    valid_refs: List[EvidenceRef] = []
    seen_eids: set[str] = set()
    for eid in unit.evidence_ids:
        if eid not in evidence_by_id:
            return (
                ClaimUnit(
                    claim_id=unit.unit_id,
                    kind="fact",
                    text=text_nfc,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                    rejection_reason=f"unknown_evidence_id:{eid}",
                ),
                [],
            )
        if eid not in seen_eids:
            seen_eids.add(eid)
            valid_refs.append(evidence_by_id[eid])

    combined_quotes = "\n".join(normalize_nfc(ev.quote) for ev in valid_refs)

    # 1.5 Verify any http(s) URL in factual text is BOTH a strict HTTPS official *.uit.edu.vn host
    # (no userinfo, port 443, IDNA-parsed) AND grounded verbatim in the cited evidence quote/source_url.
    found_urls = _HTTP_URL_RE.findall(text_nfc)
    if found_urls:
        from urllib.parse import urlparse

        quotes_lower = combined_quotes.lower()
        source_urls_lower = {(ev.source_url or "").strip().rstrip("/").lower() for ev in valid_refs if ev.source_url}
        for raw_u in found_urls:
            cand_u = raw_u.rstrip(".,;:!?'\"])}>…")
            parsed_u = urlparse(cand_u)
            host_raw = (parsed_u.hostname or "").strip(".")
            try:
                host_ascii = host_raw.encode("idna").decode("ascii").lower() if host_raw else ""
            except UnicodeError:
                host_ascii = ""
            is_official_uit_https = (
                parsed_u.scheme.lower() == "https"
                and parsed_u.username is None
                and parsed_u.password is None
                and parsed_u.port in (None, 443)
                and (host_ascii == "uit.edu.vn" or host_ascii.endswith(".uit.edu.vn"))
            )
            if not is_official_uit_https:
                return (
                    ClaimUnit(
                        claim_id=unit.unit_id,
                        kind="fact",
                        text=text_nfc,
                        evidence_ids=[],
                        support_status=ClaimSupportStatus.UNVERIFIED,
                        semantic_status=SemanticStatus.NOT_CHECKED,
                        rejection_reason="model_invented_url_in_claim",
                    ),
                    [],
                )
            norm_u = cand_u.rstrip("/").lower()
            no_scheme = norm_u.split("://", 1)[1] if "://" in norm_u else norm_u
            if norm_u not in quotes_lower and no_scheme not in quotes_lower and norm_u not in source_urls_lower:
                return (
                    ClaimUnit(
                        claim_id=unit.unit_id,
                        kind="fact",
                        text=text_nfc,
                        evidence_ids=[],
                        support_status=ClaimSupportStatus.UNVERIFIED,
                        semantic_status=SemanticStatus.NOT_CHECKED,
                        rejection_reason="model_invented_url_in_claim",
                    ),
                    [],
                )

    # 2. If quote_spans supplied, every span MUST be a verbatim NFC substring (whitespace/case normalized)
    combined_norm = re.sub(r"\s+", " ", combined_quotes).lower()
    for span in unit.quote_spans:
        span_nfc = normalize_nfc(span).strip()
        if span_nfc and re.sub(r"\s+", " ", span_nfc).lower() not in combined_norm:
            return (
                ClaimUnit(
                    claim_id=unit.unit_id,
                    kind="fact",
                    text=text_nfc,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                    rejection_reason="quote_span_not_exact_substring",
                ),
                [],
            )

    # 3. Deterministic exact-code verification: any structured code in claim must appear in cited evidence
    claim_codes = set(extract_exact_codes(text_nfc))
    ev_codes = set(extract_exact_codes(combined_quotes))
    missing_codes = claim_codes - ev_codes
    if missing_codes:
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind="fact",
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason=f"ungrounded_codes:{','.join(sorted(missing_codes))}",
            ),
            [],
        )

    # 4. Deterministic date verification: normalized dates in claim must appear in cited evidence
    claim_dates = _extract_normalized_dates(text_nfc)
    ev_dates = _extract_normalized_dates(combined_quotes)
    if claim_dates and not claim_dates.issubset(ev_dates):
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind="fact",
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="ungrounded_date_mismatch",
            ),
            [],
        )

    # 5. Deterministic numeric verification: numbers in claim must appear in cited evidence
    claim_nums = _extract_normalized_numbers(text_nfc)
    ev_nums = _extract_normalized_numbers(combined_quotes)
    if claim_nums and not claim_nums.issubset(ev_nums):
        return (
            ClaimUnit(
                claim_id=unit.unit_id,
                kind="fact",
                text=text_nfc,
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
                rejection_reason="ungrounded_number_mismatch",
            ),
            [],
        )

    return (
        ClaimUnit(
            claim_id=unit.unit_id,
            kind="fact",
            text=text_nfc,
            evidence_ids=[ev.evidence_id for ev in valid_refs],
            support_status=ClaimSupportStatus.SPAN_VERIFIED,
            semantic_status=SemanticStatus.NOT_CHECKED,
        ),
        [ev.evidence_id for ev in valid_refs],
    )


def verify_draft(
    draft: AnswerDraft,
    evidence: Sequence[EvidenceRef],
    plan: QueryPlan,
    freshness_state: FreshnessState,
) -> VerificationResult:
    """Verify full AnswerDraft, drop unsupported factual claims, render bounded verified answer."""
    evidence_by_id = {ev.evidence_id: ev for ev in evidence}
    accepted_claims: List[ClaimUnit] = []
    rejected: List[Tuple[str, str]] = []
    cited_ids: List[str] = []
    warnings: List[str] = []

    factual_total = 0
    factual_accepted = 0

    for unit in draft.units[:12]:
        claim, used_eids = verify_unit(unit, evidence_by_id)
        if unit.kind == "fact":
            factual_total += 1
            if claim.support_status == ClaimSupportStatus.SPAN_VERIFIED:
                factual_accepted += 1
                accepted_claims.append(claim)
                for eid in used_eids:
                    if eid not in cited_ids:
                        cited_ids.append(eid)
            else:
                rejected.append((unit.unit_id, claim.rejection_reason or "rejected"))
                warnings.append(f"dropped_claim:{unit.unit_id}:{claim.rejection_reason}")
        else:
            if claim.rejection_reason is None and claim.text:
                accepted_claims.append(claim)
            elif claim.rejection_reason:
                rejected.append((unit.unit_id, claim.rejection_reason))
                warnings.append(f"dropped_unit:{unit.unit_id}:{claim.rejection_reason}")

    # Determine final status honestly
    if freshness_state == FreshnessState.CONFLICT:
        final_status = AnswerStatus.CONFLICTING_EVIDENCE
    elif draft.status in {AnswerStatus.NEEDS_CLARIFICATION, AnswerStatus.INSUFFICIENT_EVIDENCE}:
        final_status = draft.status
    elif factual_total > 0 and factual_accepted == 0:
        final_status = AnswerStatus.INSUFFICIENT_EVIDENCE
        accepted_claims.append(
            ClaimUnit(
                claim_id="C_FALLBACK",
                kind="limitation",
                text="Không thể xác minh bằng chứng cho các nhận định được tạo ra, nên hệ thống từ chối khẳng định thông tin chưa đủ căn cứ.",
                evidence_ids=[],
                support_status=ClaimSupportStatus.UNVERIFIED,
                semantic_status=SemanticStatus.NOT_CHECKED,
            )
        )
    elif factual_total > 0 and factual_accepted < factual_total:
        final_status = AnswerStatus.PARTIAL
    elif factual_accepted > 0:
        final_status = AnswerStatus.ANSWERED
    else:
        final_status = draft.status

    if freshness_state == FreshnessState.UNKNOWN_DATE and plan.temporal_mode.value == "current":
        warnings.append("dated_applicability_unconfirmed_for_current_query")

    # Render answer strictly from accepted units (never unverified raw text)
    lines: List[str] = []
    for cl in accepted_claims:
        if cl.kind == "fact" and cl.evidence_ids:
            cite_tag = " ".join(f"[{eid}]" for eid in cl.evidence_ids)
            lines.append(f"{cl.text} {cite_tag}")
        else:
            lines.append(cl.text)
    rendered = "\n\n".join(lines).strip()
    if not rendered:
        rendered = "Hiện chưa đủ bằng chứng xác thực để trả lời câu hỏi này."
        final_status = AnswerStatus.INSUFFICIENT_EVIDENCE

    citations = [evidence_by_id[eid] for eid in cited_ids if eid in evidence_by_id]
    return VerificationResult(
        status=final_status,
        claims=accepted_claims,
        citations=citations,
        rendered_answer=rendered,
        warnings=warnings,
        rejected_units=rejected,
    )
