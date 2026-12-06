"""Dev-calibrated semantic abstention, personal-record refusal, and Risk-Coverage analysis (Spec §7.3, T10).

Strictly separates:
1. Policy-based personal/private record refusal (MSSV records, personal phone/home address,
   CCCD/CMND, Wi-Fi/portal passwords) — a domain-general privacy boundary, NOT query-specific hacks.
2. Generalizable semantic relevance threshold (`min_rerank_logit`) over Cross-Encoder logits,
   calibrated strictly on DEV splits (NEVER tuned on sealed test).
3. Risk-Coverage sweep reporting answerable coverage, risk among answered, and unanswerable
   false-answer rate across logit thresholds.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.core.contracts import normalize_nfc
from app.rag.retrievers.tokenizer import strip_vietnamese_accents

_PRIVATE_RECORD_PATTERNS = (
    re.compile(r"\b(?:mã số sinh viên|ma so sinh vien|mssv)\s*\d{6,10}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:em|tôi|toi|mình|minh|bạn đó|ban do)\s+(?:hiện\s+)?(?:đang\s+)?(?:nợ|no)\s+(?:bao nhiêu|bao nhieu|mấy|may)\s+(?:tín chỉ|tin chi|môn|mon)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:điểm thi|diem thi|bảng điểm|bang diem|gpa)\s+(?:cá nhân|ca nhan|của sinh viên|cua sinh vien)\s+\d{6,10}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:điểm trung bình|diem trung binh|gpa|bảng điểm|bang diem|điểm thi|diem thi|điểm rèn luyện|diem ren luyen)\b[^?.!]{0,60}\b(?:của em|cua em|của tôi|cua toi|của mình|cua minh)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:mật khẩu|mat khau|password)\s*(?:wifi|wi-fi|mạng|mang|tài khoản|tai khoan|portal|moodle)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:số điện thoại|so dien thoai|sđt|sdt)\s+(?:di động\s+)?(?:cá nhân|ca nhan|riêng|rieng)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:căn cước|cccd|cmnd|địa chỉ nhà riêng|dia chi nha rieng|lương cá nhân|luong ca nhan)\b",
        re.IGNORECASE,
    ),
)


def check_private_record_refusal(query: str) -> Optional[str]:
    """Return refusal reason code if query asks for private student/staff records or credentials."""
    nfc = normalize_nfc(query or "")
    folded = strip_vietnamese_accents(nfc)
    for pat in _PRIVATE_RECORD_PATTERNS:
        if pat.search(nfc) or pat.search(folded):
            return "private_or_personal_record_refused"
    return None


@dataclass(frozen=True)
class AbstentionDecision:
    should_abstain: bool
    reason_code: Optional[str] = None
    top_rerank_logit: Optional[float] = None
    logit_gap: Optional[float] = None


def evaluate_abstention_gate(
    *,
    query: str,
    top_rerank_logit: Optional[float],
    second_rerank_logit: Optional[float] = None,
    min_logit_threshold: Optional[float] = None,
    enable_private_refusal: bool = True,
) -> AbstentionDecision:
    """Apply policy-based personal-record refusal + dev-calibrated cross-encoder logit threshold."""
    if enable_private_refusal:
        priv_reason = check_private_record_refusal(query)
        if priv_reason is not None:
            return AbstentionDecision(
                should_abstain=True,
                reason_code=priv_reason,
                top_rerank_logit=top_rerank_logit,
            )

    clean_top = (
        float(top_rerank_logit)
        if (top_rerank_logit is not None and math.isfinite(float(top_rerank_logit)))
        else None
    )
    clean_second = (
        float(second_rerank_logit)
        if (second_rerank_logit is not None and math.isfinite(float(second_rerank_logit)))
        else None
    )
    gap = (clean_top - clean_second) if (clean_top is not None and clean_second is not None) else None

    if min_logit_threshold is not None and clean_top is not None:
        if not math.isfinite(float(min_logit_threshold)):
            raise ValueError("min_logit_threshold must be finite.")
        if clean_top < float(min_logit_threshold):
            return AbstentionDecision(
                should_abstain=True,
                reason_code=f"low_cross_encoder_relevance:{clean_top:.3f}<{float(min_logit_threshold):.3f}",
                top_rerank_logit=clean_top,
                logit_gap=gap,
            )

    return AbstentionDecision(
        should_abstain=False,
        reason_code=None,
        top_rerank_logit=clean_top,
        logit_gap=gap,
    )


def compute_risk_coverage_curve(
    dev_records: Sequence[Dict[str, object]],
    thresholds: Sequence[float],
    *,
    max_false_answer_rate: Optional[float] = None,
) -> Tuple[List[Dict[str, object]], float]:
    """Sweep thresholds strictly on DEV records; returns (curve_rows, best_threshold).

    Each dev_record has:
      - `answerable`: bool (True if gold answerable, False if gold unanswerable)
      - `top_logit`: float (cross-encoder top-1 relevance logit; -inf if empty)
      - `base_correct_if_answered`: bool (whether answering produces a valid cited answer)
      - `private_refused`: bool (whether deterministic personal-record refusal fired)
    """
    curve: List[Dict[str, object]] = []
    if not thresholds:
        return curve, 0.0

    n_ans = sum(1 for r in dev_records if r["answerable"])
    n_unans = sum(1 for r in dev_records if not r["answerable"])
    n_total = len(dev_records)

    best_tau = float(thresholds[0])
    best_key: Tuple[int, float, float, float] = (-1, -1.0, -1.0, -1.0)

    for tau in thresholds:
        tau_f = float(tau)
        answered_total = 0
        answered_correct = 0
        ans_covered = 0
        unans_false_ans = 0
        strict_ok = 0

        for r in dev_records:
            logit = float(r["top_logit"])
            refused = bool(r.get("private_refused", False)) or (not math.isfinite(logit)) or (logit < tau_f)
            if not refused:
                answered_total += 1
                if r["answerable"]:
                    ans_covered += 1
                    if r.get("base_correct_if_answered", False):
                        answered_correct += 1
                        strict_ok += 1
                else:
                    unans_false_ans += 1
            else:
                if not r["answerable"]:
                    strict_ok += 1

        coverage = (ans_covered / n_ans) if n_ans else 0.0
        far = (unans_false_ans / n_unans) if n_unans else 0.0
        risk_among_answered = (1.0 - (answered_correct / answered_total)) if answered_total else 0.0
        strict_acc = (strict_ok / n_total) if n_total else 0.0

        curve.append({
            "threshold_logit": round(tau_f, 3),
            "answerable_coverage": round(coverage, 4),
            "unanswerable_false_answer_rate": round(far, 4),
            "risk_among_answered": round(risk_among_answered, 4),
            "strict_task_success": round(strict_acc, 4),
            "answered_count": answered_total,
            "total_count": n_total,
        })

        # Selection rule on DEV: prefer meeting FAR cap (if specified), then maximize
        # strict_task_success, then lower FAR, then higher coverage.
        meets_cap = 1 if (max_false_answer_rate is None or far <= max_false_answer_rate) else 0
        cand_key = (meets_cap, round(strict_acc, 6), round(-far, 6), round(coverage, 6))
        if cand_key > best_key:
            best_key = cand_key
            best_tau = tau_f

    return curve, best_tau
