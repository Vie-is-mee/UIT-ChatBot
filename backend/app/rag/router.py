"""Latency-Quality Pareto Confidence & Complexity Router for multi-tier LLM serving (P3).

Routes straightforward, high-confidence, single-focus factoid queries to the Fast Secondary Core
(e.g., `nvidia/nemotron-3.5-lightning:free`, ~1.7-2.0x lower median latency) while routing complex,
multi-turn, temporal/cohort-sensitive, multi-document, or uncertain-retrieval queries to the
Primary Core (`nvidia/nemotron-3-ultra-550b-a55b:free`).

All thresholds are DEV-calibratable and strictly observable at runtime prior to generation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from app.core.contracts import (
    EvidenceRef,
    FreshnessState,
    QueryIntent,
    QueryPlan,
    TemporalMode,
)
from app.rag.retrievers.tokenizer import strip_vietnamese_accents

_CLARIFICATION_RISK_PHRASES = (
    "cua em",
    "cua minh",
    "cua toi",
    "hoc ky nay",
    "ky nay",
    "khoa em",
    "khoa minh",
    "nam nay",
    "hien tai cua",
)


@dataclass(frozen=True)
class RouterConfig:
    """DEV-calibrated routing thresholds for Fast vs Primary model dispatch.

    Default thresholds calibrated strictly on `uit_rag_bench_p1/dev_p1` R3 cross-encoder logits
    (8/9 dev unanswerables <= 3.02; crisp single-hit answerables cluster at >= 5.5 with margin >= 1.0).
    """

    high_conf_logit: float = 5.5
    min_logit_margin: float = 1.0
    max_fast_evidence_chars: int = 6500
    allow_fast_without_ce_logit: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.high_conf_logit) or not math.isfinite(self.min_logit_margin):
            raise ValueError("RouterConfig logit thresholds must be finite.")


@dataclass(frozen=True)
class RouteDecision:
    tier: Literal["primary", "fast"]
    reason: str
    top_rerank_logit: Optional[float] = None
    logit_margin: Optional[float] = None
    distinct_docs: int = 0


def select_generation_tier(
    *,
    plan: QueryPlan,
    evidence: Sequence[EvidenceRef],
    freshness_state: FreshnessState,
    has_history: bool,
    top_rerank_logit: Optional[float] = None,
    second_rerank_logit: Optional[float] = None,
    still_unaccented: bool = False,
    live_web_grounded: bool = False,
    config: Optional[RouterConfig] = None,
) -> RouteDecision:
    """Decide deterministically whether a request can use Fast Core or requires Primary Core.

    Note: Multi-document synthesis is detected from ACTUAL competing cross-encoder scores
    (top-2 chunks from different docs within `min_logit_margin`), NOT from total packed buffer
    size (since `pack_evidence` always packs up to `TOP_K_RETRIEVAL` chunks including low-logit tail chunks).
    """
    cfg = config or RouterConfig()
    distinct_docs = len({ev.doc_id for ev in evidence})
    top2_distinct_docs = len({ev.doc_id for ev in evidence[:2]})
    margin = (
        round(top_rerank_logit - second_rerank_logit, 4)
        if (top_rerank_logit is not None and second_rerank_logit is not None)
        else None
    )

    if has_history or plan.rewrite_used:
        return RouteDecision("primary", "primary_multi_turn_history", top_rerank_logit, margin, distinct_docs)

    if still_unaccented:
        return RouteDecision("primary", "primary_unrestored_unaccented", top_rerank_logit, margin, distinct_docs)

    if (
        live_web_grounded
        and freshness_state not in {FreshnessState.CONFLICT, FreshnessState.STALE}
        and plan.requested_cohort is None
        and plan.intent not in {QueryIntent.COMPARISON, QueryIntent.PROCEDURAL, QueryIntent.STORY}
    ):
        ev_chars = sum(len(ev.quote) for ev in evidence)
        if ev_chars <= cfg.max_fast_evidence_chars:
            return RouteDecision("fast", "fast_live_web_fresh", top_rerank_logit, margin, distinct_docs)

    if plan.intent in {QueryIntent.COMPARISON, QueryIntent.LIST, QueryIntent.PROCEDURAL, QueryIntent.STORY}:
        return RouteDecision(
            "primary",
            f"primary_complex_intent:{plan.intent.value}",
            top_rerank_logit,
            margin,
            distinct_docs,
        )

    if (
        plan.temporal_mode != TemporalMode.UNSPECIFIED
        or plan.requested_cohort is not None
        or freshness_state in {FreshnessState.CONFLICT, FreshnessState.STALE}
    ):
        return RouteDecision("primary", "primary_temporal_or_cohort", top_rerank_logit, margin, distinct_docs)

    folded_q = strip_vietnamese_accents((plan.standalone_query or plan.normalized_text).lower())
    if any(p in folded_q for p in _CLARIFICATION_RISK_PHRASES):
        return RouteDecision("primary", "primary_clarification_risk", top_rerank_logit, margin, distinct_docs)

    ev_chars = sum(len(ev.quote) for ev in evidence)
    if ev_chars > cfg.max_fast_evidence_chars:
        return RouteDecision("primary", "primary_long_evidence_context", top_rerank_logit, margin, distinct_docs)

    if top_rerank_logit is None:
        if cfg.allow_fast_without_ce_logit and top2_distinct_docs <= 1:
            return RouteDecision("fast", "fast_single_doc_no_ce", None, None, distinct_docs)
        return RouteDecision("primary", "primary_no_ce_confidence", None, None, distinct_docs)

    if top_rerank_logit < cfg.high_conf_logit:
        return RouteDecision("primary", "primary_uncertain_ce_logit", top_rerank_logit, margin, distinct_docs)

    # If top-2 chunks come from DIFFERENT documents AND compete closely in cross-encoder score,
    # escalate to Primary Core for multi-document synthesis/disambiguation.
    if top2_distinct_docs >= 2 and margin is not None and margin < cfg.min_logit_margin:
        return RouteDecision("primary", "primary_close_multi_doc_margin", top_rerank_logit, margin, distinct_docs)

    return RouteDecision("fast", "fast_high_conf_factoid", top_rerank_logit, margin, distinct_docs)
