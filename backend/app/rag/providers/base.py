"""Typed generator provider contracts for UIT-ChatBot V2."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, List, Literal, Mapping, Optional, Protocol, Sequence

from app.core.budgets import RequestBudget
from app.core.contracts import AnswerStatus, EvidenceRef, ProviderInfo, QueryPlan


@dataclass(frozen=True)
class DraftUnit:
    unit_id: str
    kind: Literal["fact", "clarification", "limitation", "intro"]
    text: str
    evidence_ids: List[str] = field(default_factory=list)
    quote_spans: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerDraft:
    status: AnswerStatus
    units: List[DraftUnit]
    suggestions: List[str] = field(default_factory=list)
    provider_info: Optional[ProviderInfo] = None
    parse_error: Optional[str] = None
    ttft_ms: Optional[float] = None


@dataclass(frozen=True)
class ProviderEvent:
    kind: Literal["unit", "done", "error"]
    unit: Optional[DraftUnit] = None
    draft: Optional[AnswerDraft] = None
    error_code: Optional[str] = None
    message: Optional[str] = None


class GeneratorProvider(Protocol):
    def describe(self) -> ProviderInfo: ...

    async def generate(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AnswerDraft: ...

    async def stream_units(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AsyncIterator[ProviderEvent]: ...
