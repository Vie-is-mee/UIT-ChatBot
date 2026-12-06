"""Deterministic test-only fixture provider (strictly tagged `fixture_only=True`).

Supports simulated incremental NDJSON unit deltas, slow/cancellable streaming, and failure injection
exclusively for protocol/SSE/verifier tests — NEVER used for model quality claims.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, List, Mapping, Optional, Sequence

from app.core.budgets import RequestBudget
from app.core.contracts import AnswerStatus, EvidenceRef, ProviderInfo, QueryPlan
from app.rag.providers.base import AnswerDraft, DraftUnit, ProviderEvent


class FixtureProvider:
    def __init__(
        self,
        *,
        units: Optional[List[DraftUnit]] = None,
        status: AnswerStatus = AnswerStatus.ANSWERED,
        per_unit_delay: float = 0.0,
        fail_after_units: Optional[int] = None,
        stream_mode: str = "native_verified_units",
    ) -> None:
        self._units = units
        self._status = status
        self._delay = float(per_unit_delay)
        self._fail_after = fail_after_units
        self._stream_mode = stream_mode

    def describe(self) -> ProviderInfo:
        return ProviderInfo(
            mode="fixture_only",
            provider_id="fixture_test_adapter",
            model="fixture-deterministic-v1",
            stream_mode=self._stream_mode,  # type: ignore[arg-type]
            fixture_only=True,
            degraded=False,
        )

    def _build_units(self, evidence: Sequence[EvidenceRef]) -> List[DraftUnit]:
        if self._units is not None:
            return list(self._units)
        if not evidence:
            return [
                DraftUnit(
                    unit_id="C01",
                    kind="limitation",
                    text="Không có bằng chứng đủ điều kiện.",
                    evidence_ids=[],
                )
            ]
        ev = evidence[0]
        return [
            DraftUnit(
                unit_id="C01",
                kind="fact",
                text=ev.quote,
                evidence_ids=[ev.evidence_id],
                quote_spans=[ev.quote],
            )
        ]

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
        units = self._build_units(evidence)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
            if budget is not None:
                budget.check_active()
        if self._fail_after == 0:
            raise RuntimeError("Injected fixture provider failure before content.")
        return AnswerDraft(
            status=self._status,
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
        if budget is not None:
            budget.check_active()
            budget.consume_generator_call()
        units = self._build_units(evidence)
        emitted: List[DraftUnit] = []
        for idx, u in enumerate(units):
            if self._fail_after is not None and idx >= self._fail_after:
                yield ProviderEvent(
                    kind="error",
                    error_code="provider_stream_error",
                    message="Injected stream failure.",
                )
                return
            if self._delay > 0:
                await asyncio.sleep(self._delay)
            if budget is not None:
                budget.check_active()
            emitted.append(u)
            yield ProviderEvent(kind="unit", unit=u)
        yield ProviderEvent(
            kind="done",
            draft=AnswerDraft(
                status=self._status,
                units=emitted,
                suggestions=[],
                provider_info=self.describe(),
            ),
        )
