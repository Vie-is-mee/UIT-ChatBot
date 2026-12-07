"""Failover chain over generator providers, with per-model circuit breakers.

Why: free-tier upstream models stall for minutes at a time. Without failover, a stalled model
held the whole request budget and every question ended in `deadline_exceeded`. The chain tries
members in order, skips members whose breaker is open, and finally falls back to the local
deterministic extractive provider, so a question with evidence always gets a verified,
quote-backed answer (marked `degraded=True` so it is never cached and the UI can say so).
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Dict, List, Mapping, Optional, Sequence

from app.core.budgets import RequestBudget
from app.core.contracts import EvidenceRef, ProviderInfo, QueryPlan
from app.core.errors import BudgetExceededError, ProviderUnavailableError
from app.core.redaction import redact_text
from app.rag.providers.base import AnswerDraft, GeneratorProvider, ProviderEvent

DEGRADED_FALLBACK_WARNING = "llm_unavailable_extractive_fallback"
_log = logging.getLogger("uit_chatbot.llm_chain")


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures; half-opens after `cooldown_seconds`.

    A stall (timeout) opens the breaker at once because each one costs the caller seconds; fast
    errors (429, 5xx, malformed stream) need `failure_threshold` in a row, so one transient blip
    does not take a healthy model out of rotation."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self._clock() - self._opened_at >= self.cooldown_seconds:
                return "half_open"
            return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    @property
    def opened_at(self) -> Optional[float]:
        with self._lock:
            return self._opened_at

    def record_failure(self, *, stalled: bool = False) -> None:
        with self._lock:
            self._failures += 1
            if stalled or self._failures >= self.failure_threshold or self._opened_at is not None:
                # Re-opening from half-open restarts the cooldown.
                self._opened_at = self._clock()


@dataclass
class ChainAttempt:
    model: Optional[str]
    outcome: str  # "ok" | "skipped_open" | "skipped_budget" | "forced_probe" | "failed"
    detail: str = ""
    elapsed_ms: float = 0.0


@dataclass
class ChainTelemetry:
    attempts: List[ChainAttempt] = field(default_factory=list)
    served_by: Optional[str] = None
    degraded: bool = False


def _model_of(provider: GeneratorProvider) -> str:
    info = provider.describe()
    return info.model or info.provider_id


class ResilientProviderChain:
    """Ordered failover over `GeneratorProvider`s. `describe()` is stable (first member) so cache
    keys and policy tags do not change with upstream health; the model that actually answered is
    reported through each draft's `provider_info`."""

    def __init__(
        self,
        members: Sequence[GeneratorProvider],
        *,
        fallback: Optional[GeneratorProvider] = None,
        breakers: Optional[Mapping[str, CircuitBreaker]] = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 120.0,
        min_member_budget_seconds: float = 4.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not members:
            raise ValueError("ResilientProviderChain requires at least one member.")
        self._members: List[GeneratorProvider] = list(members)
        self._fallback = fallback
        self._min_member_budget = max(0.0, float(min_member_budget_seconds))
        shared = dict(breakers or {})
        self._breakers: Dict[str, CircuitBreaker] = {}
        for m in self._members:
            key = _model_of(m)
            if key not in self._breakers:
                self._breakers[key] = shared.get(key) or CircuitBreaker(
                    failure_threshold=failure_threshold, cooldown_seconds=cooldown_seconds, clock=clock
                )
        self.last_telemetry: Optional[ChainTelemetry] = None

    # -- introspection -------------------------------------------------------------------
    @property
    def members(self) -> List[GeneratorProvider]:
        return list(self._members)

    @property
    def breakers(self) -> Dict[str, CircuitBreaker]:
        return dict(self._breakers)

    @property
    def model_id(self) -> str:
        return _model_of(self._members[0])

    def health(self) -> Dict[str, str]:
        return {k: b.state for k, b in self._breakers.items()}

    def describe(self) -> ProviderInfo:
        return self._members[0].describe()

    # -- core failover loop --------------------------------------------------------------
    async def _run(self, method: str, plan: QueryPlan, evidence: Sequence[EvidenceRef], *,
                   budget: Optional[RequestBudget], allow_fallback: bool, **kwargs) -> AnswerDraft:
        tel = ChainTelemetry()
        self.last_telemetry = tel

        async def attempt(member: GeneratorProvider, fn: Callable, model: str) -> Optional[AnswerDraft]:
            breaker = self._breakers[model]
            t0 = time.perf_counter()
            try:
                draft: AnswerDraft = await fn(plan, evidence, budget=budget, **kwargs)
            except (BudgetExceededError, asyncio.CancelledError):
                raise
            except Exception as exc:  # ProviderUnavailableError, transport errors, bugs
                detail = redact_text(f"{type(exc).__name__}:{exc}")[:160]
                stalled = "timeout" in detail.lower()
                breaker.record_failure(stalled=stalled)
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                tel.attempts.append(ChainAttempt(model, "failed", detail, elapsed))
                _log.warning("llm_member_failed model=%s stalled=%s elapsed_ms=%s breaker=%s detail=%s",
                             model, stalled, elapsed, breaker.state, detail)
                return None
            breaker.record_success()
            tel.attempts.append(ChainAttempt(model, "ok", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2)))
            tel.served_by = model
            return draft

        callable_members = [
            (m, getattr(m, method), _model_of(m)) for m in self._members if callable(getattr(m, method, None))
        ]
        attempted = False
        for member, fn, model in callable_members:
            if not self._breakers[model].allow():
                tel.attempts.append(ChainAttempt(model, "skipped_open"))
                continue
            if budget is not None and budget.remaining_seconds() < self._min_member_budget:
                tel.attempts.append(ChainAttempt(model, "skipped_budget"))
                break
            attempted = True
            draft = await attempt(member, fn, model)
            if draft is not None:
                return draft

        if not attempted and callable_members and (
            budget is None or budget.remaining_seconds() >= self._min_member_budget
        ):
            # Every breaker is open: probe the one that opened first instead of going straight to
            # the degraded path, so a burst of transient errors cannot pin the service in fallback.
            member, fn, model = min(
                callable_members, key=lambda t: self._breakers[t[2]].opened_at or float("inf")
            )
            tel.attempts.append(ChainAttempt(model, "forced_probe"))
            draft = await attempt(member, fn, model)
            if draft is not None:
                return draft

        if allow_fallback and self._fallback is not None:
            # The extractive fallback is local, deterministic and sub-millisecond; it must not spend
            # the generator-call budget that already went to failed upstream attempts.
            draft = await self._fallback.generate(plan, evidence, history_turns=kwargs.get("history_turns"), budget=None)
            info = (draft.provider_info or self._fallback.describe()).model_copy(update={"degraded": True})
            tel.served_by = info.provider_id
            tel.degraded = True
            return _with_provider_info(draft, info)

        summary = "; ".join(f"{a.model}={a.outcome}" for a in tel.attempts) or "no_member_available"
        raise ProviderUnavailableError(f"all_llm_members_unavailable[{summary}]")

    async def generate(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AnswerDraft:
        return await self._run("generate", plan, evidence, budget=budget, allow_fallback=True,
                               history_turns=history_turns)

    async def repair(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        failure_diagnostics: Sequence[str],
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AnswerDraft:
        # No extractive fallback for repair: the caller keeps the original draft if repair fails.
        return await self._run("repair", plan, evidence, budget=budget, allow_fallback=False,
                               failure_diagnostics=failure_diagnostics, history_turns=history_turns)

    async def stream_units(
        self,
        plan: QueryPlan,
        evidence: Sequence[EvidenceRef],
        *,
        history_turns: Optional[Sequence[Mapping[str, str]]] = None,
        budget: Optional[RequestBudget] = None,
    ) -> AsyncIterator[ProviderEvent]:
        try:
            draft = await self.generate(plan, evidence, history_turns=history_turns, budget=budget)
            for u in draft.units:
                if budget is not None:
                    budget.check_active()
                yield ProviderEvent(kind="unit", unit=u)
            yield ProviderEvent(kind="done", draft=draft)
        except (BudgetExceededError, asyncio.CancelledError):
            raise
        except ProviderUnavailableError as exc:
            yield ProviderEvent(kind="error", error_code="provider_unavailable", message=redact_text(str(exc)))
        except Exception as exc:
            yield ProviderEvent(kind="error", error_code="provider_error", message=f"Provider chain error: {type(exc).__name__}")


def _with_provider_info(draft: AnswerDraft, info: ProviderInfo) -> AnswerDraft:
    return AnswerDraft(
        status=draft.status,
        units=draft.units,
        suggestions=draft.suggestions,
        provider_info=info,
        parse_error=draft.parse_error,
        ttft_ms=draft.ttft_ms,
    )
