"""P5: LLM failover chain, circuit breakers and first-token watchdog.

Regression for the Dec 2026 production incident: the Primary free model stalled (no token for
60 s+) and, with no per-model timeout or failover, every question ended in `deadline_exceeded`.
"""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from app.core.budgets import RequestBudget
from app.core.contracts import (
    AnswerStatus,
    Chunk,
    DocStatus,
    ProviderInfo,
    RightsStatus,
    ScopeValue,
    SourceKind,
)
from app.core.errors import ProviderUnavailableError
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.base import AnswerDraft, DraftUnit, ProviderEvent
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.rag.providers.openrouter import OpenRouterProvider
from app.rag.providers.resilient import (
    DEGRADED_FALLBACK_WARNING,
    CircuitBreaker,
    ResilientProviderChain,
)

_TEXT = (
    "Sinh viên được xét tốt nghiệp khi tích lũy đủ số tín chỉ của chương trình đào tạo "
    "và điểm trung bình tích lũy đạt từ 2,00 trở lên."
)


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="c-tn",
        doc_id="doc-tn",
        version_id="v1",
        start_char=0,
        end_char=len(_TEXT),
        text=_TEXT,
        token_count=len(_TEXT.split()),
        content_hash="sha256:c-tn",
        scope=["uit"],
        rights_status=RightsStatus.ALLOWED,
        source_id="src-daa",
        source_url="https://daa.uit.edu.vn/quy-che-dao-tao",
        source_kind=SourceKind.OFFICIAL_PUBLIC,
        title="Quy chế đào tạo - Xét tốt nghiệp",
        authority_tier=1,
        doc_status=DocStatus.ACTIVE,
    )


def _good_draft(model: str) -> AnswerDraft:
    return AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(
                unit_id="U01",
                kind="fact",
                text="Sinh viên được xét tốt nghiệp khi tích lũy đủ số tín chỉ của chương trình đào tạo.",
                evidence_ids=["E01"],
                quote_spans=["tích lũy đủ số tín chỉ của chương trình đào tạo"],
            )
        ],
        provider_info=ProviderInfo(mode="cloud_llm", provider_id="stub", model=model, stream_mode="buffered_verified"),
    )


class _Stub:
    def __init__(self, model: str, *, fail: bool = False) -> None:
        self.model = model
        self.fail = fail
        self.calls = 0

    def describe(self) -> ProviderInfo:
        return ProviderInfo(mode="cloud_llm", provider_id="stub", model=self.model, stream_mode="buffered_verified")

    async def generate(self, plan, evidence, *, history_turns=None, budget=None) -> AnswerDraft:
        self.calls += 1
        if self.fail:
            raise ProviderUnavailableError("timeout:ReadTimeout:first_token_timeout")
        return _good_draft(self.model)

    async def stream_units(self, plan, evidence, *, history_turns=None, budget=None):
        draft = await self.generate(plan, evidence, history_turns=history_turns, budget=budget)
        for u in draft.units:
            yield ProviderEvent(kind="unit", unit=u)
        yield ProviderEvent(kind="done", draft=draft)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_p5_breaker_opens_on_failure_half_opens_after_cooldown_and_recloses_on_success():
    clock = _Clock()
    br = CircuitBreaker(failure_threshold=1, cooldown_seconds=60, clock=clock)
    assert br.state == "closed" and br.allow()
    br.record_failure()
    assert br.state == "open" and not br.allow()
    clock.t += 59
    assert not br.allow()
    clock.t += 1
    assert br.state == "half_open" and br.allow()
    br.record_failure()  # failed probe restarts the cooldown
    assert br.state == "open"
    clock.t += 60
    br.record_success()
    assert br.state == "closed"


async def test_p5_chain_fails_over_and_skips_stalled_primary_while_breaker_is_open():
    snap = build_snapshot_from_chunks([_chunk()], corpus_version="sha256:p5", bundle_id="p5")
    primary = _Stub("stub/ultra:free", fail=True)
    fast = _Stub("stub/fast:free")
    chain = ResilientProviderChain([primary, fast], fallback=ExtractiveDemoProvider(), cooldown_seconds=120)
    orch = RagOrchestrator(snapshot=snap, provider=chain)

    env1 = await orch.handle_chat(message="Điều kiện xét tốt nghiệp là gì?", scope=ScopeValue.UIT)
    assert env1.status == AnswerStatus.ANSWERED
    assert env1.provider.model == "stub/fast:free"
    assert DEGRADED_FALLBACK_WARNING not in env1.warnings
    assert chain.health()["stub/ultra:free"] == "open"

    env2 = await orch.handle_chat(message="Điều kiện tốt nghiệp gồm những gì?", scope=ScopeValue.UIT)
    assert env2.status == AnswerStatus.ANSWERED
    assert primary.calls == 1, "open breaker must skip the stalled model instead of waiting on it again"
    assert [a.outcome for a in chain.last_telemetry.attempts] == ["skipped_open", "ok"]


async def test_p5_all_llms_down_serves_verified_extractive_answer_marked_degraded_and_never_cached():
    snap = build_snapshot_from_chunks([_chunk()], corpus_version="sha256:p5b", bundle_id="p5b")
    chain = ResilientProviderChain(
        [_Stub("stub/ultra:free", fail=True), _Stub("stub/fast:free", fail=True)],
        fallback=ExtractiveDemoProvider(),
    )
    orch = RagOrchestrator(snapshot=snap, provider=chain)
    q = "Điều kiện xét tốt nghiệp về tín chỉ là gì?"
    env = await orch.handle_chat(message=q, scope=ScopeValue.UIT)
    assert env.status == AnswerStatus.ANSWERED
    assert env.citations, "fallback answer must still cite verbatim evidence"
    assert env.provider.degraded is True
    assert env.provider.mode == "extractive_demo"
    assert DEGRADED_FALLBACK_WARNING in env.warnings

    env_again = await orch.handle_chat(message=q, scope=ScopeValue.UIT)
    assert env_again.cache_status != "hit", "a degraded answer must not be served from cache later"


async def test_p5_chain_without_fallback_reports_provider_unavailable_not_a_hang():
    chain = ResilientProviderChain([_Stub("a:free", fail=True), _Stub("b:free", fail=True)])
    with pytest.raises(ProviderUnavailableError) as ei:
        await chain.generate(None, [], budget=RequestBudget(total_seconds=30))
    assert "a:free=failed" in str(ei.value) and "b:free=failed" in str(ei.value)


def _sse_client(*, send_token_after: float | None, keepalive_every: float = 0.1) -> httpx.AsyncClient:
    """Fake OpenRouter: streams SSE keep-alive comments, optionally a token after a delay."""

    async def body():
        t0 = time.perf_counter()
        sent = False
        while True:
            await asyncio.sleep(keepalive_every)
            yield b": OPENROUTER PROCESSING\n\n"
            if send_token_after is not None and not sent and time.perf_counter() - t0 >= send_token_after:
                payload = {"choices": [{"delta": {"content": '{"status":"insufficient_evidence","units":[]}'}}]}
                yield f"data: {json.dumps(payload)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                sent = True
                return

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_p5_first_token_watchdog_abandons_upstream_that_only_sends_keepalives():
    client = _sse_client(send_token_after=None)
    prov = OpenRouterProvider(
        api_key="test-key", model_id="stub/stalled:free", max_retries=0,
        timeout_seconds=30.0, first_token_timeout_seconds=0.6, http_client=client,
    )
    t0 = time.perf_counter()
    with pytest.raises(ProviderUnavailableError) as ei:
        await prov._stream_completion([{"role": "user", "content": "x"}])
    elapsed = time.perf_counter() - t0
    assert "first_token_timeout" in str(ei.value)
    assert elapsed < 2.0, f"watchdog must fire near 0.6 s, took {elapsed:.2f} s"
    await client.aclose()


async def test_p5_watchdog_does_not_cut_a_healthy_stream():
    client = _sse_client(send_token_after=0.3)
    prov = OpenRouterProvider(
        api_key="test-key", model_id="stub/ok:free", max_retries=0,
        timeout_seconds=30.0, first_token_timeout_seconds=2.0, http_client=client,
    )
    text, tel = await prov._stream_completion([{"role": "user", "content": "x"}])
    assert "insufficient_evidence" in text
    assert tel.ttft_ms is not None
    await client.aclose()


async def test_p5_degraded_relevance_gate_abstains_when_rerank_confidence_is_missing_or_low():
    # No cross-encoder in this orchestrator, so top_rerank_logit is None: a gated degraded
    # answer must abstain rather than quote a passage nobody scored as relevant.
    snap = build_snapshot_from_chunks([_chunk()], corpus_version="sha256:p5c", bundle_id="p5c")
    chain = ResilientProviderChain([_Stub("stub/ultra:free", fail=True)], fallback=ExtractiveDemoProvider())
    orch = RagOrchestrator(snapshot=snap, provider=chain, degraded_min_rerank_logit=1.2)
    env = await orch.handle_chat(message="Điều kiện xét tốt nghiệp về tín chỉ là gì?", scope=ScopeValue.UIT)
    assert env.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert env.citations == []
    assert "degraded_relevance_gate_abstained" in env.warnings
    assert DEGRADED_FALLBACK_WARNING in env.warnings

    # A healthy LLM answer is never subject to the degraded gate.
    healthy = ResilientProviderChain([_Stub("stub/fast:free")], fallback=ExtractiveDemoProvider())
    orch_ok = RagOrchestrator(snapshot=snap, provider=healthy, degraded_min_rerank_logit=1.2)
    env_ok = await orch_ok.handle_chat(message="Điều kiện xét tốt nghiệp về tín chỉ là gì?", scope=ScopeValue.UIT)
    assert env_ok.status == AnswerStatus.ANSWERED


def test_p5_breaker_needs_repeated_fast_errors_but_opens_at_once_on_a_stall():
    clock = _Clock()
    br = CircuitBreaker(failure_threshold=3, cooldown_seconds=60, clock=clock)
    br.record_failure()  # e.g. one 429
    br.record_failure()
    assert br.state == "closed", "two transient fast errors must not take a model out of rotation"
    br.record_failure()
    assert br.state == "open"
    br2 = CircuitBreaker(failure_threshold=3, cooldown_seconds=60, clock=clock)
    br2.record_failure(stalled=True)
    assert br2.state == "open"


class _Flaky(_Stub):
    """Fails while `down` is True, then recovers."""

    def __init__(self, model: str) -> None:
        super().__init__(model, fail=True)


async def test_p5_all_breakers_open_still_probes_one_member_before_degrading():
    snap = build_snapshot_from_chunks([_chunk()], corpus_version="sha256:p5d", bundle_id="p5d")
    a, b = _Flaky("stub/a:free"), _Flaky("stub/b:free")
    chain = ResilientProviderChain([a, b], fallback=ExtractiveDemoProvider(), cooldown_seconds=600)
    orch = RagOrchestrator(snapshot=snap, provider=chain)
    env1 = await orch.handle_chat(message="Điều kiện xét tốt nghiệp là gì?", scope=ScopeValue.UIT)
    assert env1.provider.degraded is True
    assert set(chain.health().values()) == {"open"}

    a.fail = False  # upstream recovered, cooldown not yet over
    env2 = await orch.handle_chat(message="Điều kiện tốt nghiệp gồm những gì?", scope=ScopeValue.UIT)
    assert env2.provider.degraded is not True and env2.provider.model == "stub/a:free"
    assert [x.outcome for x in chain.last_telemetry.attempts][-1] == "ok"
    assert chain.health()["stub/a:free"] == "closed"
