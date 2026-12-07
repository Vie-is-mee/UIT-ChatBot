"""Unified async RagOrchestrator for /api/v2/chat, /api/v2/chat/stream, and benchmark runners.

Fixes F01, F02, F03, F07, F08, F11, F15:
- Single shared async orchestration with bounded concurrency semaphore + bounded admission queue.
- Monotonic RequestBudget & cancellation propagation (`POST /api/v2/turns/{id}/cancel` + disconnect).
- Atomic single-flight session lease + CAS commit (zero late commits on cancel/delete).
- Versioned public stateless cache with singleflight (bypassed for history/BYOK/sensitive/live).
- Honest SSE streaming (`accepted` -> `stage` -> `evidence` -> verified `unit` -> single terminal).
- Zero artificial sleeps, zero fake character streaming, zero raw query/answer logging.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from app.config import settings
from app.core.auth import generate_opaque_id
from app.core.budgets import RequestBudget
from app.core.contracts import (
    AnswerEnvelope,
    AnswerStatus,
    Candidate,
    Chunk,
    ClaimSupportStatus,
    ClaimUnit,
    EvidenceRef,
    FreshnessState,
    PipelineTelemetry,
    PrivacyClass,
    ProviderInfo,
    QueryIntent,
    QueryPlan,
    RetrievalResult,
    RetrievalStatus,
    ScopeValue,
    SemanticStatus,
    TemporalMode,
    sha256_canonical,
)
from app.core.errors import BudgetExceededError, OverloadError, RagError
from app.core.redaction import emit_trace_event
from app.rag.abstention import check_private_record_refusal, evaluate_abstention_gate
from app.rag.diacritics import GuardedDiacriticRestorer, is_likely_unaccented_vietnamese
from app.rag.evidence import pack_evidence
from app.rag.nli_verifier import SemanticEntailmentVerifier
from app.rag.providers.base import AnswerDraft, DraftUnit, GeneratorProvider
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.base import filter_chunks_for_plan
from app.rag.retrievers.bm25 import BM25Retriever
from app.rag.retrievers.fusion import reciprocal_rank_fusion
from app.rag.retrievers.reranker import NoOpReranker
from app.rag.retrievers.tfidf import TfidfSubwordRetriever
from app.rag.retrievers.tokenizer import tokenize_vietnamese_accent_folded
from app.rag.router import RouteDecision, RouterConfig, select_generation_tier
from app.rag.temporal import evaluate_temporal_policy
from app.rag.verifier import VerificationResult, verify_draft, verify_unit
from app.rag.web_search import (
    LiveUitWebSearcher,
    LiveWebSearchResult,
    WebTriggerDecision,
    _extract_query_terms,
    evaluate_web_search_trigger,
)
from app.storage.cache import CacheKeyInputs, VersionedAnswerCache
from app.storage.session import SessionStore, TurnLease
from app.utils.logger import app_logger

POLICY_VERSION = "temporal_cite_v2.1"

_NON_REPAIRABLE_REASONS = frozenset({
    "prompt_injection_or_unsafe_scheme_detected",
    "model_invented_url_in_claim",
})


@dataclass(frozen=True)
class CorpusSnapshot:
    corpus_version: str
    bundle_id: str
    chunks: Tuple[Chunk, ...]
    chunks_by_id: Dict[str, Chunk]
    bm25: BM25Retriever
    tfidf: Optional[TfidfSubwordRetriever] = None
    dense: Any = None  # Optional DenseRetriever
    retrieval_config_hash: str = "bm25_tfidf_rrf_v2"


def build_snapshot_from_chunks(
    chunks: Sequence[Chunk],
    *,
    corpus_version: str,
    bundle_id: str,
    accent_alias_weight: float = 0.25,
    enable_tfidf: bool = True,
    dense_retriever: Any = None,
) -> CorpusSnapshot:
    ch_tuple = tuple(chunks)
    by_id = {c.chunk_id: c for c in ch_tuple}
    bm25 = BM25Retriever(
        ch_tuple,
        k1=1.5,
        b=0.75,
        tokenizer_name="canonical",
        accent_alias_weight=accent_alias_weight,
        index_fingerprint=corpus_version,
    )
    tfidf = TfidfSubwordRetriever(ch_tuple, index_fingerprint=corpus_version) if (enable_tfidf and ch_tuple) else None
    cfg_hash = sha256_canonical({
        "bm25": {"k1": 1.5, "b": 0.75, "tokenizer": "canonical", "accent_alias_weight": accent_alias_weight},
        "tfidf": bool(tfidf is not None),
        "dense": dense_retriever.retriever_id if dense_retriever is not None else None,
        "rrf_k": settings.RRF_K,
    })[:16]
    return CorpusSnapshot(
        corpus_version=corpus_version,
        bundle_id=bundle_id,
        chunks=ch_tuple,
        chunks_by_id=by_id,
        bm25=bm25,
        tfidf=tfidf,
        dense=dense_retriever,
        retrieval_config_hash=cfg_hash,
    )


def format_sse_frame(seq: int, event_type: str, payload: Dict[str, Any]) -> str:
    data = dict(payload)
    data["type"] = event_type
    data["seq"] = seq
    return f"id: {seq}\nevent: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class RagOrchestrator:
    """Bounded async orchestrator powering collect, streaming, and reproducible eval runs."""

    def __init__(
        self,
        *,
        snapshot: Optional[CorpusSnapshot] = None,
        provider: Optional[GeneratorProvider] = None,
        cache: Optional[VersionedAnswerCache] = None,
        session_store: Optional[SessionStore] = None,
        reranker: Any = None,
        min_rerank_logit: Optional[float] = None,
        degraded_min_rerank_logit: Optional[float] = None,
        enable_private_refusal: bool = True,
        diacritic_restorer: Optional[GuardedDiacriticRestorer] = None,
        skip_reranker_on_unaccented: bool = True,
        fast_provider: Optional[GeneratorProvider] = None,
        router_config: Optional[RouterConfig] = None,
        enable_self_repair: bool = False,
        repair_provider: Optional[GeneratorProvider] = None,
        nli_verifier: Optional[SemanticEntailmentVerifier] = None,
        secondary_nli_verifier: Optional[SemanticEntailmentVerifier] = None,
        nli_mode: Literal["always", "fast_and_high_risk"] = "always",
        enable_nli_escalation: bool = False,
        enable_dynamic_pruning: bool = False,
        pruning_min_logit: float = 6.5,
        pruning_min_margin: float = 3.0,
        min_repair_budget_seconds: float = 6.0,
        web_searcher: Optional[LiveUitWebSearcher] = None,
        concurrency_limit: int = 2,
        queue_limit: int = 8,
        queue_wait_seconds: float = 2.0,
        request_deadline_seconds: float = 20.0,
    ) -> None:
        self._snapshot: Optional[CorpusSnapshot] = snapshot
        self._provider: GeneratorProvider = provider or ExtractiveDemoProvider()
        self._fast_provider: Optional[GeneratorProvider] = fast_provider
        self._router_config: RouterConfig = router_config or RouterConfig()
        self._enable_self_repair: bool = bool(enable_self_repair)
        self._repair_provider: Optional[GeneratorProvider] = repair_provider
        self._nli_verifier: Optional[SemanticEntailmentVerifier] = nli_verifier
        self._secondary_nli_verifier: Optional[SemanticEntailmentVerifier] = secondary_nli_verifier
        if nli_mode not in {"always", "fast_and_high_risk"}:
            raise ValueError(f"Unsupported nli_mode={nli_mode!r}")
        if not math.isfinite(float(pruning_min_logit)) or not math.isfinite(float(pruning_min_margin)):
            raise ValueError("pruning_min_logit and pruning_min_margin must be finite.")
        self._nli_mode: Literal["always", "fast_and_high_risk"] = nli_mode
        self._enable_nli_escalation: bool = bool(enable_nli_escalation)
        self._enable_dynamic_pruning: bool = bool(enable_dynamic_pruning)
        self._pruning_min_logit: float = float(pruning_min_logit)
        self._pruning_min_margin: float = float(pruning_min_margin)
        self._min_repair_budget_seconds: float = max(1.0, float(min_repair_budget_seconds))
        self._web_searcher: Optional[LiveUitWebSearcher] = web_searcher
        self.last_turn_timings: Dict[str, float] = {}
        self.cache: VersionedAnswerCache = cache or VersionedAnswerCache(
            max_entries=settings.CACHE_MAX_ENTRIES,
            default_ttl_seconds=settings.CACHE_TTL,
        )
        self.session_store: SessionStore = session_store or SessionStore(
            ttl_seconds=settings.SESSION_TTL_SECONDS,
            max_sessions=settings.SESSION_MAX_ENTRIES,
            max_history_turns=settings.MAX_HISTORY_TURNS,
            lease_ttl_seconds=settings.SESSION_LEASE_TTL_SECONDS,
        )
        self._reranker = reranker or NoOpReranker()
        if min_rerank_logit is not None:
            tau_f = float(min_rerank_logit)
            if not math.isfinite(tau_f):
                raise ValueError("min_rerank_logit must be finite.")
            self._min_rerank_logit: Optional[float] = tau_f
        else:
            self._min_rerank_logit = None
        # Stricter gate for degraded (LLM-unavailable, extractive) answers: a verbatim quote is only
        # served when the cross-encoder is confident the passage is about the question.
        self._degraded_min_rerank_logit: Optional[float] = (
            float(degraded_min_rerank_logit) if degraded_min_rerank_logit is not None else None
        )
        self._enable_private_refusal: bool = bool(enable_private_refusal)
        self._diacritic_restorer: Optional[GuardedDiacriticRestorer] = diacritic_restorer
        self._skip_reranker_on_unaccented: bool = bool(skip_reranker_on_unaccented)
        self._concurrency_limit = max(1, int(concurrency_limit))
        self._queue_limit = max(0, int(queue_limit))
        self._queue_wait = max(0.05, float(queue_wait_seconds))
        self._request_deadline = max(0.5, float(request_deadline_seconds))
        self._semaphore = asyncio.Semaphore(self._concurrency_limit)
        self._waiting_count = 0
        self._active_budgets: Dict[str, RequestBudget] = {}
        self.metrics: Dict[str, int] = {
            "requests_total": 0,
            "requests_rejected_overload": 0,
            "requests_cancelled": 0,
            "requests_completed": 0,
            "requests_failed": 0,
            "route_primary": 0,
            "route_fast": 0,
            "self_repair_attempted": 0,
            "self_repair_succeeded": 0,
            "nli_checked": 0,
            "nli_rejected": 0,
            "nli_escalations": 0,
            "dynamic_pruned_turns": 0,
            "web_search_triggered": 0,
            "web_search_hits": 0,
            "web_search_fallbacks": 0,
        }

    @property
    def snapshot(self) -> Optional[CorpusSnapshot]:
        return self._snapshot

    def set_snapshot(self, snapshot: CorpusSnapshot) -> None:
        """Atomically swap active read-only snapshot; in-flight turns keep their admitted reference."""
        self._snapshot = snapshot

    def set_provider(self, provider: GeneratorProvider) -> None:
        self._provider = provider

    def is_ready(self) -> bool:
        return self._snapshot is not None and len(self._snapshot.chunks) > 0

    def cancel_turn(self, turn_id: str, owner_token: Optional[str]) -> str:
        """Signal in-flight RequestBudget cancellation and atomically cancel session lease."""
        status = self.session_store.cancel_turn(turn_id, owner_token)
        budget = self._active_budgets.get(turn_id)
        if budget is not None:
            budget.cancel()
        return status

    def _run_retrieval_sync(
        self,
        snap: CorpusSnapshot,
        plan: QueryPlan,
        budget: RequestBudget,
    ) -> Tuple[RetrievalResult, Dict[str, RetrievalResult], bool]:
        eligible_ids = filter_chunks_for_plan(snap.chunks, plan)
        arms: Dict[str, RetrievalResult] = {}

        # Primary query + optional skeleton-guarded Vietnamese diacritic restoration
        q_main = plan.standalone_query or plan.normalized_text
        plan_eff = plan
        still_unaccented = is_likely_unaccented_vietnamese(q_main)
        if still_unaccented and self._diacritic_restorer is not None:
            dr = self._diacritic_restorer.restore(q_main)
            if dr.restoration_applied:
                q_main = dr.restored
                plan_eff = plan.model_copy(update={"standalone_query": dr.restored})
                still_unaccented = False

        bm25_res = snap.bm25.search_text(q_main, k=plan.candidate_budget, allowed_chunk_ids=eligible_ids)
        arms["bm25"] = bm25_res

        fuse_inputs: List[RetrievalResult] = [bm25_res]
        if plan.rewrite_used and plan.standalone_query and plan.standalone_query != plan.normalized_text:
            bm25_orig = snap.bm25.search_text(
                plan.normalized_text, k=plan.candidate_budget, allowed_chunk_ids=eligible_ids
            )
            arms["bm25_original"] = bm25_orig
            fuse_inputs.append(bm25_orig)

        if snap.tfidf is not None:
            tfidf_res = snap.tfidf.search_text(q_main, k=plan.candidate_budget, allowed_chunk_ids=eligible_ids)
            arms["tfidf"] = tfidf_res
            fuse_inputs.append(tfidf_res)

        if snap.dense is not None:
            dense_res = snap.dense.search(plan_eff, k=plan.candidate_budget, budget=budget, allowed_chunk_ids=eligible_ids)
            arms["dense"] = dense_res
            fuse_inputs.append(dense_res)

        if len(fuse_inputs) == 1:
            fused = fuse_inputs[0]
        else:
            fused = reciprocal_rank_fusion(
                fuse_inputs,
                rrf_k=settings.RRF_K,
                top_k=plan.candidate_budget,
                max_chunks_per_doc=settings.MAX_CHUNKS_PER_DOC,
                retriever_id="rrf_hybrid",
                strict_all_arms=False,
            )

        # Offline diacritic-safety route: avoid diacritic-fragile cross-encoder on unrestored no-accent queries
        if still_unaccented and self._skip_reranker_on_unaccented:
            kept = [c.model_copy(update={"rank": idx}) for idx, c in enumerate(fused.candidates[: min(10, plan.candidate_budget)], start=1)]
            return RetrievalResult(
                status=fused.status,
                candidates=kept,
                retriever_id=f"{fused.retriever_id}:accent_guard",
                elapsed_ms=fused.elapsed_ms,
                warnings=["reranker_bypassed_unaccented_query"],
            ), arms, still_unaccented

        reranked = self._reranker.rerank(
            q_main,
            fused.candidates,
            snap.chunks_by_id,
            top_k=min(10, plan.candidate_budget),
            budget=budget,
            strict=False,
        )
        return reranked, arms, still_unaccented

    def _build_policy_envelope(
        self,
        *,
        request_id: str,
        turn_id: str,
        trace_id: str,
        plan: QueryPlan,
        snap: CorpusSnapshot,
        status: AnswerStatus,
        claims: List[ClaimUnit],
        citations: List[EvidenceRef],
        answer: str,
        freshness_state: FreshnessState,
        warnings: List[str],
        provider_info: ProviderInfo,
        cache_status: str = "bypass",
        session_revision: Optional[int] = None,
        telemetry: Optional[PipelineTelemetry] = None,
    ) -> AnswerEnvelope:
        return AnswerEnvelope(
            request_id=request_id,
            turn_id=turn_id,
            status=status,
            answer=answer,
            claims=claims,
            citations=citations,
            suggestions=[],
            scope=list(plan.scope_effective),
            as_of_date=plan.as_of_date,
            freshness_state=freshness_state,
            corpus_version=snap.corpus_version,
            provider=provider_info,
            warnings=warnings,
            trace_id=trace_id,
            session_revision=session_revision,
            cache_status=cache_status,  # type: ignore[arg-type]
            telemetry=telemetry,
        )

    def _make_cache_key_inputs(
        self,
        plan: QueryPlan,
        snap: CorpusSnapshot,
        provider_info: ProviderInfo,
        is_first_message: bool,
    ) -> CacheKeyInputs:
        gen_hash = sha256_canonical({
            "mode": provider_info.mode,
            "provider_id": provider_info.provider_id,
            "model": provider_info.model,
        })[:16]
        fast_tag = self._fast_provider.describe().model if self._fast_provider is not None else "none"
        repair_tag = self._repair_provider.describe().model if self._repair_provider is not None else "self"
        nli_tag = self._nli_verifier.model_id if self._nli_verifier is not None else "none"
        web_on = self._web_searcher is not None and self._web_searcher.enabled
        policy_tag = (
            f"{POLICY_VERSION}|rerank={getattr(self._reranker, 'reranker_id', 'none')}"
            f"|tau={self._min_rerank_logit}|priv={self._enable_private_refusal}"
            f"|unacc_skip={self._skip_reranker_on_unaccented}|restorer={self._diacritic_restorer is not None}"
            f"|fast={fast_tag}|repair={self._enable_self_repair}:{repair_tag}"
            f"|nli={nli_tag}:{self._nli_mode}:esc={self._enable_nli_escalation}"
            f"|prune={self._enable_dynamic_pruning}|web={web_on}"
        )
        return CacheKeyInputs(
            query=plan.normalized_text,
            scope_requested=plan.scope_requested.value,
            scope_effective=tuple(plan.scope_effective),
            as_of_date=plan.as_of_date,
            mode=plan.mode,
            corpus_version=snap.corpus_version,
            retrieval_config_hash=snap.retrieval_config_hash,
            generator_config_hash=gen_hash,
            policy_version=policy_tag,
            privacy_class=plan.privacy_class,
            is_first_message=is_first_message,
        )

    async def _acquire_slot(self) -> None:
        if self._waiting_count >= self._queue_limit and self._semaphore.locked():
            self.metrics["requests_rejected_overload"] += 1
            raise OverloadError("Server concurrency queue is full.", retry_after=2)
        self._waiting_count += 1
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._queue_wait)
        except asyncio.TimeoutError as exc:
            self.metrics["requests_rejected_overload"] += 1
            raise OverloadError("Queue wait deadline exceeded.", retry_after=2) from exc
        finally:
            self._waiting_count -= 1

    async def stream_chat(
        self,
        *,
        message: str,
        scope: ScopeValue = ScopeValue.AUTO,
        session_id: Optional[str] = None,
        owner_token: Optional[str] = None,
        client_request_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        as_of_date: Optional[str] = None,
        mode: str = "normal",
        allow_live: bool = False,
        is_byok: bool = False,
        is_disconnected: Optional[Callable[[], Any]] = None,
        provider_override: Optional[GeneratorProvider] = None,
    ) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
        """Yield `(event_type, payload)` pairs ending in EXACTLY ONE terminal event."""
        self.metrics["requests_total"] += 1
        request_id = generate_opaque_id("req")
        trace_id = generate_opaque_id("trc")
        snap = self._snapshot
        provider = provider_override or self._provider
        prov_info = provider.describe()

        if snap is None or not snap.chunks:
            self.metrics["requests_failed"] += 1
            yield (
                "error",
                {
                    "error_code": "corpus_unavailable",
                    "message": "No validated corpus bundle is active.",
                    "retryable": False,
                    "request_id": request_id,
                    "trace_id": trace_id,
                },
            )
            return

        # Acquire session lease BEFORE entering concurrency slot (so auth/409 fails fast)
        lease: Optional[TurnLease] = None
        req_hash_payload = {
            "message": message,
            "scope": scope.value,
            "as_of_date": as_of_date,
            "mode": mode,
        }
        if session_id:
            lease = self.session_store.acquire_turn_lease(
                session_id=session_id,
                owner_token=owner_token,
                client_request_id=client_request_id,
                request_body_for_hash=req_hash_payload,
                expected_revision=expected_revision,
            )
            if lease.idempotent_replay is not None:
                env = lease.idempotent_replay
                yield (
                    "accepted",
                    {
                        "turn_id": env.turn_id,
                        "trace_id": trace_id,
                        "stream_mode": "cache_hit",
                        "corpus_version": env.corpus_version,
                    },
                )
                yield ("done", {"response": env.model_dump(mode="json")})
                return

        turn_id = lease.turn_id if lease is not None else generate_opaque_id("turn")
        history_turns = lease.history_snapshot if lease is not None else []
        is_first_message = len(history_turns) == 0
        budget = RequestBudget(total_seconds=self._request_deadline)
        self._active_budgets[turn_id] = budget

        slot_acquired = False
        try:
            await self._acquire_slot()
            slot_acquired = True
            t_start = time.perf_counter()

            yield (
                "accepted",
                {
                    "turn_id": turn_id,
                    "trace_id": trace_id,
                    "stream_mode": prov_info.stream_mode,
                    "corpus_version": snap.corpus_version,
                },
            )

            if is_disconnected and await is_disconnected():
                budget.cancel()
            budget.check_active()

            # Stage 1: Planning
            timings: Dict[str, float] = {}
            t_stage = time.perf_counter()
            yield ("stage", {"stage": "planning", "status": "started"})
            plan = build_query_plan(
                message,
                scope_requested=scope,
                as_of_date=as_of_date,
                mode=mode,
                history_turns=history_turns,
                allow_live=bool(allow_live and settings.WEB_SEARCH_ENABLED),
                candidate_budget=settings.CANDIDATE_POOL_K,
            )
            timings["planning_ms"] = round((time.perf_counter() - t_stage) * 1000.0, 2)
            yield ("stage", {"stage": "planning", "status": "finished", "elapsed_ms": timings["planning_ms"]})

            # Policy-based private/personal-record refusal BEFORE cache or retrieval
            if self._enable_private_refusal:
                priv_reason = check_private_record_refusal(plan.normalized_text)
                if priv_reason is not None:
                    ref_text = (
                        "Hệ thống chỉ hỗ trợ tra cứu quy chế và thông tin công khai của nhà trường, "
                        "không truy cập hồ sơ cá nhân sinh viên (MSSV, bảng điểm, số tín chỉ nợ), "
                        "thông tin liên hệ riêng tư hoặc mật khẩu hệ thống nội bộ."
                    )
                    lim_claim = ClaimUnit(
                        claim_id="C01",
                        kind="limitation",
                        text=ref_text,
                        evidence_ids=[],
                        support_status=ClaimSupportStatus.UNVERIFIED,
                        semantic_status=SemanticStatus.NOT_CHECKED,
                    )
                    env = self._build_policy_envelope(
                        request_id=request_id,
                        turn_id=turn_id,
                        trace_id=trace_id,
                        plan=plan,
                        snap=snap,
                        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                        claims=[lim_claim],
                        citations=[],
                        answer=ref_text,
                        freshness_state=FreshnessState.UNKNOWN_DATE,
                        warnings=[priv_reason],
                        provider_info=prov_info,
                    )
                    if lease is not None:
                        committed, new_rev = self.session_store.commit_turn(
                            lease=lease,
                            question=plan.normalized_text,
                            envelope=env,
                            client_request_id=client_request_id,
                            request_body_for_hash=req_hash_payload,
                        )
                        if not committed:
                            raise asyncio.CancelledError("Turn cancelled before commit.")
                        env = env.model_copy(update={"session_revision": new_rev})
                    self.metrics["requests_completed"] += 1
                    yield ("unit", {"unit_id": "C01", "kind": "limitation", "text": ref_text, "citation_ids": []})
                    yield ("done", {"response": env.model_dump(mode="json")})
                    return

            # Evaluate pre-retrieval live web trigger (runs in parallel for freshness/announcement queries)
            pre_web_trigger = (
                evaluate_web_search_trigger(plan, phase="pre_retrieval")
                if (self._web_searcher is not None and self._web_searcher.enabled)
                else WebTriggerDecision(False, "none", "web_disabled")
            )
            bypass_static_cache_for_live = pre_web_trigger.mode == "freshness_parallel"

            # Check versioned answer cache (strictly public stateless only; bypassed on live freshness turns)
            has_history = bool(history_turns)
            cache_key_inputs = self._make_cache_key_inputs(plan, snap, prov_info, is_first_message)
            cached = self.cache.get(
                cache_key_inputs,
                has_history=has_history,
                is_byok=is_byok,
                live_used=bypass_static_cache_for_live,
            )
            if cached is not None:
                base_cached = AnswerEnvelope(**cached)
                hit_total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                hit_tel = PipelineTelemetry(
                    route_tier=(base_cached.telemetry.route_tier if base_cached.telemetry else "single"),
                    route_reason="cache_hit",
                    cache_hit=True,
                    packed_evidence_count=len(base_cached.citations),
                    stage_timings_ms={"total_ms": hit_total_ms},
                )
                cached_env = base_cached.model_copy(
                    update={
                        "request_id": request_id,
                        "turn_id": turn_id,
                        "trace_id": trace_id,
                        "cache_status": "hit",
                        "provider": base_cached.provider.model_copy(update={"stream_mode": "cache_hit"}),
                        "telemetry": hit_tel,
                    }
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=cached_env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Session state changed before commit.")
                    cached_env = cached_env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                yield ("done", {"response": cached_env.model_dump(mode="json")})
                return

            # Explicit clarification check before retrieval if query itself lacks cohort
            if plan.needs_clarification:
                clar_text = (
                    "Câu hỏi của bạn phụ thuộc vào khóa học hoặc năm học cụ thể. "
                    "Bạn vui lòng cho biết rõ khóa (ví dụ K18, K19, SIM26) hoặc năm học để mình tra cứu chính xác nhé."
                )
                clar_claim = ClaimUnit(
                    claim_id="C01",
                    kind="clarification",
                    text=clar_text,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                )
                env = self._build_policy_envelope(
                    request_id=request_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    plan=plan,
                    snap=snap,
                    status=AnswerStatus.NEEDS_CLARIFICATION,
                    claims=[clar_claim],
                    citations=[],
                    answer=clar_text,
                    freshness_state=FreshnessState.UNKNOWN_DATE,
                    warnings=[plan.clarification_reason or "needs_clarification"],
                    provider_info=prov_info,
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Turn cancelled before commit.")
                    env = env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                yield ("unit", {"unit_id": "C01", "kind": "clarification", "text": clar_text, "citation_ids": []})
                yield ("done", {"response": env.model_dump(mode="json")})
                return

            # Stage 2: Retrieval (run CPU-bound local retrieval off event loop;
            # execute Live UIT Web Search CONCURRENTLY on freshness/announcement queries)
            t_ret = time.perf_counter()
            yield ("stage", {"stage": "retrieving", "status": "started"})
            loop = asyncio.get_running_loop()
            web_res: Optional[LiveWebSearchResult] = None
            active_web_reason = ""
            if pre_web_trigger.mode == "freshness_parallel" and self._web_searcher is not None:
                self.metrics["web_search_triggered"] += 1
                active_web_reason = pre_web_trigger.reason
                yield (
                    "stage",
                    {"stage": "web_searching", "status": "started", "reason": pre_web_trigger.reason},
                )
                async def _safe_web_call() -> LiveWebSearchResult:
                    try:
                        return await self._web_searcher.search(plan, trigger=pre_web_trigger, parent_budget=budget)
                    except (BudgetExceededError, asyncio.CancelledError):
                        raise
                    except Exception:
                        return LiveWebSearchResult(warnings=["web_search_degraded"], trigger_reason=pre_web_trigger.reason)

                local_task = loop.run_in_executor(None, lambda: self._run_retrieval_sync(snap, plan, budget))
                web_task = _safe_web_call()
                (ret_res, _arms, still_unaccented), web_res = await asyncio.gather(local_task, web_task)
                timings["web_search_ms"] = round(web_res.elapsed_ms, 2)
                yield (
                    "stage",
                    {
                        "stage": "web_searching",
                        "status": "finished",
                        "web_hits": len(web_res.chunks),
                        "elapsed_ms": timings["web_search_ms"],
                        "hub_cache": web_res.hub_cache_status,
                    },
                )
            else:
                ret_res, _arms, still_unaccented = await loop.run_in_executor(
                    None, lambda: self._run_retrieval_sync(snap, plan, budget)
                )
            timings["retrieval_total_ms"] = round((time.perf_counter() - t_ret) * 1000.0, 2)
            timings["rerank_ms"] = (
                round(ret_res.elapsed_ms, 2)
                if ret_res.retriever_id.startswith("cross_encoder:") and not ret_res.degraded
                else 0.0
            )
            if is_disconnected and await is_disconnected():
                budget.cancel()
            budget.check_active()
            yield (
                "stage",
                {
                    "stage": "retrieving",
                    "status": "finished",
                    "candidates": len(ret_res.candidates),
                    "elapsed_ms": timings["retrieval_total_ms"],
                },
            )

            # Stage 2.2: Post-retrieval low-confidence Live UIT Web fallback (strictly UIT-domain queries)
            top_ce_logit: Optional[float] = None
            second_ce_logit: Optional[float] = None
            if ret_res.candidates and ret_res.candidates[0].score_type == "cross_logit":
                top_ce_logit = float(ret_res.candidates[0].raw_score)
                if len(ret_res.candidates) > 1 and ret_res.candidates[1].score_type == "cross_logit":
                    second_ce_logit = float(ret_res.candidates[1].raw_score)

            if (
                web_res is None
                and self._web_searcher is not None
                and self._web_searcher.enabled
            ):
                local_overlap_count: Optional[int] = None
                if ret_res.candidates:
                    top_ch = snap.chunks_by_id.get(ret_res.candidates[0].chunk_id)
                    if top_ch is not None:
                        q_terms = set(_extract_query_terms(plan.standalone_query or plan.normalized_text))
                        ch_terms = set(tokenize_vietnamese_accent_folded(f"{top_ch.title} {top_ch.text[:1600]}"))
                        local_overlap_count = len(q_terms & ch_terms)
                post_web_trigger = evaluate_web_search_trigger(
                    plan,
                    phase="post_retrieval",
                    top_ce_logit=top_ce_logit,
                    local_candidate_count=len(ret_res.candidates),
                    local_overlap_count=local_overlap_count,
                )
                if post_web_trigger.should_search:
                    self.metrics["web_search_triggered"] += 1
                    self.metrics["web_search_fallbacks"] += 1
                    active_web_reason = post_web_trigger.reason
                    yield (
                        "stage",
                        {"stage": "web_searching", "status": "started", "reason": post_web_trigger.reason},
                    )
                    try:
                        web_res = await self._web_searcher.search(plan, trigger=post_web_trigger, parent_budget=budget)
                    except (BudgetExceededError, asyncio.CancelledError):
                        raise
                    except Exception:
                        web_res = LiveWebSearchResult(warnings=["web_search_degraded"], trigger_reason=post_web_trigger.reason)
                    timings["web_search_ms"] = round(web_res.elapsed_ms, 2)
                    if is_disconnected and await is_disconnected():
                        budget.cancel()
                    budget.check_active()
                    yield (
                        "stage",
                        {
                            "stage": "web_searching",
                            "status": "finished",
                            "web_hits": len(web_res.chunks),
                            "elapsed_ms": timings["web_search_ms"],
                            "hub_cache": web_res.hub_cache_status,
                        },
                    )

            # Merge verified Live UIT Web chunks into a request-local view (never mutating shared snapshot)
            web_used = bool(web_res is not None and web_res.chunks)
            web_hits = len(web_res.chunks) if web_res is not None else 0
            request_chunks_by_id: Dict[str, Chunk] = snap.chunks_by_id
            effective_candidates: List[Candidate] = list(ret_res.candidates)
            if web_used and web_res is not None:
                self.metrics["web_search_hits"] += web_hits
                request_chunks_by_id = dict(snap.chunks_by_id)
                for wch in web_res.chunks:
                    request_chunks_by_id[wch.chunk_id] = wch
                merged_cands: List[Candidate] = []
                seen_cids: set[str] = set()
                for c in list(web_res.candidates) + list(ret_res.candidates):
                    if c.chunk_id not in seen_cids:
                        seen_cids.add(c.chunk_id)
                        merged_cands.append(c.model_copy(update={"rank": len(merged_cands) + 1}))
                effective_candidates = merged_cands

            # Stage 2.5: Dev-calibrated semantic abstention gate (applies strictly to cross-encoder logits;
            # bypassed when live official UIT web search rescued fresh verified chunks)
            abs_dec = evaluate_abstention_gate(
                query=plan.normalized_text,
                top_rerank_logit=None if web_used else top_ce_logit,
                second_rerank_logit=None if web_used else second_ce_logit,
                min_logit_threshold=self._min_rerank_logit,
                enable_private_refusal=self._enable_private_refusal,
            )
            if abs_dec.should_abstain:
                abs_text = (
                    "Các tài liệu hiện có trong nguồn dữ liệu không đạt ngưỡng liên quan tối thiểu "
                    "để trả lời chắc chắn câu hỏi này. Hệ thống từ chối suy đoán."
                )
                lim_claim = ClaimUnit(
                    claim_id="C01",
                    kind="limitation",
                    text=abs_text,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                )
                env = self._build_policy_envelope(
                    request_id=request_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    plan=plan,
                    snap=snap,
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    claims=[lim_claim],
                    citations=[],
                    answer=abs_text,
                    freshness_state=FreshnessState.UNKNOWN_DATE,
                    warnings=[abs_dec.reason_code or "low_cross_encoder_relevance"],
                    provider_info=prov_info,
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Turn cancelled before commit.")
                    env = env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                yield ("unit", {"unit_id": "C01", "kind": "limitation", "text": abs_text, "citation_ids": []})
                yield ("done", {"response": env.model_dump(mode="json")})
                return

            # Stage 3: Temporal & Authority Policy
            temp_dec = evaluate_temporal_policy(plan, effective_candidates, request_chunks_by_id)

            # Ambiguous cohorts observed in active evidence -> ask clarification without guessing
            if temp_dec.ambiguous_cohorts:
                cohorts_str = ", ".join(temp_dec.ambiguous_cohorts)
                clar_text = (
                    f"Tài liệu hiện có quy định khác nhau cho các khóa ({cohorts_str}). "
                    f"Bạn muốn tra cứu thông tin áp dụng cho khóa nào?"
                )
                clar_claim = ClaimUnit(
                    claim_id="C01",
                    kind="clarification",
                    text=clar_text,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                )
                env = self._build_policy_envelope(
                    request_id=request_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    plan=plan,
                    snap=snap,
                    status=AnswerStatus.NEEDS_CLARIFICATION,
                    claims=[clar_claim],
                    citations=[],
                    answer=clar_text,
                    freshness_state=temp_dec.freshness_state,
                    warnings=list(temp_dec.warnings),
                    provider_info=prov_info,
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Turn cancelled before commit.")
                    env = env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                yield ("unit", {"unit_id": "C01", "kind": "clarification", "text": clar_text, "citation_ids": []})
                yield ("done", {"response": env.model_dump(mode="json")})
                return

            # Same-authority conflict -> expose both verified sources, never pick silently
            if temp_dec.freshness_state == FreshnessState.CONFLICT and temp_dec.conflict_chunk_ids:
                conflict_cands = [
                    c for c in temp_dec.applicable_candidates if c.chunk_id in set(temp_dec.conflict_chunk_ids)
                ]
                evidence_refs, pack_warns = pack_evidence(
                    plan,
                    conflict_cands,
                    request_chunks_by_id,
                    temp_dec.applicability_by_chunk,
                    max_chunks=4,
                    max_total_chars=settings.MAX_EVIDENCE_CHARS,
                )
                yield ("evidence", {"count": len(evidence_refs), "freshness_state": temp_dec.freshness_state.value})
                claims: List[ClaimUnit] = [
                    ClaimUnit(
                        claim_id="C00",
                        kind="limitation",
                        text="Phát hiện mâu thuẫn giữa hai nguồn cùng cấp thẩm quyền cho cùng đối tượng/thời điểm; hệ thống trích dẫn cả hai nguồn để bạn đối chiếu trực tiếp:",
                        evidence_ids=[],
                        support_status=ClaimSupportStatus.CONFLICTING,
                        semantic_status=SemanticStatus.NOT_CHECKED,
                    )
                ]
                ev_by_id = {ev.evidence_id: ev for ev in evidence_refs}
                verified_conflict_refs: List[EvidenceRef] = []
                for idx, ev in enumerate(evidence_refs[:2], start=1):
                    cand_unit = DraftUnit(
                        unit_id=f"C{idx:02d}",
                        kind="fact",
                        text=ev.quote,
                        evidence_ids=[ev.evidence_id],
                        quote_spans=[ev.quote],
                    )
                    cl, _ = verify_unit(cand_unit, ev_by_id)
                    if cl.support_status == ClaimSupportStatus.SPAN_VERIFIED:
                        claims.append(cl)
                        verified_conflict_refs.append(ev)
                rendered = "\n\n".join(
                    f"{c.text} {' '.join(f'[{e}]' for e in c.evidence_ids)}".strip() for c in claims
                )
                env = self._build_policy_envelope(
                    request_id=request_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    plan=plan,
                    snap=snap,
                    status=AnswerStatus.CONFLICTING_EVIDENCE,
                    claims=claims,
                    citations=verified_conflict_refs,
                    answer=rendered,
                    freshness_state=FreshnessState.CONFLICT,
                    warnings=list(temp_dec.warnings) + pack_warns,
                    provider_info=prov_info,
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Turn cancelled before commit.")
                    env = env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                for cl in claims:
                    yield ("unit", {"unit_id": cl.claim_id, "kind": cl.kind, "text": cl.text, "citation_ids": cl.evidence_ids})
                yield ("done", {"response": env.model_dump(mode="json")})
                return

            # Pack bounded evidence (with optional DEV-calibrated Dynamic Context Pruning on crisp single-hit queries)
            pack_max_chunks = settings.TOP_K_RETRIEVAL
            pack_max_chars = settings.MAX_EVIDENCE_CHARS
            was_dynamically_pruned = False
            if (
                self._enable_dynamic_pruning
                and top_ce_logit is not None
                and top_ce_logit >= self._pruning_min_logit
                and (second_ce_logit is None or (second_ce_logit < 4.0 and (top_ce_logit - second_ce_logit) >= self._pruning_min_margin))
                and plan.intent not in {QueryIntent.LIST, QueryIntent.COMPARISON}
                and plan.temporal_mode == TemporalMode.UNSPECIFIED
                and not has_history
                and temp_dec.freshness_state != FreshnessState.CONFLICT
            ):
                pack_max_chunks = 3
                pack_max_chars = min(3200, settings.MAX_EVIDENCE_CHARS)
                was_dynamically_pruned = True
                self.metrics["dynamic_pruned_turns"] += 1

            evidence_refs, pack_warns = pack_evidence(
                plan,
                temp_dec.applicable_candidates,
                request_chunks_by_id,
                temp_dec.applicability_by_chunk,
                max_chunks=pack_max_chunks,
                max_total_chars=pack_max_chars,
            )
            yield ("evidence", {"count": len(evidence_refs), "freshness_state": temp_dec.freshness_state.value})

            if not evidence_refs:
                if temp_dec.freshness_state == FreshnessState.STALE:
                    msg = (
                        f"Không có tài liệu còn hiệu lực tại ngày {plan.as_of_date} "
                        "(các văn bản liên quan đã hết hiệu lực, bị thay thế hoặc bị thu hồi)."
                    )
                else:
                    msg = "Hiện chưa tìm thấy bằng chứng phù hợp trong nguồn dữ liệu đã xác nhận cho câu hỏi này."
                lim_claim = ClaimUnit(
                    claim_id="C01",
                    kind="limitation",
                    text=msg,
                    evidence_ids=[],
                    support_status=ClaimSupportStatus.UNVERIFIED,
                    semantic_status=SemanticStatus.NOT_CHECKED,
                )
                env = self._build_policy_envelope(
                    request_id=request_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    plan=plan,
                    snap=snap,
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    claims=[lim_claim],
                    citations=[],
                    answer=msg,
                    freshness_state=temp_dec.freshness_state,
                    warnings=list(temp_dec.warnings) + pack_warns,
                    provider_info=prov_info,
                )
                if lease is not None:
                    committed, new_rev = self.session_store.commit_turn(
                        lease=lease,
                        question=plan.normalized_text,
                        envelope=env,
                        client_request_id=client_request_id,
                        request_body_for_hash=req_hash_payload,
                    )
                    if not committed:
                        raise asyncio.CancelledError("Turn cancelled before commit.")
                    env = env.model_copy(update={"session_revision": new_rev})
                self.metrics["requests_completed"] += 1
                yield ("unit", {"unit_id": "C01", "kind": "limitation", "text": msg, "citation_ids": []})
                yield ("done", {"response": env.model_dump(mode="json")})
                return

            # Stage 3.5: Optional Latency-Quality Confidence Router (Primary vs Fast Core)
            route_dec: Optional[RouteDecision] = None
            if self._fast_provider is not None and provider_override is None:
                route_dec = select_generation_tier(
                    plan=plan,
                    evidence=evidence_refs,
                    freshness_state=temp_dec.freshness_state,
                    has_history=has_history,
                    top_rerank_logit=top_ce_logit,
                    second_rerank_logit=second_ce_logit,
                    still_unaccented=still_unaccented,
                    live_web_grounded=web_used,
                    config=self._router_config,
                )
                if route_dec.tier == "fast":
                    provider = self._fast_provider
                    prov_info = provider.describe()
                    self.metrics["route_fast"] += 1
                else:
                    self.metrics["route_primary"] += 1

            # Stage 4: Generation & Unit Verification
            t_gen = time.perf_counter()
            yield ("stage", {"stage": "generating", "status": "started"})
            evidence_by_id = {ev.evidence_id: ev for ev in evidence_refs}
            collected_units: List[DraftUnit] = []
            final_draft: Optional[AnswerDraft] = None

            async for ev in provider.stream_units(
                plan,
                evidence_refs,
                history_turns=history_turns,
                budget=budget,
            ):
                if is_disconnected and await is_disconnected():
                    budget.cancel()
                budget.check_active()
                if ev.kind == "error":
                    self.metrics["requests_failed"] += 1
                    if lease is not None:
                        self.session_store.release_lease(lease)
                    yield (
                        "error",
                        {
                            "error_code": ev.error_code or "provider_error",
                            "message": ev.message or "Provider failed during generation.",
                            "retryable": True,
                            "request_id": request_id,
                            "trace_id": trace_id,
                        },
                    )
                    return
                if ev.kind == "unit" and ev.unit is not None:
                    collected_units.append(ev.unit)
                    # Only emit verified units incrementally if native streaming mode
                    if prov_info.stream_mode == "native_verified_units":
                        cl, used_eids = verify_unit(ev.unit, evidence_by_id)
                        if (ev.unit.kind == "fact" and cl.support_status == ClaimSupportStatus.SPAN_VERIFIED) or (
                            ev.unit.kind != "fact" and cl.rejection_reason is None and cl.text
                        ):
                            yield (
                                "unit",
                                {
                                    "unit_id": cl.claim_id,
                                    "kind": cl.kind,
                                    "text": cl.text,
                                    "citation_ids": used_eids,
                                },
                            )
                elif ev.kind == "done" and ev.draft is not None:
                    final_draft = ev.draft

            if final_draft is None:
                final_draft = AnswerDraft(
                    status=AnswerStatus.ANSWERED,
                    units=collected_units,
                    suggestions=[],
                    provider_info=prov_info,
                )

            timings["generation_ms"] = round((time.perf_counter() - t_gen) * 1000.0, 2)
            yield ("stage", {"stage": "verifying", "status": "started"})
            ver: VerificationResult = verify_draft(final_draft, evidence_refs, plan, temp_dec.freshness_state)

            # Stage 4.5: Security-Gated Verifier-Guided 1-Shot Self-Repair
            # Triggers ONLY on JSON parse truncation or fixable structural rejections;
            # NEVER repairs legitimate abstentions or security/prompt-injection blocks!
            repair_warnings: List[str] = []
            if (
                self._enable_self_repair
                and prov_info.stream_mode != "native_verified_units"
                and (final_draft.parse_error is not None or bool(ver.rejected_units))
            ):
                has_security_block = any(r in _NON_REPAIRABLE_REASONS for _, r in ver.rejected_units)
                if not has_security_block and budget.remaining_seconds() >= self._min_repair_budget_seconds:
                    # Escalate Fast Core failures to Primary/Repair provider when available
                    repair_target = (
                        self._repair_provider
                        or (self._provider if (route_dec is not None and route_dec.tier == "fast") else provider)
                    )
                    repair_fn = getattr(repair_target, "repair", None)
                    if callable(repair_fn):
                        diagnostics: List[str] = []
                        if final_draft.parse_error:
                            diagnostics.append(final_draft.parse_error)
                        diagnostics.extend(reason for _, reason in ver.rejected_units)
                        self.metrics["self_repair_attempted"] += 1
                        t_rep = time.perf_counter()
                        yield ("stage", {"stage": "repairing", "status": "started"})
                        try:
                            repaired_draft = await repair_fn(
                                plan,
                                evidence_refs,
                                failure_diagnostics=diagnostics,
                                history_turns=history_turns,
                                budget=budget,
                            )
                            ver_rep = verify_draft(repaired_draft, evidence_refs, plan, temp_dec.freshness_state)
                            orig_facts = sum(
                                1 for c in ver.claims if c.kind == "fact" and c.support_status == ClaimSupportStatus.SPAN_VERIFIED
                            )
                            rep_facts = sum(
                                1 for c in ver_rep.claims if c.kind == "fact" and c.support_status == ClaimSupportStatus.SPAN_VERIFIED
                            )
                            improved = (
                                rep_facts > orig_facts
                                or (rep_facts == orig_facts and rep_facts > 0 and len(ver_rep.rejected_units) < len(ver.rejected_units))
                                or (final_draft.parse_error is not None and repaired_draft.parse_error is None)
                            )
                            if improved:
                                ver = ver_rep
                                final_draft = repaired_draft
                                self.metrics["self_repair_succeeded"] += 1
                                repair_warnings.append("self_repair_applied")
                            else:
                                repair_warnings.append("self_repair_no_gain")
                        except (BudgetExceededError, asyncio.CancelledError):
                            raise
                        except Exception:
                            repair_warnings.append("self_repair_failed")
                        finally:
                            timings["repair_ms"] = round((time.perf_counter() - t_rep) * 1000.0, 2)
                            yield ("stage", {"stage": "repairing", "status": "finished", "elapsed_ms": timings["repair_ms"]})

            # Stage 4.6: Optional Independent Auxiliary NLI Semantic Entailment Verification
            # Supports risk-selective NLI mode and cross-model independence (judge != generator).
            nli_warnings: List[str] = []
            nli_dropped_total = 0
            if self._nli_verifier is not None and prov_info.stream_mode != "native_verified_units":
                active_model = (final_draft.provider_info or prov_info).model
                active_nli = self._nli_verifier
                if active_nli.model_id == active_model and self._secondary_nli_verifier is not None:
                    active_nli = self._secondary_nli_verifier

                cited_doc_ids = {ev.doc_id for ev in ver.citations}
                is_high_risk_turn = (
                    (route_dec is not None and route_dec.tier == "fast")
                    or len(cited_doc_ids) >= 2
                    or ("self_repair_applied" in repair_warnings)
                    or plan.temporal_mode != TemporalMode.UNSPECIFIED
                )
                run_remote_nli = (self._nli_mode == "always") or is_high_risk_turn
                if run_remote_nli:
                    t_nli = time.perf_counter()
                    yield ("stage", {"stage": "nli_verifying", "status": "started"})
                    before_rejected = len(ver.rejected_units)
                    ver = await active_nli.verify_entailment(ver, evidence_refs, budget=budget)
                    timings["nli_ms"] = round((time.perf_counter() - t_nli) * 1000.0, 2)
                    if active_nli.last_telemetry and active_nli.last_telemetry.checked:
                        self.metrics["nli_checked"] += 1
                    nli_dropped_total = len(ver.rejected_units) - before_rejected
                    if nli_dropped_total > 0:
                        self.metrics["nli_rejected"] += nli_dropped_total
                    yield ("stage", {"stage": "nli_verifying", "status": "finished", "elapsed_ms": timings["nli_ms"]})
                else:
                    # Zero-latency verbatim check only on low-risk single-doc Primary 550B turns (honest NOT_CHECKED if paraphrased)
                    from app.rag.nli_verifier import is_strict_verbatim_entailed

                    ev_by_id_local = {ev.evidence_id: ev for ev in evidence_refs}
                    upgraded: List[ClaimUnit] = []
                    for cl in ver.claims:
                        if cl.kind == "fact" and cl.support_status == ClaimSupportStatus.SPAN_VERIFIED:
                            q_texts = [ev_by_id_local[e].quote for e in cl.evidence_ids if e in ev_by_id_local]
                            if is_strict_verbatim_entailed(cl.text, q_texts):
                                upgraded.append(cl.model_copy(update={"semantic_status": SemanticStatus.SUPPORTED}))
                                continue
                        upgraded.append(cl)
                    ver = VerificationResult(
                        status=ver.status,
                        claims=upgraded,
                        citations=ver.citations,
                        rendered_answer=ver.rendered_answer,
                        warnings=ver.warnings,
                        rejected_units=ver.rejected_units,
                    )

            # Stage 4.7: Fast -> Primary Escalation (RT-P3B-01)
            # Triggers when Fast Core either (a) had a claim rejected by NLI, OR (b) unexpectedly abstained
            # (`INSUFFICIENT_EVIDENCE`) despite high cross-encoder retrieval confidence (`fast_high_conf_factoid`),
            # provided NO security/prompt-injection block occurred. Primary 550B retains 0.0000 FAR!
            has_sec_block_final = any(r in _NON_REPAIRABLE_REASONS for _, r in ver.rejected_units)
            fast_timid_abstain = (
                route_dec is not None
                and route_dec.tier == "fast"
                and ver.status == AnswerStatus.INSUFFICIENT_EVIDENCE
                and not has_sec_block_final
            )
            if (
                self._enable_nli_escalation
                and prov_info.stream_mode != "native_verified_units"
                and route_dec is not None
                and route_dec.tier == "fast"
                and provider is not self._provider
                and not has_sec_block_final
                and (nli_dropped_total > 0 or fast_timid_abstain)
                and budget.remaining_seconds() >= self._min_repair_budget_seconds
            ):
                t_esc = time.perf_counter()
                self.metrics["nli_escalations"] += 1
                yield ("stage", {"stage": "escalating_primary", "status": "started"})
                try:
                    # If evidence had been dynamically pruned for Fast Core, restore full top-K for Primary escalation
                    esc_evidence = evidence_refs
                    if was_dynamically_pruned:
                        esc_evidence, _ = pack_evidence(
                            plan,
                            temp_dec.applicable_candidates,
                            snap.chunks_by_id,
                            temp_dec.applicability_by_chunk,
                            max_chunks=settings.TOP_K_RETRIEVAL,
                            max_total_chars=settings.MAX_EVIDENCE_CHARS,
                        )
                        yield ("evidence", {"count": len(esc_evidence), "freshness_state": temp_dec.freshness_state.value})

                    esc_draft = await self._provider.generate(
                        plan,
                        esc_evidence,
                        history_turns=history_turns,
                        budget=budget,
                    )
                    ver_esc = verify_draft(esc_draft, esc_evidence, plan, temp_dec.freshness_state)
                    # Audit escalated Primary draft with independent NLI judge when available
                    if self._nli_verifier is not None:
                        esc_nli = self._nli_verifier
                        # Judge must differ from the model that actually wrote the draft (with failover
                        # that is not necessarily the chain's nominal Primary).
                        esc_model = (esc_draft.provider_info or self._provider.describe()).model
                        if esc_nli.model_id == esc_model and self._secondary_nli_verifier is not None:
                            esc_nli = self._secondary_nli_verifier
                        if budget.remaining_seconds() >= esc_nli.min_budget_seconds:
                            ver_esc = await esc_nli.verify_entailment(ver_esc, esc_evidence, budget=budget)
                    orig_facts = sum(
                        1 for c in ver.claims if c.kind == "fact" and c.support_status == ClaimSupportStatus.SPAN_VERIFIED
                    )
                    esc_facts = sum(
                        1 for c in ver_esc.claims if c.kind == "fact" and c.support_status == ClaimSupportStatus.SPAN_VERIFIED
                    )
                    if esc_facts > orig_facts or (esc_facts == orig_facts and esc_facts > 0 and ver_esc.status == AnswerStatus.ANSWERED):
                        ver = ver_esc
                        final_draft = esc_draft
                        evidence_refs = esc_evidence
                        esc_tag = "nli_fast_escalated_to_primary" if nli_dropped_total > 0 else "fast_abstain_escalated_to_primary"
                        nli_warnings.append(esc_tag)
                except (BudgetExceededError, asyncio.CancelledError):
                    raise
                except Exception:
                    nli_warnings.append("nli_escalation_failed")
                finally:
                    timings["escalation_ms"] = round((time.perf_counter() - t_esc) * 1000.0, 2)
                    yield ("stage", {"stage": "escalating_primary", "status": "finished", "elapsed_ms": timings["escalation_ms"]})

            # Stage 4.8: Degraded-mode relevance gate (P5)
            draft_prov = final_draft.provider_info or prov_info
            if (
                draft_prov.degraded
                and self._degraded_min_rerank_logit is not None
                and ver.status in (AnswerStatus.ANSWERED, AnswerStatus.PARTIAL)
                and (top_ce_logit is None or top_ce_logit < self._degraded_min_rerank_logit)
            ):
                gate_text = (
                    "Các mô hình ngôn ngữ đang tạm thời không phản hồi và đoạn tài liệu tìm được chưa đủ "
                    "liên quan để trích dẫn trực tiếp. Hệ thống từ chối suy đoán; bạn vui lòng hỏi lại sau ít phút."
                )
                ver = VerificationResult(
                    status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    claims=[
                        ClaimUnit(
                            claim_id="C01",
                            kind="limitation",
                            text=gate_text,
                            evidence_ids=[],
                            support_status=ClaimSupportStatus.UNVERIFIED,
                            semantic_status=SemanticStatus.NOT_CHECKED,
                        )
                    ],
                    citations=[],
                    rendered_answer=gate_text,
                    warnings=list(ver.warnings) + ["degraded_relevance_gate_abstained"],
                    rejected_units=list(ver.rejected_units),
                )

            yield ("stage", {"stage": "verifying", "status": "finished"})

            # In buffered_verified mode, emit verified units only AFTER full structural + NLI verification
            if prov_info.stream_mode != "native_verified_units":
                for cl in ver.claims:
                    yield (
                        "unit",
                        {
                            "unit_id": cl.claim_id,
                            "kind": cl.kind,
                            "text": cl.text,
                            "citation_ids": cl.evidence_ids,
                        },
                    )

            used_prov = final_draft.provider_info or prov_info
            # A degraded (LLM-unavailable) answer is flagged so it is never cached and the UI can say so.
            degraded_warnings = ["llm_unavailable_extractive_fallback"] if used_prov.degraded else []
            all_warnings = list(dict.fromkeys(
                list(temp_dec.warnings) + pack_warns + ver.warnings + repair_warnings + nli_warnings + degraded_warnings
            ))
            timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            self.last_turn_timings = dict(timings)
            ttft_val = final_draft.ttft_ms
            env_telemetry = PipelineTelemetry(
                route_tier=(route_dec.tier if route_dec is not None else "single"),
                route_reason=(route_dec.reason if route_dec is not None else "default"),
                cache_hit=False,
                dynamic_pruned=was_dynamically_pruned,
                packed_evidence_count=len(evidence_refs),
                self_repair_applied=("self_repair_applied" in repair_warnings),
                nli_escalated=(
                    "nli_fast_escalated_to_primary" in nli_warnings
                    or "fast_abstain_escalated_to_primary" in nli_warnings
                ),
                web_search_used=web_used,
                web_search_reason=active_web_reason if web_used else "",
                web_hits=web_hits,
                stage_timings_ms=dict(timings),
                ttft_ms=ttft_val,
                top_rerank_logit=top_ce_logit,
            )
            env = self._build_policy_envelope(
                request_id=request_id,
                turn_id=turn_id,
                trace_id=trace_id,
                plan=plan,
                snap=snap,
                status=ver.status,
                claims=ver.claims,
                citations=ver.citations,
                answer=ver.rendered_answer,
                freshness_state=temp_dec.freshness_state,
                warnings=all_warnings,
                provider_info=used_prov,
                cache_status=(
                    "miss"
                    if (not has_history and not is_byok and not web_used and plan.privacy_class == PrivacyClass.PUBLIC_STATELESS)
                    else "bypass"
                ),
                telemetry=env_telemetry,
            )

            # Re-check cancellation BEFORE committing session or cache!
            if is_disconnected and await is_disconnected():
                budget.cancel()
            budget.check_active()

            if lease is not None:
                committed, new_rev = self.session_store.commit_turn(
                    lease=lease,
                    question=plan.normalized_text,
                    envelope=env,
                    client_request_id=client_request_id,
                    request_body_for_hash=req_hash_payload,
                )
                if not committed:
                    raise asyncio.CancelledError("Turn was cancelled or session modified before commit.")
                env = env.model_copy(update={"session_revision": new_rev})

            # Write to cache ONLY if eligible public stateless verified answer with zero warnings (never cache live_used=True)
            self.cache.set(
                cache_key_inputs,
                env.model_dump(mode="json"),
                status=env.status,
                has_history=has_history,
                is_byok=is_byok,
                live_used=web_used,
                has_warnings=bool(all_warnings),
            )

            self.metrics["requests_completed"] += 1
            emit_trace_event(
                app_logger,
                trace_id=trace_id,
                request_id=request_id,
                stage="orchestrator",
                event="end",
                status=env.status.value,
                elapsed_ms=timings["total_ms"],
                extra={
                    "corpus_version": snap.corpus_version,
                    "provider_id": used_prov.provider_id,
                    "model": used_prov.model,
                    "stream_mode": used_prov.stream_mode,
                    "route_tier": route_dec.tier if route_dec is not None else "single",
                    "route_reason": route_dec.reason if route_dec is not None else "default",
                    "evidence_count": len(env.citations),
                    "packed_evidence_count": len(evidence_refs),
                    "cache_status": env.cache_status,
                    "timings_ms": timings,
                },
            )
            yield ("done", {"response": env.model_dump(mode="json")})

        except asyncio.CancelledError:
            self.metrics["requests_cancelled"] += 1
            if lease is not None:
                self.session_store.release_lease(lease)
            yield (
                "cancelled",
                {
                    "turn_id": turn_id,
                    "request_id": request_id,
                    "trace_id": trace_id,
                    "message": "Request cancelled before completion; no history committed.",
                },
            )
        except BudgetExceededError as exc:
            self.metrics["requests_failed"] += 1
            if lease is not None:
                self.session_store.release_lease(lease)
            yield (
                "error",
                {
                    "error_code": exc.error_code,
                    "message": exc.safe_message,
                    "retryable": True,
                    "request_id": request_id,
                    "trace_id": trace_id,
                },
            )
        except RagError as exc:
            self.metrics["requests_failed"] += 1
            if lease is not None:
                self.session_store.release_lease(lease)
            yield (
                "error",
                {
                    "error_code": exc.error_code,
                    "message": exc.safe_message,
                    "retryable": exc.retryable,
                    "request_id": request_id,
                    "trace_id": trace_id,
                },
            )
        except Exception as exc:
            self.metrics["requests_failed"] += 1
            if lease is not None:
                self.session_store.release_lease(lease)
            emit_trace_event(
                app_logger,
                trace_id=trace_id,
                request_id=request_id,
                stage="orchestrator",
                event="error",
                status="error",
                error_code=type(exc).__name__,
            )
            yield (
                "error",
                {
                    "error_code": "internal_error",
                    "message": "Internal error processing request.",
                    "retryable": True,
                    "request_id": request_id,
                    "trace_id": trace_id,
                },
            )
        finally:
            self._active_budgets.pop(turn_id, None)
            if slot_acquired:
                self._semaphore.release()

    async def handle_chat(
        self,
        *,
        message: str,
        scope: ScopeValue = ScopeValue.AUTO,
        session_id: Optional[str] = None,
        owner_token: Optional[str] = None,
        client_request_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
        as_of_date: Optional[str] = None,
        mode: str = "normal",
        allow_live: bool = False,
        is_byok: bool = False,
        provider_override: Optional[GeneratorProvider] = None,
    ) -> AnswerEnvelope:
        """Collect interface reusing the exact same stream_chat orchestration pipeline."""
        terminal_done: Optional[AnswerEnvelope] = None
        terminal_error: Optional[Dict[str, Any]] = None
        cancelled = False

        async for event_type, payload in self.stream_chat(
            message=message,
            scope=scope,
            session_id=session_id,
            owner_token=owner_token,
            client_request_id=client_request_id,
            expected_revision=expected_revision,
            as_of_date=as_of_date,
            mode=mode,
            allow_live=allow_live,
            is_byok=is_byok,
            provider_override=provider_override,
        ):
            if event_type == "done":
                terminal_done = AnswerEnvelope(**payload["response"])
            elif event_type == "error":
                terminal_error = payload
            elif event_type == "cancelled":
                cancelled = True

        if terminal_done is not None:
            return terminal_done
        if cancelled:
            raise RagError("Turn was cancelled.", error_code="cancelled", http_status=499, retryable=False)
        if terminal_error is not None:
            code = terminal_error.get("error_code", "internal_error")
            http_status = 429 if code == "server_overloaded" else 503 if code in {"corpus_unavailable", "provider_unavailable"} else 504 if code == "deadline_exceeded" else 500
            raise RagError(
                terminal_error.get("message", "Request failed."),
                error_code=code,
                http_status=http_status,
                retryable=bool(terminal_error.get("retryable", False)),
            )
        raise RagError("Pipeline ended without terminal event.", error_code="protocol_error", http_status=500)
