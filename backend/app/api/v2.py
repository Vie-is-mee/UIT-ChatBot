"""Canonical API v2 routes, rate limiting, owner authentication, SSE streaming, and health probes."""
from __future__ import annotations

import hmac
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.core.auth import RotatingIPHasher
from app.core.contracts import (
    AnswerEnvelope,
    CancelTurnResponse,
    ChatRequestV2,
    FeedbackRequestV2,
    SessionCreateResponse,
    SessionHistoryResponse,
)
from app.core.errors import AuthError, ForbiddenError, NotFoundError, OverloadError, RagError, RateLimitError
from app.rag.orchestrator import RagOrchestrator, format_sse_frame
from app.storage.feedback import FeedbackStore

router = APIRouter()
health_router = APIRouter()


class BoundedRateLimiter:
    """Memory-bounded sliding-window rate limiter keyed by salted IP hash (fixes F07 leak & F15 PII)."""

    def __init__(self, *, max_requests: int = 30, window_seconds: int = 60, max_buckets: int = 2048) -> None:
        self._max_requests = max(1, int(max_requests))
        self._window = max(1, int(window_seconds))
        self._max_buckets = max(16, int(max_buckets))
        self._hasher = RotatingIPHasher()
        self._buckets: OrderedDict[str, List[float]] = OrderedDict()

    def check(self, client_ip: Optional[str]) -> None:
        key = self._hasher.hash_ip(client_ip)
        now = time.monotonic()
        ts = [t for t in self._buckets.get(key, []) if now - t < self._window]
        if len(ts) >= self._max_requests:
            retry_after = max(1, int(self._window - (now - ts[0])))
            raise RateLimitError("Rate limit exceeded.", retry_after=retry_after)
        ts.append(now)
        self._buckets[key] = ts
        self._buckets.move_to_end(key)
        while len(self._buckets) > self._max_buckets:
            self._buckets.popitem(last=False)

    def clear(self) -> None:
        self._buckets.clear()


def extract_owner_token(request: Request) -> Optional[str]:
    """Accept owner credential via X-Owner-Token header, Authorization Bearer, or HttpOnly cookie."""
    header_tok = request.headers.get("X-Owner-Token", "").strip()
    if header_tok:
        return header_tok
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    cookie_tok = request.cookies.get("uit_rag_owner_token", "").strip()
    return cookie_tok or None


def _get_orchestrator(request: Request) -> RagOrchestrator:
    orch: Optional[RagOrchestrator] = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized.")
    return orch


def _get_feedback_store(request: Request) -> FeedbackStore:
    store: Optional[FeedbackStore] = getattr(request.app.state, "feedback_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Feedback store not initialized.")
    return store


def _get_rate_limiter(request: Request) -> BoundedRateLimiter:
    limiter: Optional[BoundedRateLimiter] = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = BoundedRateLimiter(
            max_requests=settings.RATE_LIMIT_MAX_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
            max_buckets=settings.RATE_LIMIT_MAX_BUCKETS,
        )
        request.app.state.rate_limiter = limiter
    return limiter


def _raise_http_for_rag_error(exc: RagError) -> None:
    headers: Dict[str, str] = {}
    if isinstance(exc, (RateLimitError, OverloadError)):
        headers["Retry-After"] = str(exc.retry_after)
    raise HTTPException(
        status_code=exc.http_status,
        detail={
            "schema_version": "2.0",
            "error_code": exc.error_code,
            "message": exc.safe_message,
            "retryable": exc.retryable,
        },
        headers=headers or None,
    )


# ── Health probes (F13) ───────────────────────────────────────────────────────

@health_router.get("/health/live")
async def health_live():
    """Minimal liveness probe — never makes external/provider calls."""
    return {"status": "alive", "version": "2.0.0"}


@health_router.get("/health/ready")
async def health_ready(request: Request):
    """Readiness probe returning 200 iff selected profile and validated corpus bundle are ready, else 503."""
    orch = getattr(request.app.state, "orchestrator", None)
    ready = orch is not None and orch.is_ready()
    snap = orch.snapshot if orch is not None else None
    payload = {
        "status": "ready" if ready else "unavailable",
        "profile": settings.RUNTIME_PROFILE,
        "corpus_version": snap.corpus_version if snap is not None else None,
        "web_live_enabled": settings.WEB_SEARCH_ENABLED,
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


# ── Sessions (F11) ────────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionCreateResponse, status_code=201)
async def create_session_v2(request: Request, response: Response):
    limiter = _get_rate_limiter(request)
    try:
        limiter.check(getattr(request.client, "host", None))
    except RagError as exc:
        _raise_http_for_rag_error(exc)

    orch = _get_orchestrator(request)
    created = orch.session_store.create_session()
    response.set_cookie(
        key="uit_rag_owner_token",
        value=created.owner_token,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        max_age=settings.SESSION_TTL_SECONDS,
    )
    return created


@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse)
async def get_session_v2(session_id: str, request: Request):
    orch = _get_orchestrator(request)
    token = extract_owner_token(request)
    try:
        return orch.session_store.get_history(session_id, token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session_v2(session_id: str, request: Request):
    orch = _get_orchestrator(request)
    token = extract_owner_token(request)
    try:
        orch.session_store.delete_session(session_id, token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)
    return Response(status_code=204)


# ── Chat & Streaming (F07, F08, T03) ──────────────────────────────────────────

@router.post("/chat", response_model=AnswerEnvelope)
async def chat_v2(body: ChatRequestV2, request: Request):
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    owner_token = extract_owner_token(request)
    is_byok = bool(request.headers.get("X-API-Key", "").strip())

    try:
        limiter.check(getattr(request.client, "host", None))
        return await orch.handle_chat(
            message=body.message,
            scope=body.scope,
            session_id=body.session_id,
            owner_token=owner_token,
            client_request_id=body.client_request_id,
            expected_revision=body.expected_revision,
            as_of_date=body.as_of_date,
            mode=body.mode,
            allow_live=body.allow_live,
            is_byok=is_byok,
        )
    except RagError as exc:
        _raise_http_for_rag_error(exc)


@router.post("/chat/stream")
async def chat_stream_v2(body: ChatRequestV2, request: Request):
    """Honest SSE endpoint: preflight auth/rate checks BEFORE headers, strictly increasing seq, one terminal."""
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    owner_token = extract_owner_token(request)
    is_byok = bool(request.headers.get("X-API-Key", "").strip())

    try:
        limiter.check(getattr(request.client, "host", None))
        if body.session_id:
            # Preflight session ownership check before sending 200 SSE headers
            orch.session_store.get_history(body.session_id, owner_token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)

    async def event_generator():
        seq = 0
        terminal_sent = False
        try:
            async for event_type, payload in orch.stream_chat(
                message=body.message,
                scope=body.scope,
                session_id=body.session_id,
                owner_token=owner_token,
                client_request_id=body.client_request_id,
                expected_revision=body.expected_revision,
                as_of_date=body.as_of_date,
                mode=body.mode,
                allow_live=body.allow_live,
                is_byok=is_byok,
                is_disconnected=request.is_disconnected,
            ):
                seq += 1
                if event_type in {"done", "error", "cancelled"}:
                    if terminal_sent:
                        break
                    terminal_sent = True
                yield format_sse_frame(seq, event_type, payload)
                if terminal_sent:
                    break
        except RagError as exc:
            if not terminal_sent:
                seq += 1
                yield format_sse_frame(
                    seq,
                    "error",
                    {
                        "error_code": exc.error_code,
                        "message": exc.safe_message,
                        "retryable": exc.retryable,
                    },
                )
        except Exception:
            if not terminal_sent:
                seq += 1
                yield format_sse_frame(
                    seq,
                    "error",
                    {
                        "error_code": "internal_error",
                        "message": "Stream failed unexpectedly.",
                        "retryable": True,
                    },
                )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/turns/{turn_id}/cancel", response_model=CancelTurnResponse)
async def cancel_turn_v2(turn_id: str, request: Request):
    orch = _get_orchestrator(request)
    owner_token = extract_owner_token(request)
    try:
        status = orch.cancel_turn(turn_id, owner_token)
        return CancelTurnResponse(turn_id=turn_id, status=status)  # type: ignore[arg-type]
    except RagError as exc:
        _raise_http_for_rag_error(exc)


# ── Feedback (F12) ────────────────────────────────────────────────────────────

@router.post("/feedback")
async def submit_feedback_v2(body: FeedbackRequestV2, request: Request):
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    fb_store = _get_feedback_store(request)
    owner_token = extract_owner_token(request)

    try:
        limiter.check(getattr(request.client, "host", None))
        owner_hash = orch.session_store.verify_message_ownership(
            body.session_id, body.message_id, owner_token
        )
        return fb_store.upsert_feedback(
            owner_hash=owner_hash,
            message_id=body.message_id,
            rating=body.rating,
            consent_store_note=body.consent_store_note,
            note=body.note,
        )
    except RagError as exc:
        _raise_http_for_rag_error(exc)


# ── Admin Aggregate Metrics (Disabled by default; zero raw user content) ──────

@router.get("/admin/metrics")
async def admin_metrics_v2(request: Request):
    if not settings.ENABLE_ADMIN_METRICS or not settings.ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="Admin metrics endpoint is disabled.")
    presented = request.headers.get("X-Admin-Token", "").strip()
    if not presented or not hmac.compare_digest(presented, settings.ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid admin token.")

    orch = _get_orchestrator(request)
    fb_store = _get_feedback_store(request)
    return {
        "schema_version": "2.0",
        "orchestrator": dict(orch.metrics),
        "cache": {
            "backend": orch.cache.backend_name,
            "size": orch.cache.size(),
            "metrics": dict(orch.cache.metrics),
        },
        "feedback_aggregate": fb_store.get_aggregate_stats(),
    }
