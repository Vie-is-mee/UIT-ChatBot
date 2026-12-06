"""Hardened legacy /api/v1/feedback routes (fixes F12: disables public raw stats leak, enforces ownership)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.v2 import _get_feedback_store, _get_orchestrator, _get_rate_limiter, _raise_http_for_rag_error, extract_owner_token
from app.core.errors import RagError

router = APIRouter()


class LegacyFeedbackRequest(BaseModel):
    message_id: str = Field(min_length=4, max_length=128)
    feedback_type: str
    session_id: str = Field(default="", max_length=128)
    consent_store_note: bool = False
    user_note: str = Field(default="", max_length=300)
    # Deprecated raw fields intentionally accepted-and-discarded so legacy clients do not crash
    question: str = ""
    answer: str = ""


@router.post("/feedback")
async def submit_feedback_v1(body: LegacyFeedbackRequest, request: Request):
    if body.feedback_type not in {"like", "dislike"}:
        raise HTTPException(status_code=422, detail="feedback_type must be 'like' or 'dislike'.")
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    fb_store = _get_feedback_store(request)
    token = extract_owner_token(request)

    try:
        limiter.check(getattr(request.client, "host", None))
        owner_hash = orch.session_store.verify_message_ownership(
            body.session_id, body.message_id, token
        )
        return fb_store.upsert_feedback(
            owner_hash=owner_hash,
            message_id=body.message_id,
            rating=body.feedback_type,
            consent_store_note=body.consent_store_note,
            note=body.user_note,
        )
    except RagError as exc:
        _raise_http_for_rag_error(exc)


@router.get("/feedback/stats")
async def get_feedback_stats_v1():
    """Public unauthenticated raw feedback stats endpoint permanently disabled (fixes F12)."""
    raise HTTPException(
        status_code=403,
        detail="Public feedback stats disabled to prevent user content exposure. Use admin-gated GET /api/v2/admin/metrics.",
    )
