"""Hardened legacy /api/v1/session routes (fixes F11: disables unauthenticated debug GET, protects DELETE)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from app.api.v2 import _get_orchestrator, _raise_http_for_rag_error, extract_owner_token
from app.config import settings
from app.core.errors import RagError

router = APIRouter()


@router.delete("/session/{session_id}", status_code=204)
async def clear_chat_session_v1(session_id: str, request: Request):
    """Owner-authenticated session deletion (compatibility MUST NOT bypass auth)."""
    orch = _get_orchestrator(request)
    token = extract_owner_token(request)
    try:
        orch.session_store.delete_session(session_id, token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)
    return Response(status_code=204)


@router.get("/session/{session_id}")
async def get_session_history_v1(session_id: str, request: Request):
    """Legacy unauthenticated debug GET route is disabled by default (fixes F11)."""
    if not settings.ENABLE_LEGACY_DEBUG_ROUTES:
        raise HTTPException(
            status_code=410,
            detail="Legacy debug session endpoint is disabled. Use owner-authenticated GET /api/v2/sessions/{id}.",
        )
    orch = _get_orchestrator(request)
    token = extract_owner_token(request)
    try:
        return orch.session_store.get_history(session_id, token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)
