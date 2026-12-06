"""Secure compatibility adapter for legacy /api/v1/chat and /api/v1/chat/stream (fixes F07, F08).

Delegates to V2 RagOrchestrator — zero blocking sync calls, zero artificial sleeps, zero fake typing.
"""
from __future__ import annotations

import json
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.v2 import _get_orchestrator, _get_rate_limiter, _raise_http_for_rag_error, extract_owner_token
from app.core.contracts import ScopeValue, normalize_nfc
from app.core.errors import RagError

router = APIRouter()


class LegacyChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1000)
    scope: Optional[str] = "auto"
    is_first_message: bool = True
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        norm = normalize_nfc(v).strip()
        if not norm:
            raise ValueError("message must not be blank")
        return norm

    @field_validator("scope")
    @classmethod
    def validate_scope(cls, v: Optional[str]) -> str:
        val = v or "auto"
        if val not in {"auto", "uit", "cnpm"}:
            raise ValueError("scope must be one of: auto, uit, cnpm")
        return val


class LegacyChatResponse(BaseModel):
    message_id: str
    answer: str
    sources: List[dict]
    suggestions: List[str]
    detected_scope: str
    status: str
    provider_mode: str


@router.post("/chat", response_model=LegacyChatResponse)
async def chat_v1_compat(body: LegacyChatRequest, request: Request):
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    owner_token = extract_owner_token(request)
    is_byok = bool(request.headers.get("X-API-Key", "").strip())

    try:
        limiter.check(getattr(request.client, "host", None))
        # Only bind session if caller actually presents an owner credential (never trust arbitrary UUIDs)
        sid = body.session_id if (body.session_id and owner_token) else None
        env = await orch.handle_chat(
            message=body.message,
            scope=ScopeValue(body.scope or "auto"),
            session_id=sid,
            owner_token=owner_token if sid else None,
            is_byok=is_byok,
        )
    except RagError as exc:
        _raise_http_for_rag_error(exc)

    sources = [
        {
            "url": c.source_url,
            "title": c.title,
            "source_type": c.source_kind.value,
            "evidence_id": c.evidence_id,
            "quote": c.quote,
        }
        for c in env.citations
    ]
    return LegacyChatResponse(
        message_id=env.turn_id,
        answer=env.answer,
        sources=sources,
        suggestions=env.suggestions,
        detected_scope=env.scope[0] if env.scope else "uit",
        status=env.status.value,
        provider_mode=env.provider.mode,
    )


@router.post("/chat/stream")
async def chat_stream_v1_compat(body: LegacyChatRequest, request: Request):
    limiter = _get_rate_limiter(request)
    orch = _get_orchestrator(request)
    owner_token = extract_owner_token(request)
    is_byok = bool(request.headers.get("X-API-Key", "").strip())

    try:
        limiter.check(getattr(request.client, "host", None))
        sid = body.session_id if (body.session_id and owner_token) else None
        if sid:
            orch.session_store.get_history(sid, owner_token)
    except RagError as exc:
        _raise_http_for_rag_error(exc)

    async def gen():
        async for ev_type, payload in orch.stream_chat(
            message=body.message,
            scope=ScopeValue(body.scope or "auto"),
            session_id=sid,
            owner_token=owner_token if sid else None,
            is_byok=is_byok,
            is_disconnected=request.is_disconnected,
        ):
            if ev_type == "stage":
                yield f"data: {json.dumps({'type': 'stage', 'stage': payload.get('stage'), 'status': payload.get('status')}, ensure_ascii=False)}\n\n"
            elif ev_type == "unit":
                yield f"data: {json.dumps({'type': 'unit', 'unit_id': payload.get('unit_id'), 'text': payload.get('text'), 'citation_ids': payload.get('citation_ids', [])}, ensure_ascii=False)}\n\n"
            elif ev_type == "done":
                resp = payload["response"]
                yield f"data: {json.dumps({'type': 'done', 'message_id': resp['turn_id'], 'answer': resp['answer'], 'status': resp['status'], 'citations': resp['citations'], 'suggestions': resp['suggestions'], 'detected_scope': (resp['scope'][0] if resp['scope'] else 'uit'), 'provider': resp['provider']}, ensure_ascii=False)}\n\n"
                return
            elif ev_type in {"error", "cancelled"}:
                yield f"data: {json.dumps({'type': ev_type, 'message': payload.get('message', 'Error')}, ensure_ascii=False)}\n\n"
                return

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
