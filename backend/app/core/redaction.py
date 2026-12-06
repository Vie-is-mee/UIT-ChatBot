"""Redaction and structured trace logging utilities (no raw secrets/PII/queries by default)."""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, Optional

_SECRET_PATTERNS = [
    (re.compile(r"\bsk-or-v1-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"\bsk-or-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_OPENROUTER_KEY]"),
    (re.compile(r"\bgsk_[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_\-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.=]{12,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(x-api-key|x-owner-token|x-admin-token|uit_rag_owner_token|authorization)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b0\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{8}\b"), "[REDACTED_ID]"),
]

_FORBIDDEN_LOG_KEYS = frozenset({
    "query",
    "raw_query",
    "message",
    "answer",
    "raw_answer",
    "user_note",
    "note",
    "api_key",
    "openrouter_api_key",
    "google_api_key",
    "groq_api_key",
    "owner_token",
    "admin_token",
    "authorization",
    "cookie",
    "client_ip",
    "ip",
    "password",
    "secret",
})


def redact_text(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_log_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    """Strip disallowed sensitive keys and redact any string values."""
    clean: Dict[str, Any] = {}
    for k, v in fields.items():
        if k.lower() in _FORBIDDEN_LOG_KEYS:
            continue
        if isinstance(v, str):
            clean[k] = redact_text(v)[:256]
        elif isinstance(v, (int, float, bool)) or v is None:
            clean[k] = v
        elif isinstance(v, list):
            clean[k] = [redact_text(str(item))[:128] for item in v[:20]]
        elif isinstance(v, dict):
            clean[k] = sanitize_log_fields(v)
        else:
            clean[k] = redact_text(str(v))[:128]
    return clean


def emit_trace_event(
    logger: logging.Logger,
    *,
    trace_id: str,
    request_id: str,
    stage: str,
    event: str,
    status: str = "ok",
    elapsed_ms: Optional[float] = None,
    error_code: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "trace_id": trace_id,
        "request_id": request_id,
        "stage": stage,
        "event": event,
        "status": status,
    }
    if elapsed_ms is not None:
        payload["elapsed_ms"] = round(float(elapsed_ms), 2)
    if error_code:
        payload["error_code"] = error_code
    if extra:
        payload.update(sanitize_log_fields(extra))
    logger.info(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return payload
