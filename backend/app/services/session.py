"""Legacy session wrapper fixed to enforce MAX_HISTORY_TURNS and bounded TTL storage.

Canonical V2 session management uses `app.storage.session.SessionStore` with server-issued
owner tokens, atomic leases, and CAS revisions.
"""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from typing import Dict, List, Tuple

from app.config import settings
from app.utils.sanitize import is_error_response

SESSION_TTL = settings.SESSION_TTL_SECONDS
_mem_store: OrderedDict[str, Tuple[List[dict], float]] = OrderedDict()


def new_session_id() -> str:
    return str(uuid.uuid4())


def get_history(session_id: str) -> List[dict]:
    now = time.monotonic()
    entry = _mem_store.get(session_id)
    if entry is None:
        return []
    turns, expires_at = entry
    if now >= expires_at:
        _mem_store.pop(session_id, None)
        return []
    _mem_store.move_to_end(session_id)
    return [dict(t) for t in turns[-settings.MAX_HISTORY_TURNS :]]


def append_turn(session_id: str, question: str, answer: str, scope: str) -> None:
    if is_error_response(answer):
        return
    now = time.monotonic()
    turns = get_history(session_id)
    turns.append({"question": question, "answer": answer, "scope": scope})
    turns = turns[-settings.MAX_HISTORY_TURNS :]
    while len(_mem_store) >= settings.SESSION_MAX_ENTRIES:
        _mem_store.popitem(last=False)
    _mem_store[session_id] = (turns, now + SESSION_TTL)


def clear_session(session_id: str) -> None:
    _mem_store.pop(session_id, None)
