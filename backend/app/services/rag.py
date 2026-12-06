"""Legacy RAG helper module updated with F01/F02/F03/F09 fixes.

Canonical V2 serving uses `app.rag.orchestrator.RagOrchestrator`.
"""
from __future__ import annotations

from typing import Optional

from app.config import settings
from app.core.contracts import AnswerStatus
from app.services.cache import get_cached_answer, set_cached_answer
from app.services.embedding import embed_query
from app.services.llm import generate_text
from app.services.retrieval import search_vector_db
from app.utils.logger import app_logger

_CNPM_KEYWORDS = [
    "cnpm", "khoa phần mềm", "software engineering", "kỹ thuật phần mềm",
    "công nghệ phần mềm", "khoa se", "se.uit.edu.vn", "bhtcnpm",
]

_UIT_KEYWORDS = [
    "uit", "đại học công nghệ thông tin", "trường", "university",
    "tuyển sinh", "học phí", "campus", "cơ sở vật chất",
    "liên kết quốc tế", "nghiên cứu khoa học", "giải thưởng",
    "hiệu trưởng", "lãnh đạo", "ban giám hiệu",
]

_REALTIME_KEYWORDS = [
    "hiện tại", "hiện nay", "bây giờ", "năm nay", "mới nhất",
    "gần đây", "current", "latest", "now",
]


def _is_realtime_query(query: str) -> bool:
    lower = (query or "").lower()
    return any(kw in lower for kw in _REALTIME_KEYWORDS)


def detect_scope(query: str) -> str:
    """Detect scope without ambiguous bare 'se ' false positives."""
    query_lower = (query or "").lower()
    cnpm_score = sum(1 for kw in _CNPM_KEYWORDS if kw in query_lower)
    uit_score = sum(1 for kw in _UIT_KEYWORDS if kw in query_lower)
    return "cnpm" if cnpm_score > uit_score else "uit"


def generate_answer(
    query: str,
    current_scope: str = "auto",
    is_first_message: bool = True,
    conversation_history: Optional[list] = None,
    api_key: str = "",
) -> dict:
    """Fixed legacy wrapper: bypasses cache on BOTH read & write when history/BYOK/realtime."""
    scope = detect_scope(query) if current_scope == "auto" else current_scope
    has_history = bool(conversation_history)
    is_byok = bool(api_key)
    is_realtime = _is_realtime_query(query)

    # F01 FIX: Check cache ONLY when eligible (no history, no BYOK, not realtime)
    if not has_history and not is_byok and not is_realtime:
        cached_data = get_cached_answer(
            query,
            scope,
            is_first_message=is_first_message,
            has_history=False,
            is_byok=False,
            live_used=False,
        )
        if cached_data:
            return cached_data

    context = ""
    sources = []
    found_relevant = False
    try:
        query_vector = embed_query(query, api_key=api_key)
        context, sources, found_relevant = search_vector_db(query_vector, scope)
    except Exception as exc:
        app_logger.warning("Legacy retrieval error: %s", type(exc).__name__)
        found_relevant = False

    # F09 FIX: Live web search is strictly OFF by default; never silently scrape
    used_web = False

    llm_result = generate_text(
        query=query,
        context=context,
        scope=scope,
        is_first_message=is_first_message,
        conversation_history=conversation_history,
        used_web=used_web,
        api_key=api_key,
    )

    answer_text = llm_result["answer"]
    status = AnswerStatus.ANSWERED if found_relevant else AnswerStatus.INSUFFICIENT_EVIDENCE
    if not found_relevant:
        sources = []

    result = {
        "answer": answer_text,
        "suggestions": llm_result.get("suggestions", []),
        "sources": sources,
        "scope": scope,
        "used_web": used_web,
        "status": status.value,
    }

    if not has_history and not is_byok and not is_realtime and status == AnswerStatus.ANSWERED:
        set_cached_answer(
            query,
            scope,
            is_first_message,
            result,
            status=status,
            has_history=False,
            is_byok=False,
            live_used=False,
        )

    return result
