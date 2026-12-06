"""Cache service compatibility wrapper delegating to VersionedAnswerCache (fixes F01, F02, F13).

No import-time Redis connection or ping. Redis is attached only during explicit app lifecycle init.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from app.config import settings
from app.core.contracts import AnswerStatus, PrivacyClass
from app.storage.cache import CacheKeyInputs, VersionedAnswerCache
from app.utils.logger import app_logger

redis_client: Any = None

answer_cache = VersionedAnswerCache(
    max_entries=settings.CACHE_MAX_ENTRIES,
    default_ttl_seconds=settings.CACHE_TTL,
)


def init_redis_client() -> Any:
    """Explicit lifecycle Redis initialization (never called at import time)."""
    global redis_client
    if not settings.REDIS_URL:
        redis_client = None
        answer_cache.set_redis_client(None)
        return None
    try:
        import redis

        client = redis.Redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        client.ping()
        redis_client = client
        answer_cache.set_redis_client(client)
        app_logger.info("Redis cache initialized during lifecycle.")
    except Exception as exc:
        app_logger.warning("Redis cache unavailable during lifecycle (%s); using bounded RAM LRU.", type(exc).__name__)
        redis_client = None
        answer_cache.set_redis_client(None)
    return redis_client


def close_redis_client() -> None:
    global redis_client
    if redis_client is not None:
        try:
            redis_client.close()
        except Exception:
            pass
    redis_client = None
    answer_cache.set_redis_client(None)


def _build_legacy_key_inputs(
    query: str,
    scope: str,
    is_first_message: bool = True,
    *,
    as_of_date: str = "unspecified",
    corpus_version: str = "legacy_v1",
    retrieval_config_hash: str = "v2_default",
    generator_config_hash: str = "v2_default",
    policy_version: str = "v2.0",
    mode: str = "normal",
    privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS,
) -> CacheKeyInputs:
    scope_eff = ("uit", "cnpm") if scope == "auto" else (scope,)
    return CacheKeyInputs(
        query=query,
        scope_requested=scope,
        scope_effective=scope_eff,
        as_of_date=as_of_date,
        mode=mode,
        corpus_version=corpus_version,
        retrieval_config_hash=retrieval_config_hash,
        generator_config_hash=generator_config_hash,
        policy_version=policy_version,
        privacy_class=privacy_class,
        is_first_message=is_first_message,
    )


def get_cached_answer(
    query: str,
    scope: str,
    is_first_message: bool = True,
    *,
    has_history: bool = False,
    is_byok: bool = False,
    live_used: bool = False,
    as_of_date: str = "unspecified",
    corpus_version: str = "legacy_v1",
    retrieval_config_hash: str = "v2_default",
    generator_config_hash: str = "v2_default",
    policy_version: str = "v2.0",
    mode: str = "normal",
) -> Optional[Dict[str, Any]]:
    inputs = _build_legacy_key_inputs(
        query,
        scope,
        is_first_message,
        as_of_date=as_of_date,
        corpus_version=corpus_version,
        retrieval_config_hash=retrieval_config_hash,
        generator_config_hash=generator_config_hash,
        policy_version=policy_version,
        mode=mode,
    )
    return answer_cache.get(
        inputs,
        has_history=has_history,
        is_byok=is_byok,
        live_used=live_used,
    )


def set_cached_answer(
    query: str,
    scope: str,
    is_first_message: bool,
    result_data: Dict[str, Any],
    *,
    status: AnswerStatus = AnswerStatus.ANSWERED,
    has_history: bool = False,
    is_byok: bool = False,
    live_used: bool = False,
    has_warnings: bool = False,
    as_of_date: str = "unspecified",
    corpus_version: str = "legacy_v1",
    retrieval_config_hash: str = "v2_default",
    generator_config_hash: str = "v2_default",
    policy_version: str = "v2.0",
    mode: str = "normal",
    ttl_seconds: Optional[float] = None,
) -> bool:
    if not result_data or not str(result_data.get("answer", "")).strip():
        return False
    inputs = _build_legacy_key_inputs(
        query,
        scope,
        is_first_message,
        as_of_date=as_of_date,
        corpus_version=corpus_version,
        retrieval_config_hash=retrieval_config_hash,
        generator_config_hash=generator_config_hash,
        policy_version=policy_version,
        mode=mode,
    )
    return answer_cache.set(
        inputs,
        result_data,
        status=status,
        has_history=has_history,
        is_byok=is_byok,
        live_used=live_used,
        has_warnings=has_warnings,
        ttl_seconds=ttl_seconds,
    )
