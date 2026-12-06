"""Versioned, TTL-enforced, LRU-bounded Answer Cache and Role-Separated Embedding Cache.

Fixes F01, F02, F04:
- Strict bypass on BOTH read and write for history, BYOK, private, live, or non-answered states.
- Canonical SHA-256 keys incorporating query (NFC, case-preserving), scope, as_of_date,
  mode, corpus_version, retrieval_config_hash, generator_config_hash, policy_version,
  privacy_class, and is_first_message.
- Injectable monotonic clock for deterministic TTL testing in RAM and optional Redis.
- Singleflight deduplication for concurrent identical public stateless queries.
- No import-time network I/O.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

import numpy as np

from app.core.contracts import (
    AnswerStatus,
    EmbeddingFingerprint,
    PrivacyClass,
    normalize_nfc,
    sha256_canonical,
)


@dataclass(frozen=True)
class CacheKeyInputs:
    query: str
    scope_requested: str
    scope_effective: Tuple[str, ...]
    as_of_date: str
    mode: str
    corpus_version: str
    retrieval_config_hash: str
    generator_config_hash: str
    policy_version: str
    privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS
    is_first_message: bool = True
    locale: str = "vi-VN"

    def to_cache_key(self) -> str:
        # Preserve exact case for course codes (SE114 != se114), normalize NFC & collapse spaces.
        norm_query = " ".join(normalize_nfc(self.query).strip().split())
        payload = {
            "schema": "answer_cache_v2",
            "query": norm_query,
            "scope_requested": self.scope_requested,
            "scope_effective": list(self.scope_effective),
            "as_of_date": self.as_of_date,
            "mode": self.mode,
            "corpus_version": self.corpus_version,
            "retrieval_config_hash": self.retrieval_config_hash,
            "generator_config_hash": self.generator_config_hash,
            "policy_version": self.policy_version,
            "privacy_class": self.privacy_class.value,
            "is_first_message": bool(self.is_first_message),
            "locale": self.locale,
        }
        return f"uit_rag:v2:ans:{sha256_canonical(payload)}"


def is_cache_eligible(
    *,
    has_history: bool,
    privacy_class: PrivacyClass,
    is_byok: bool,
    live_used: bool,
    status: Optional[AnswerStatus] = None,
    has_warnings: bool = False,
) -> bool:
    """P0 policy: cache ONLY public stateless verified answers."""
    if has_history:
        return False
    if privacy_class != PrivacyClass.PUBLIC_STATELESS:
        return False
    if is_byok:
        return False
    if live_used:
        return False
    if status is not None and status != AnswerStatus.ANSWERED:
        return False
    if has_warnings:
        return False
    return True


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float
    corpus_version: str


class VersionedAnswerCache:
    """Bounded LRU + monotonic TTL cache with optional Redis backing and singleflight."""

    def __init__(
        self,
        *,
        max_entries: int = 500,
        default_ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
        redis_client: Any = None,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._default_ttl = max(1.0, float(default_ttl_seconds))
        self._clock = clock
        self._redis = redis_client
        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._inflight: Dict[str, asyncio.Future] = {}
        self.metrics: Dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "bypasses": 0,
            "sets": 0,
            "evictions": 0,
            "expirations": 0,
            "redis_errors": 0,
        }

    @property
    def backend_name(self) -> str:
        return "redis+ram_fallback" if self._redis is not None else "ram_lru"

    def set_redis_client(self, client: Any) -> None:
        self._redis = client

    def _evict_expired(self, now: float) -> None:
        expired_keys = [k for k, entry in self._store.items() if now >= entry.expires_at]
        for k in expired_keys:
            self._store.pop(k, None)
            self.metrics["expirations"] += 1

    def get(
        self,
        key_inputs: CacheKeyInputs,
        *,
        has_history: bool = False,
        is_byok: bool = False,
        live_used: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not is_cache_eligible(
            has_history=has_history,
            privacy_class=key_inputs.privacy_class,
            is_byok=is_byok,
            live_used=live_used,
        ):
            self.metrics["bypasses"] += 1
            return None

        key = key_inputs.to_cache_key()
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw:
                    parsed = json.loads(raw)
                    if parsed.get("corpus_version") == key_inputs.corpus_version:
                        self.metrics["hits"] += 1
                        return dict(parsed["payload"])
            except Exception:
                self.metrics["redis_errors"] += 1

        now = self._clock()
        entry = self._store.get(key)
        if entry is None:
            self.metrics["misses"] += 1
            return None
        if now >= entry.expires_at or entry.corpus_version != key_inputs.corpus_version:
            self._store.pop(key, None)
            self.metrics["expirations"] += 1
            self.metrics["misses"] += 1
            return None

        self._store.move_to_end(key)
        self.metrics["hits"] += 1
        return json.loads(json.dumps(entry.value, ensure_ascii=False))

    def set(
        self,
        key_inputs: CacheKeyInputs,
        payload: Dict[str, Any],
        *,
        status: AnswerStatus,
        has_history: bool = False,
        is_byok: bool = False,
        live_used: bool = False,
        has_warnings: bool = False,
        ttl_seconds: Optional[float] = None,
    ) -> bool:
        if not payload or not is_cache_eligible(
            has_history=has_history,
            privacy_class=key_inputs.privacy_class,
            is_byok=is_byok,
            live_used=live_used,
            status=status,
            has_warnings=has_warnings,
        ):
            self.metrics["bypasses"] += 1
            return False

        ttl = min(self._default_ttl, float(ttl_seconds)) if ttl_seconds is not None else self._default_ttl
        if ttl <= 0:
            self.metrics["bypasses"] += 1
            return False

        key = key_inputs.to_cache_key()
        safe_copy = json.loads(json.dumps(payload, ensure_ascii=False))

        if self._redis is not None:
            try:
                wrapped = {
                    "corpus_version": key_inputs.corpus_version,
                    "payload": safe_copy,
                }
                self._redis.set(key, json.dumps(wrapped, ensure_ascii=False), ex=int(max(1, ttl)))
                self.metrics["sets"] += 1
                return True
            except Exception:
                self.metrics["redis_errors"] += 1

        now = self._clock()
        self._evict_expired(now)
        if key in self._store:
            self._store.move_to_end(key)
        else:
            while len(self._store) >= self._max_entries:
                self._store.popitem(last=False)
                self.metrics["evictions"] += 1

        self._store[key] = _CacheEntry(
            value=safe_copy,
            expires_at=now + ttl,
            corpus_version=key_inputs.corpus_version,
        )
        self.metrics["sets"] += 1
        return True

    async def get_or_compute_singleflight(
        self,
        key_inputs: CacheKeyInputs,
        compute_fn: Callable[[], Awaitable[Tuple[Dict[str, Any], AnswerStatus, bool]]],
        *,
        has_history: bool = False,
        is_byok: bool = False,
        live_used: bool = False,
        wait_timeout: float = 15.0,
    ) -> Tuple[Dict[str, Any], str]:
        """Deduplicate concurrent identical eligible public queries without poisoning on failure."""
        if not is_cache_eligible(
            has_history=has_history,
            privacy_class=key_inputs.privacy_class,
            is_byok=is_byok,
            live_used=live_used,
        ):
            self.metrics["bypasses"] += 1
            result, _, _ = await compute_fn()
            return result, "bypass"

        cached = self.get(key_inputs, has_history=False, is_byok=False, live_used=False)
        if cached is not None:
            return cached, "hit"

        key = key_inputs.to_cache_key()
        existing = self._inflight.get(key)
        if existing is not None:
            res = await asyncio.wait_for(asyncio.shield(existing), timeout=wait_timeout)
            return json.loads(json.dumps(res, ensure_ascii=False)), "hit"

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._inflight[key] = fut
        try:
            payload, status, has_warnings = await compute_fn()
            self.set(
                key_inputs,
                payload,
                status=status,
                has_history=False,
                is_byok=False,
                live_used=False,
                has_warnings=has_warnings,
            )
            if not fut.done():
                fut.set_result(payload)
            return payload, "miss"
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            if self._inflight.get(key) is fut:
                self._inflight.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def size(self) -> int:
        self._evict_expired(self._clock())
        return len(self._store)


class EmbeddingCache:
    """Role-separated, fingerprint-versioned, bounded LRU+TTL embedding cache."""

    def __init__(
        self,
        *,
        max_entries: int = 2048,
        ttl_seconds: float = 86400.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max(1, int(max_entries))
        self._ttl = max(1.0, float(ttl_seconds))
        self._clock = clock
        self._store: OrderedDict[str, Tuple[np.ndarray, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        text: str,
        role: str,
        fingerprint: EmbeddingFingerprint,
        privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS,
    ) -> str:
        payload = {
            "schema": "embed_cache_v2",
            "text_nfc": normalize_nfc(text),
            "role": role,
            "fingerprint": fingerprint.model_dump(mode="json"),
            "privacy_class": privacy_class.value,
        }
        return sha256_canonical(payload)

    def get(
        self,
        text: str,
        role: str,
        fingerprint: EmbeddingFingerprint,
        privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS,
    ) -> Optional[np.ndarray]:
        if privacy_class == PrivacyClass.SENSITIVE:
            return None
        key = self.make_key(text, role, fingerprint, privacy_class)
        now = self._clock()
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        vec, expires_at = entry
        if now >= expires_at or vec.shape != (fingerprint.dim,):
            self._store.pop(key, None)
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return vec.copy()

    def set(
        self,
        text: str,
        role: str,
        fingerprint: EmbeddingFingerprint,
        vector: np.ndarray,
        privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS,
    ) -> None:
        if privacy_class == PrivacyClass.SENSITIVE:
            return
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (fingerprint.dim,) or not np.isfinite(arr).all():
            raise ValueError("Refusing to cache invalid or non-finite embedding vector.")
        key = self.make_key(text, role, fingerprint, privacy_class)
        now = self._clock()
        if key in self._store:
            self._store.move_to_end(key)
        else:
            while len(self._store) >= self._max_entries:
                self._store.popitem(last=False)
        self._store[key] = (arr.copy(), now + self._ttl)

    def clear(self) -> None:
        self._store.clear()
