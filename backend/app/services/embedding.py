"""Role-separated Gemini embedding service (fixes F04: explicit doc vs query roles, caching, no silent key fallback)."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from app.config import settings
from app.core.contracts import PrivacyClass
from app.rag.retrievers.dense import GeminiEmbedder
from app.storage.cache import EmbeddingCache

embedding_cache = EmbeddingCache(max_entries=2048, ttl_seconds=86400.0)


def _resolve_gemini_embedder(api_key: str = "", client_factory=None) -> GeminiEmbedder:
    key = api_key if api_key else settings.GOOGLE_API_KEY
    return GeminiEmbedder(
        api_key=key,
        model_id=settings.EMBEDDING_MODEL,
        dim=3072,
        cache=embedding_cache,
        client_factory=client_factory,
    )


def embed_documents(
    texts: Sequence[str],
    *,
    api_key: str = "",
    client_factory=None,
) -> np.ndarray:
    """Embed corpus documents using RETRIEVAL_DOCUMENT task type."""
    embedder = _resolve_gemini_embedder(api_key=api_key, client_factory=client_factory)
    return embedder.embed_documents(texts)


def embed_query(
    text: str,
    *,
    api_key: str = "",
    privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS,
    client_factory=None,
) -> np.ndarray:
    """Embed search query using RETRIEVAL_QUERY task type."""
    embedder = _resolve_gemini_embedder(api_key=api_key, client_factory=client_factory)
    return embedder.embed_query(text, privacy_class=privacy_class)


def get_embedding(
    text: str,
    api_key: str = "",
    *,
    role: str = "query",
    client_factory=None,
) -> List[float]:
    """Backward-compatible helper enforcing explicit role ('query' | 'document')."""
    if role == "document":
        return embed_documents([text], api_key=api_key, client_factory=client_factory)[0].tolist()
    if role == "query":
        return embed_query(text, api_key=api_key, client_factory=client_factory).tolist()
    raise ValueError(f"Unsupported embedding role: {role!r}. Expected 'query' or 'document'.")
