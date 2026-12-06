"""Hardened web_search facade (exact HTTPS host allowlist; canonical async engine in app.rag.web_search)."""
from __future__ import annotations

from typing import List, Tuple

from app.config import settings
from app.core.errors import UnsafeEgressError
from app.ingestion.safe_fetch import DEFAULT_ALLOWED_HOSTS, normalize_and_validate_url


def _is_trusted_url(url: str) -> bool:
    """Exact HTTPS host allowlist check (no substring bypass, no userinfo, no non-HTTPS)."""
    try:
        normalize_and_validate_url(url, DEFAULT_ALLOWED_HOSTS)
        return True
    except UnsafeEgressError:
        return False


def search_uit_web(query: str, scope: str = "uit") -> Tuple[str, List[dict]]:
    """Legacy synchronous stub kept safe; live SSRF-pinned async search runs via LiveUitWebSearcher."""
    if not settings.WEB_SEARCH_ENABLED:
        return "", []
    return "", []
