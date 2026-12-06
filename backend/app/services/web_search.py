"""Hardened web_search wrapper (fixes F09: disabled by default, exact host allowlist, zero scraping)."""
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
    """Live web fallback is strictly OFF by default until verified safe egress connector is configured."""
    if not settings.WEB_SEARCH_ENABLED:
        return "", []
    # Even if toggled on without a verified connection-pinned transport, refuse unsafe scraping.
    return "", []
