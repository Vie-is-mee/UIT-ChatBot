"""Owner authentication credentials and privacy-safe IP hashing."""
from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Optional


def generate_owner_token() -> str:
    """Generate >=192-bit URL-safe opaque owner credential."""
    return secrets.token_urlsafe(32)


def generate_opaque_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def hash_secret(token: str) -> str:
    """SHA-256 hex digest of an opaque credential for storage at rest."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_secret(presented_token: Optional[str], stored_hash: str) -> bool:
    """Constant-time verification of presented token against stored SHA-256 digest."""
    if not presented_token or not stored_hash:
        return False
    computed = hash_secret(presented_token)
    return hmac.compare_digest(computed, stored_hash)


class RotatingIPHasher:
    """Hashes client IPs with a per-process ephemeral salt for bounded rate limiting."""

    def __init__(self, salt: Optional[bytes] = None) -> None:
        self._salt = salt if salt is not None else secrets.token_bytes(32)

    def hash_ip(self, ip: Optional[str]) -> str:
        raw = (ip or "unknown").strip().encode("utf-8")
        return hmac.new(self._salt, raw, hashlib.sha256).hexdigest()[:24]
