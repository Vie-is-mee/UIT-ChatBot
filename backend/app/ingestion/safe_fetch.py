"""SSRF-hardened outbound HTTP fetcher (fixes F09).

Security controls (OWASP SSRF Prevention):
- Disabled by default (`enabled=False`) unless explicitly enabled and verified.
- HTTPS-only on port 443 (optional test loopback override only when explicitly configured).
- Exact FQDN host allowlist after URL parsing & IDNA normalization (NEVER substring matching).
- Rejects userinfo (`user:pass@host`), fragments stripped, non-HTTPS schemes rejected.
- Resolves DNS and rejects ALL private, loopback, link-local, multicast, reserved, unspecified,
  CGNAT (100.64.0.0/10), and IPv4-mapped IPv6 (`::ffff:127.0.0.1`) addresses.
- Disables automatic redirects; manually re-validates every hop up to `max_redirects` (default 3).
- Connection-time IP pinning via injected transport (prevents DNS rebinding).
- Request-wide monotonic deadline (`RequestBudget`), max bytes (2 MiB), allowed MIME types.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

from app.core.budgets import RequestBudget
from app.core.errors import BudgetExceededError, UnsafeEgressError

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_ALLOWED_MIME_PREFIXES = ("text/html", "text/plain", "application/xhtml+xml")

DEFAULT_ALLOWED_HOSTS: FrozenSet[str] = frozenset({
    "www.uit.edu.vn",
    "uit.edu.vn",
    "tuyensinh.uit.edu.vn",
    "daa.uit.edu.vn",
    "se.uit.edu.vn",
    "ctsv.uit.edu.vn",
    "oep.uit.edu.vn",
    "student.uit.edu.vn",
})


@dataclass(frozen=True)
class RawHttpResponse:
    status_code: int
    headers: Dict[str, str]
    body: bytes
    final_url: str


ResolverFn = Callable[[str], Sequence[str]]
TransportFn = Callable[[str, str, str, float, int], RawHttpResponse]
# TransportFn(url, pinned_ip, host_header, timeout_seconds, max_bytes) -> RawHttpResponse


def normalize_and_validate_url(
    url: str,
    allowed_hosts: FrozenSet[str],
    *,
    allow_http_for_test: bool = False,
) -> Tuple[str, str, int]:
    """Validate scheme, absence of userinfo, port, and exact allowlisted IDNA hostname."""
    if not url or not isinstance(url, str):
        raise UnsafeEgressError("Empty or non-string URL rejected.")
    raw = url.strip()
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise UnsafeEgressError("Control character in URL rejected.")

    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    allowed_schemes = {"https", "http"} if allow_http_for_test else {"https"}
    if scheme not in allowed_schemes:
        raise UnsafeEgressError(f"Disallowed URL scheme: {scheme!r}")

    if parsed.username is not None or parsed.password is not None:
        raise UnsafeEgressError("URL userinfo credentials are forbidden.")

    if not parsed.hostname:
        raise UnsafeEgressError("URL missing hostname.")

    port = parsed.port
    if not allow_http_for_test and port not in (None, 443):
        raise UnsafeEgressError(f"Disallowed port for HTTPS egress: {port}")

    try:
        host_ascii = parsed.hostname.strip(".").encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise UnsafeEgressError("Invalid IDNA hostname.") from exc

    if host_ascii not in allowed_hosts:
        raise UnsafeEgressError(f"Host not in exact allowlist: {host_ascii}")

    # Strip fragment cleanly
    clean_url = parsed._replace(fragment="").geturl()
    return clean_url, host_ascii, port or (443 if scheme == "https" else 80)


def is_public_ip(ip_str: str) -> bool:
    """Strictly verify an IPv4/IPv6 address is globally routable public space."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False

    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return False

    return bool(ip.is_global)


def resolve_and_validate_ips(
    host: str,
    resolver: Optional[ResolverFn] = None,
    *,
    allow_loopback_for_test: bool = False,
) -> List[str]:
    if resolver is not None:
        ips = list(resolver(host))
    else:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        ips = sorted({info[4][0] for info in infos})

    if not ips:
        raise UnsafeEgressError(f"DNS resolution returned no addresses for {host}")

    validated: List[str] = []
    for ip_str in ips:
        if allow_loopback_for_test:
            try:
                parsed = ipaddress.ip_address(ip_str)
                if parsed.is_loopback:
                    validated.append(ip_str)
                    continue
            except ValueError:
                pass
        if not is_public_ip(ip_str):
            raise UnsafeEgressError(f"Blocked non-public resolved IP for host {host}.")
        validated.append(ip_str)
    return validated


class SafeHttpFetcher:
    """Safe outbound HTTP connector with hop-by-hop redirect, IP pinning, size & budget limits."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        allowed_hosts: FrozenSet[str] = DEFAULT_ALLOWED_HOSTS,
        max_redirects: int = 3,
        max_bytes: int = 2 * 1024 * 1024,
        per_hop_timeout: float = 8.0,
        resolver: Optional[ResolverFn] = None,
        transport: Optional[TransportFn] = None,
        allow_test_http_loopback: bool = False,
    ) -> None:
        self.enabled = bool(enabled)
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.max_redirects = max(0, int(max_redirects))
        self.max_bytes = max(1024, int(max_bytes))
        self.per_hop_timeout = max(0.2, float(per_hop_timeout))
        self._resolver = resolver
        self._transport = transport
        self._allow_test_http_loopback = bool(allow_test_http_loopback)

    def fetch(self, url: str, *, budget: Optional[RequestBudget] = None) -> RawHttpResponse:
        if not self.enabled:
            raise UnsafeEgressError("Live web fetch is disabled by policy.")

        current_url = url
        for hop in range(self.max_redirects + 1):
            if budget is not None:
                budget.check_active()
                timeout = budget.substage_timeout(self.per_hop_timeout, reserve_finalization=False)
            else:
                timeout = self.per_hop_timeout

            clean_url, host, _port = normalize_and_validate_url(
                current_url,
                self.allowed_hosts,
                allow_http_for_test=self._allow_test_http_loopback,
            )
            ips = resolve_and_validate_ips(
                host,
                resolver=self._resolver,
                allow_loopback_for_test=self._allow_test_http_loopback,
            )
            pinned_ip = ips[0]

            if self._transport is None:
                raise UnsafeEgressError(
                    "No verified connection-pinned outbound transport configured; live egress blocked."
                )

            resp = self._transport(clean_url, pinned_ip, host, timeout, self.max_bytes)

            if resp.status_code in {301, 302, 303, 307, 308}:
                if hop >= self.max_redirects:
                    raise UnsafeEgressError("Maximum redirect hop count exceeded.")
                location = None
                for k, v in resp.headers.items():
                    if k.lower() == "location":
                        location = v.strip()
                        break
                if not location:
                    raise UnsafeEgressError("Redirect missing Location header.")
                current_url = urljoin(clean_url, location)
                continue

            if resp.status_code in {401, 403, 429}:
                raise UnsafeEgressError(f"Upstream denied or rate-limited fetch: HTTP {resp.status_code}")

            if resp.status_code < 200 or resp.status_code >= 300:
                raise UnsafeEgressError(f"Unexpected upstream HTTP status: {resp.status_code}")

            if len(resp.body) > self.max_bytes:
                raise UnsafeEgressError(f"Response exceeds max_bytes limit ({self.max_bytes}).")

            content_type = ""
            for k, v in resp.headers.items():
                if k.lower() == "content-type":
                    content_type = v.lower().split(";")[0].strip()
                    break
            if content_type and not any(content_type.startswith(p) for p in _ALLOWED_MIME_PREFIXES):
                raise UnsafeEgressError(f"Disallowed Content-Type: {content_type!r}")

            return resp

        raise BudgetExceededError("Fetch loop terminated without response.")
