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

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
from urllib.parse import quote, urljoin, urlparse, urlunparse

from app.core.budgets import RequestBudget
from app.core.errors import BudgetExceededError, UnsafeEgressError

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_ALLOWED_MIME_PREFIXES = ("text/html", "text/plain", "application/xhtml+xml", "application/json")

DEFAULT_ALLOWED_HOSTS: FrozenSet[str] = frozenset({
    "www.uit.edu.vn",
    "uit.edu.vn",
    "tuyensinh.uit.edu.vn",
    "daa.uit.edu.vn",
    "daotao.uit.edu.vn",
    "se.uit.edu.vn",
    "cnpm.uit.edu.vn",
    "ctsv.uit.edu.vn",
    "oep.uit.edu.vn",
    "student.uit.edu.vn",
    "portal.uit.edu.vn",
})


@dataclass(frozen=True)
class RawHttpResponse:
    status_code: int
    headers: Dict[str, str]
    body: bytes
    final_url: str


ResolverFn = Callable[[str], Sequence[str]]
TransportFn = Callable[[str, str, str, float, int], RawHttpResponse]
AsyncResolverFn = Callable[[str], Awaitable[Sequence[str]]]
AsyncTransportFn = Callable[[str, str, str, float, int], Awaitable[RawHttpResponse]]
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

    # Percent-encode non-ASCII UTF-8 paths (e.g., Vietnamese URLs on se.uit.edu.vn) and strip fragment
    safe_path = quote(parsed.path or "/", safe="/:@!$&'()*+,;=-._~%")
    safe_query = quote(parsed.query, safe="=&/:@!$'()*+,;=-._~%?") if parsed.query else ""
    netloc = host_ascii if (port is None or (scheme == "https" and port == 443) or (scheme == "http" and port == 80)) else f"{host_ascii}:{port}"
    clean_url = urlunparse((scheme, netloc, safe_path, "", safe_query, ""))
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


async def resolve_and_validate_ips_async(
    host: str,
    resolver: Optional[AsyncResolverFn] = None,
    *,
    allow_loopback_for_test: bool = False,
) -> List[str]:
    if resolver is not None:
        ips = list(await resolver(host))
    else:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        # Prefer IPv4 first for broad compatibility, then IPv6, sorted deterministically
        v4 = sorted({info[4][0] for info in infos if info[0] == socket.AF_INET})
        v6 = sorted({info[4][0] for info in infos if info[0] == socket.AF_INET6})
        ips = v4 + v6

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


def _build_pinned_ip_url(clean_url: str, pinned_ip: str) -> str:
    parsed = urlparse(clean_url)
    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    port = parsed.port
    netloc = f"{ip_host}:{port}" if port else ip_host
    return urlunparse((parsed.scheme, netloc, parsed.path or "/", "", parsed.query, ""))


class AsyncSafeHttpFetcher:
    """Async SSRF-hardened fetcher with connection-time IP pinning, SNI verification, and streaming byte cap."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        allowed_hosts: FrozenSet[str] = DEFAULT_ALLOWED_HOSTS,
        max_redirects: int = 3,
        max_bytes: int = 1024 * 1024,
        per_hop_timeout: float = 3.5,
        resolver: Optional[AsyncResolverFn] = None,
        transport: Optional[AsyncTransportFn] = None,
        http_client=None,
        allow_test_http_loopback: bool = False,
        allowed_mime_prefixes: Tuple[str, ...] = ("text/html", "text/plain", "application/xhtml+xml"),
    ) -> None:
        self.enabled = bool(enabled)
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.max_redirects = max(0, int(max_redirects))
        self.max_bytes = max(1024, int(max_bytes))
        self.per_hop_timeout = max(0.2, float(per_hop_timeout))
        self._resolver = resolver
        self._transport = transport
        self._external_client = http_client
        self._owned_client = None
        self._allow_test_http_loopback = bool(allow_test_http_loopback)
        self._allowed_mime_prefixes = allowed_mime_prefixes

    def _get_client(self):
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None:
            import httpx

            self._owned_client = httpx.AsyncClient(
                follow_redirects=False,
                limits=httpx.Limits(max_keepalive_connections=12, max_connections=24, keepalive_expiry=30.0),
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; UIT-RAG-StudentResearch/2.0)",
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.6",
                },
            )
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.aclose()
            self._owned_client = None

    async def _default_pinned_transport(
        self,
        clean_url: str,
        pinned_ip: str,
        host_header: str,
        timeout_seconds: float,
        max_bytes: int,
    ) -> RawHttpResponse:
        import httpx

        client = self._get_client()
        pinned_url = _build_pinned_ip_url(clean_url, pinned_ip)
        is_https = urlparse(clean_url).scheme == "https"
        extensions: Dict[str, object] = {}
        if is_https:
            extensions["sni_hostname"] = host_header

        req = client.build_request(
            "GET",
            pinned_url,
            headers={"Host": host_header},
            extensions=extensions,
        )
        req.extensions["timeout"] = httpx.Timeout(timeout_seconds).as_dict()

        resp = await client.send(req, stream=True)
        try:
            headers = {k: v for k, v in resp.headers.items()}
            status_code = resp.status_code

            if status_code in {301, 302, 303, 307, 308}:
                return RawHttpResponse(
                    status_code=status_code,
                    headers=headers,
                    body=b"",
                    final_url=clean_url,
                )

            cl = headers.get("content-length") or headers.get("Content-Length")
            if cl:
                try:
                    if int(cl) > max_bytes:
                        raise UnsafeEgressError(f"Upstream Content-Length exceeds max_bytes ({max_bytes}).")
                except ValueError:
                    pass

            chunks: List[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise UnsafeEgressError(f"Response exceeds max_bytes limit ({max_bytes}).")
                chunks.append(chunk)

            return RawHttpResponse(
                status_code=status_code,
                headers=headers,
                body=b"".join(chunks),
                final_url=clean_url,
            )
        finally:
            await resp.aclose()

    async def fetch(self, url: str, *, budget: Optional[RequestBudget] = None) -> RawHttpResponse:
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
            ips = await resolve_and_validate_ips_async(
                host,
                resolver=self._resolver,
                allow_loopback_for_test=self._allow_test_http_loopback,
            )
            pinned_ip = ips[0]

            transport_fn = self._transport or self._default_pinned_transport
            resp = await transport_fn(clean_url, pinned_ip, host, timeout, self.max_bytes)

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
            if content_type and not any(content_type.startswith(p) for p in self._allowed_mime_prefixes):
                raise UnsafeEgressError(f"Disallowed Content-Type: {content_type!r}")

            return resp

        raise BudgetExceededError("Async fetch loop terminated without response.")
