"""Offline test harness configuration — strictly blocks real outbound network calls."""
from __future__ import annotations

import socket
import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


class OutboundNetworkBlockedError(RuntimeError):
    """Raised when a test attempts a real non-loopback network connection."""


_REAL_SOCKET_CONNECT = socket.socket.connect
_REAL_CREATE_CONNECTION = socket.create_connection


def _is_loopback(address) -> bool:
    if isinstance(address, tuple) and address:
        host = str(address[0]).lower()
        return host in {"127.0.0.1", "::1", "localhost"}
    return False


@pytest.fixture(autouse=True)
def block_outbound_network(monkeypatch):
    """Ensure no test ever reaches real third-party hosts."""

    def guarded_connect(self, address):
        if not _is_loopback(address):
            raise OutboundNetworkBlockedError(
                f"Blocked outbound network connection to {address!r} in offline test suite"
            )
        return _REAL_SOCKET_CONNECT(self, address)

    def guarded_create_connection(address, *args, **kwargs):
        if not _is_loopback(address):
            raise OutboundNetworkBlockedError(
                f"Blocked outbound create_connection to {address!r} in offline test suite"
            )
        return _REAL_CREATE_CONNECTION(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
