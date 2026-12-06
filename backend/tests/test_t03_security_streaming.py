"""T03 Security, Owner-Isolation, Concurrency, Streaming, Cancellation, and SSRF Regression Tests."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import httpx
import pytest

from app.config import settings
from app.core.contracts import AnswerStatus, Chunk, RightsStatus, ScopeValue, SourceKind
from app.core.errors import ConflictError, NotFoundError, UnsafeEgressError
from app.core.redaction import emit_trace_event, redact_text
from app.ingestion.safe_fetch import (
    DEFAULT_ALLOWED_HOSTS,
    RawHttpResponse,
    SafeHttpFetcher,
    is_public_ip,
    normalize_and_validate_url,
)
from app.main import create_app
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.base import DraftUnit
from app.rag.providers.fixture import FixtureProvider
from app.services import web_search as legacy_web
from app.storage.feedback import FeedbackStore
from app.storage.session import SessionStore


def _synthetic_snapshot():
    chunks = [
        Chunk(
            chunk_id="sim-c1",
            doc_id="sim-d1",
            version_id="sim-v1",
            start_char=0,
            end_char=85,
            text="Trường Đại học Mô phỏng quy định môn SIM-101 có 4 tín chỉ và hạn đăng ký 20/12/2026.",
            token_count=18,
            content_hash="h1",
            scope=["uit"],
            rights_status=RightsStatus.ALLOWED,
            source_id="src-sim-1",
            source_url="https://example.invalid/sim-101",
            source_kind=SourceKind.SYNTHETIC,
            title="Quy định môn SIM-101",
            authority_tier=1,
            effective_from="2026-09-01",
        ),
        Chunk(
            chunk_id="sim-c2",
            doc_id="sim-d2",
            version_id="sim-v2",
            start_char=0,
            end_char=82,
            text="Khoa CNPM Mô phỏng đào tạo môn SIM-202 Kỹ nghệ Phần mềm với đồ án thực tế 3 tín chỉ.",
            token_count=19,
            content_hash="h2",
            scope=["cnpm"],
            rights_status=RightsStatus.ALLOWED,
            source_id="src-sim-2",
            source_url="https://example.invalid/sim-202",
            source_kind=SourceKind.SYNTHETIC,
            title="Chương trình SIM-202",
            authority_tier=1,
            effective_from="2026-09-01",
        ),
    ]
    return build_snapshot_from_chunks(chunks, corpus_version="sha256:sim_test_v1", bundle_id="sim_test")


def _parse_sse_events(raw_text: str):
    events = []
    for frame in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        ev_type = None
        ev_id = None
        data_lines = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("id:"):
                ev_id = int(line[3:].strip())
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_id, ev_type, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.security
def test_f09_ssrf_url_host_ip_redirect_and_disabled_by_default():
    """F09: Exact host allowlist, private/loopback/IPv6-mapped blocking, hop-by-hop redirect check, OFF by default."""
    assert settings.WEB_SEARCH_ENABLED is False
    assert legacy_web._is_trusted_url("https://www.uit.edu.vn/gioi-thieu") is True
    # All substring / scheme / userinfo / port bypasses MUST fail
    for evil in (
        "https://evil.invalid/?next=uit.edu.vn",
        "https://uit.edu.vn.evil.invalid/steal",
        "http://www.uit.edu.vn/plain",
        "https://user:pass@www.uit.edu.vn/",
        "https://www.uit.edu.vn:8443/altport",
        "http://127.0.0.1:8000/uit.edu.vn",
        "file:///etc/passwd",
        "javascript:alert(1)",
    ):
        assert legacy_web._is_trusted_url(evil) is False
        with pytest.raises(UnsafeEgressError):
            normalize_and_validate_url(evil, DEFAULT_ALLOWED_HOSTS)

    # IP checks: loopback, RFC1918, link-local, metadata IP, CGNAT, IPv4-mapped IPv6 blocked
    for bad_ip in ("127.0.0.1", "10.0.0.1", "172.16.0.5", "192.168.1.1", "169.254.169.254", "100.64.0.1", "::1", "::ffff:127.0.0.1"):
        assert is_public_ip(bad_ip) is False
    assert is_public_ip("93.184.216.34") is True

    # Disabled by default refuses even valid URL
    disabled_fetcher = SafeHttpFetcher(enabled=False)
    with pytest.raises(UnsafeEgressError, match="disabled"):
        disabled_fetcher.fetch("https://www.uit.edu.vn/gioi-thieu")

    # Redirect to untrusted host MUST be blocked on hop 2
    def fake_transport(url, pinned_ip, host, timeout, max_bytes):
        return RawHttpResponse(
            status_code=302,
            headers={"Location": "https://evil.invalid/internal"},
            body=b"",
            final_url=url,
        )

    fetcher = SafeHttpFetcher(
        enabled=True,
        resolver=lambda host: ["93.184.216.34"],
        transport=fake_transport,
    )
    with pytest.raises(UnsafeEgressError, match="allowlist"):
        fetcher.fetch("https://www.uit.edu.vn/old-link")

    # DNS resolving to private/metadata IP MUST be blocked
    fetcher_priv = SafeHttpFetcher(
        enabled=True,
        resolver=lambda host: ["169.254.169.254"],
        transport=fake_transport,
    )
    with pytest.raises(UnsafeEgressError, match="non-public"):
        fetcher_priv.fetch("https://www.uit.edu.vn/gioi-thieu")

    # Oversized response blocked
    def huge_transport(url, pinned_ip, host, timeout, max_bytes):
        return RawHttpResponse(
            status_code=200,
            headers={"Content-Type": "text/html"},
            body=b"a" * (max_bytes + 10),
            final_url=url,
        )

    fetcher_size = SafeHttpFetcher(
        enabled=True,
        max_bytes=2048,
        resolver=lambda host: ["93.184.216.34"],
        transport=huge_transport,
    )
    with pytest.raises(UnsafeEgressError, match="max_bytes"):
        fetcher_size.fetch("https://www.uit.edu.vn/gioi-thieu")


@pytest.mark.security
async def test_f11_f12_owner_isolation_legacy_routes_disabled_and_minimized_feedback(tmp_path: Path):
    """F11/F12/F13: Cross-session IDOR denied, legacy debug/stats disabled, feedback minimized & owner-checked."""
    app = create_app(
        snapshot=_synthetic_snapshot(),
        session_store=SessionStore(db_path=tmp_path / "sessions.db", max_history_turns=3),
        feedback_store=FeedbackStore(db_path=tmp_path / "feedback.db"),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Health probes
            assert (await client.get("/health/live")).status_code == 200
            assert (await client.get("/health/ready")).status_code == 200

            # Legacy insecure routes disabled
            assert (await client.get("/api/v1/session/some-session-id")).status_code == 410
            assert (await client.get("/api/v1/feedback/stats")).status_code == 403
            assert (await client.get("/api/v2/admin/metrics")).status_code == 403

            # Create two distinct owner sessions A and B
            sa = (await client.post("/api/v2/sessions")).json()
            sb = (await client.post("/api/v2/sessions")).json()
            assert sa["session_id"] != sb["session_id"]
            assert sa["owner_token"] != sb["owner_token"]

            # Missing owner token (fresh cookie-free client) -> 401
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as anon:
                assert (await anon.get(f"/api/v2/sessions/{sa['session_id']}")).status_code == 401
                assert (await anon.delete(f"/api/v2/sessions/{sa['session_id']}")).status_code == 401

            # Owner B attempting to read/delete/chat on Session A -> 404 (prevents enumeration)
            headers_b = {"X-Owner-Token": sb["owner_token"]}
            headers_a = {"X-Owner-Token": sa["owner_token"]}
            assert (await client.get(f"/api/v2/sessions/{sa['session_id']}", headers=headers_b)).status_code == 404
            assert (await client.delete(f"/api/v2/sessions/{sa['session_id']}", headers=headers_b)).status_code == 404
            assert (
                await client.post(
                    "/api/v2/chat",
                    headers=headers_b,
                    json={"message": "SIM-101 có bao nhiêu tín chỉ?", "session_id": sa["session_id"]},
                )
            ).status_code == 404

            # Owner A chats with idempotency key
            r1 = await client.post(
                "/api/v2/chat",
                headers=headers_a,
                json={
                    "message": "Môn SIM-101 có bao nhiêu tín chỉ?",
                    "scope": "uit",
                    "session_id": sa["session_id"],
                    "client_request_id": "req-idem-0001",
                    "expected_revision": 0,
                },
            )
            assert r1.status_code == 200
            env1 = r1.json()
            assert env1["status"] == "answered"
            assert env1["session_revision"] == 1
            assert len(env1["citations"]) >= 1

            # Same client_request_id + same payload -> idempotent replay
            r1_dup = await client.post(
                "/api/v2/chat",
                headers=headers_a,
                json={
                    "message": "Môn SIM-101 có bao nhiêu tín chỉ?",
                    "scope": "uit",
                    "session_id": sa["session_id"],
                    "client_request_id": "req-idem-0001",
                    "expected_revision": 0,
                },
            )
            assert r1_dup.status_code == 200
            assert r1_dup.json()["turn_id"] == env1["turn_id"]

            # Same client_request_id + DIFFERENT payload -> 409 Conflict
            r1_conflict = await client.post(
                "/api/v2/chat",
                headers=headers_a,
                json={
                    "message": "Câu hỏi khác hoàn toàn?",
                    "scope": "uit",
                    "session_id": sa["session_id"],
                    "client_request_id": "req-idem-0001",
                },
            )
            assert r1_conflict.status_code == 409

            # Stale expected_revision -> 409 Conflict
            r_stale = await client.post(
                "/api/v2/chat",
                headers=headers_a,
                json={
                    "message": "Hạn đăng ký SIM-101?",
                    "scope": "uit",
                    "session_id": sa["session_id"],
                    "expected_revision": 0,
                },
            )
            assert r_stale.status_code == 409

            # Feedback: Owner B cannot rate Owner A's message (404)
            fb_bad = await client.post(
                "/api/v2/feedback",
                headers=headers_b,
                json={"session_id": sa["session_id"], "message_id": env1["turn_id"], "rating": "dislike"},
            )
            assert fb_bad.status_code == 404

            # Owner A submits feedback without consent -> note NOT stored
            fb_ok = await client.post(
                "/api/v2/feedback",
                headers=headers_a,
                json={
                    "session_id": sa["session_id"],
                    "message_id": env1["turn_id"],
                    "rating": "like",
                    "consent_store_note": False,
                    "note": "private text should not be stored",
                },
            )
            assert fb_ok.status_code == 200
            assert fb_ok.json()["note_stored"] is False

            # Owner A deletes session -> 204, subsequent GET returns 404
            assert (await client.delete(f"/api/v2/sessions/{sa['session_id']}", headers=headers_a)).status_code == 204
            assert (await client.get(f"/api/v2/sessions/{sa['session_id']}", headers=headers_a)).status_code == 404


async def test_f08_sse_protocol_sequence_single_terminal_and_cancel_no_late_commit(tmp_path: Path):
    """F08/F11: Monotonic SSE seq, single terminal, cancellation prevents late session commit."""
    slow_provider = FixtureProvider(
        per_unit_delay=0.05,
        units=[
            DraftUnit(
                unit_id="C01",
                kind="fact",
                text="Trường Đại học Mô phỏng quy định môn SIM-101 có 4 tín chỉ và hạn đăng ký 20/12/2026.",
                evidence_ids=["E01"],
                quote_spans=["môn SIM-101 có 4 tín chỉ"],
            )
        ],
    )
    app = create_app(
        snapshot=_synthetic_snapshot(),
        session_store=SessionStore(db_path=tmp_path / "sessions.db"),
        feedback_store=FeedbackStore(db_path=tmp_path / "feedback.db"),
        provider=slow_provider,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            sess = (await client.post("/api/v2/sessions")).json()
            headers = {"X-Owner-Token": sess["owner_token"]}

            # 1. Complete SSE stream check
            resp = await client.post(
                "/api/v2/chat/stream",
                headers=headers,
                json={"message": "Môn SIM-101 có bao nhiêu tín chỉ?", "scope": "uit", "session_id": sess["session_id"]},
            )
            assert resp.status_code == 200
            events = _parse_sse_events(resp.text)
            seqs = [e[0] for e in events]
            types = [e[1] for e in events]
            assert seqs == list(range(1, len(events) + 1))
            assert types[0] == "accepted"
            assert types.count("done") == 1
            assert types[-1] == "done"

            # 2. Mid-flight cancel MUST prevent late history commit!
            orch: RagOrchestrator = app.state.orchestrator
            orch.set_provider(FixtureProvider(per_unit_delay=0.25))
            sess2 = (await client.post("/api/v2/sessions")).json()
            h2 = {"X-Owner-Token": sess2["owner_token"]}

            seen_events = []
            async def run_stream():
                async for ev_type, payload in orch.stream_chat(
                    message="Môn SIM-101 có bao nhiêu tín chỉ?",
                    scope=ScopeValue.UIT,
                    session_id=sess2["session_id"],
                    owner_token=sess2["owner_token"],
                ):
                    seen_events.append((ev_type, payload))
                    if ev_type == "accepted":
                        # Immediately cancel the in-flight turn from another task
                        turn_id = payload["turn_id"]
                        cancel_status = orch.cancel_turn(turn_id, sess2["owner_token"])
                        assert cancel_status == "cancelled"

            await run_stream()
            assert seen_events[-1][0] == "cancelled"
            # Verify ZERO turns were committed to session history!
            hist = orch.session_store.get_history(sess2["session_id"], sess2["owner_token"])
            assert hist.turn_count == 0


async def test_f07_concurrency_queue_overload_and_body_size_limit(tmp_path: Path):
    """F07/§14: Bounded concurrency+queue returns 429 on overload; oversized body returns 413."""
    slow_provider = FixtureProvider(per_unit_delay=0.25)
    app = create_app(
        snapshot=_synthetic_snapshot(),
        session_store=SessionStore(db_path=tmp_path / "sessions.db"),
        feedback_store=FeedbackStore(db_path=tmp_path / "feedback.db"),
        provider=slow_provider,
        concurrency_limit=1,
        queue_limit=1,
        queue_wait_seconds=0.1,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Oversized body (>32KB) -> 413
            big_payload = {"message": "a" * 40000}
            r_big = await client.post("/api/v2/chat", json=big_payload)
            assert r_big.status_code == 413

            # Fire 4 concurrent requests against concurrency=1, queue=1, wait=0.1s -> at least one 429
            results = await asyncio.gather(
                *[
                    client.post("/api/v2/chat", json={"message": f"Môn SIM-101 câu hỏi {i}?", "scope": "uit"})
                    for i in range(4)
                ]
            )
            statuses = [r.status_code for r in results]
            assert 200 in statuses
            assert 429 in statuses


@pytest.mark.security
def test_f15_redaction_strips_canary_secrets_and_raw_queries():
    """F15: Dummy canary API keys, emails, IDs, and raw queries never leak in redacted traces."""
    canary_groq = "gsk_CANARYSECRET1234567890"
    canary_google = "AIzaSyCANARYSECRET123456789012345"
    redacted = redact_text(f"err key={canary_groq} g={canary_google} email=sv@gm.uit.edu.vn id=22520001")
    assert canary_groq not in redacted
    assert canary_google not in redacted
    assert "sv@gm.uit.edu.vn" not in redacted
    assert "22520001" not in redacted

    logger = logging.getLogger("test_redaction")
    emitted = emit_trace_event(
        logger,
        trace_id="trc_1",
        request_id="req_1",
        stage="test",
        event="end",
        extra={
            "query": "SECRET RAW QUERY SHOULD BE STRIPPED",
            "answer": "SECRET RAW ANSWER SHOULD BE STRIPPED",
            "api_key": canary_groq,
            "safe_count": 3,
        },
    )
    serialized = json.dumps(emitted)
    assert "SECRET RAW QUERY" not in serialized
    assert "SECRET RAW ANSWER" not in serialized
    assert canary_groq not in serialized
    assert emitted["safe_count"] == 3
