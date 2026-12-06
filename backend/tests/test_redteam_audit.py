"""Cold-Eyed Red-Team Adversarial Audit Tests (Round 2 Hardening Verification)."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.core.errors import IndexIncompatibleError, NotFoundError
from app.core.redaction import redact_text
from app.main import create_app
from app.rag.orchestrator import build_snapshot_from_chunks
from app.storage.bundle import activate_bundle, rollback_bundle
from app.storage.feedback import FeedbackStore
from app.storage.session import SessionStore
from benchmarks.uit_rag_bench.campussim import generate_campussim


@pytest.mark.security
def test_redteam_bundle_id_path_traversal_blocked(tmp_path: Path):
    for bad_id in ("../escape", "..\\escape", "a/b", "a..b", "", ".hidden", "x\x00y"):
        with pytest.raises(IndexIncompatibleError):
            activate_bundle(tmp_path, bad_id)
        with pytest.raises((IndexIncompatibleError, FileNotFoundError)):
            rollback_bundle(tmp_path, target_bundle_id=bad_id)


@pytest.mark.security
async def test_redteam_api_validation_csrf_v1_bounds_and_turn_enum_protection(tmp_path: Path):
    ds = generate_campussim(seed=20261205)
    snap = build_snapshot_from_chunks(ds.chunks, corpus_version=ds.corpus_version, bundle_id="rt_sim")
    app = create_app(
        snapshot=snap,
        session_store=SessionStore(db_path=tmp_path / "sessions.db"),
        feedback_store=FeedbackStore(db_path=tmp_path / "feedback.db"),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Malformed as_of_date -> 422
            r_bad_date = await client.post("/api/v2/chat", json={"message": "SIM-101?", "as_of_date": "not-a-date"})
            assert r_bad_date.status_code == 422

            # 2. Extra unknown field on strict boundary -> 422
            r_extra = await client.post("/api/v2/chat", json={"message": "SIM-101?", "is_admin": True})
            assert r_extra.status_code == 422

            # 3. Legacy /api/v1/chat enforces 1000-char limit & rejects blank/extra fields
            assert (await client.post("/api/v1/chat", json={"message": "   "})).status_code == 422
            assert (await client.post("/api/v1/chat", json={"message": "a" * 1005})).status_code == 422
            assert (await client.post("/api/v1/chat", json={"message": "SIM-101", "evil": 1})).status_code == 422

            # 4. Cross-origin cookie-only CSRF mutation blocked with 403
            sess = (await client.post("/api/v2/sessions")).json()
            r_csrf = await client.delete(
                f"/api/v2/sessions/{sess['session_id']}",
                headers={"Origin": "https://evil.invalid"},
            )
            assert r_csrf.status_code == 403

            # 5. Unknown turn_id cancel returns 404 (identical to unauthorized turn -> no enumeration)
            r_cancel = await client.post(
                "/api/v2/turns/turn_nonexistent_12345/cancel",
                headers={"X-Owner-Token": sess["owner_token"]},
            )
            assert r_cancel.status_code == 404

            # 6. Chunked/streaming oversized body without Content-Length blocked with 413
            async def big_stream():
                for _ in range(10):
                    yield b"x" * 5000

            r_chunked = await client.post(
                "/api/v2/chat",
                content=big_stream(),
                headers={"Content-Type": "application/json"},
            )
            assert r_chunked.status_code == 413


@pytest.mark.security
def test_redteam_admin_and_cookie_tokens_redacted():
    out = redact_text("hdr X-Admin-Token=supersecret999 Cookie: uit_rag_owner_token=tok_abc123456")
    assert "supersecret999" not in out
    assert "tok_abc123456" not in out
