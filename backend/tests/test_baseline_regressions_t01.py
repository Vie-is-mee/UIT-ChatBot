"""T01 Frozen Baseline Artifact Proofs & Post-Fix Regression Guards.

Note: Pre-fix defect reproductions (F01, F02, F06, F09, F11, F15) were executed
against untouched commit 9e6108ff during G0/T01 (5/5 reproduced; see PROGRESS.md).
After G1 (T02/T03) fixes landed, this file retains:
  1. The immutable F06 mathematical proof on the frozen legacy .faiss binaries.
  2. Strict post-fix assertions verifying the legacy defects cannot regress.
"""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.baseline_legacy
def test_f06_frozen_legacy_faiss_vectors_unit_norm_proves_threshold_80_dead_code():
    """Immutable baseline proof (F06): frozen legacy vectors all have norm=1.0, so L2^2 <= 4.0 << 80.0."""
    for rel in (
        "backend/data/vector_db/uit_index/index.faiss",
        "backend/data/vector_db/cnpm_index/index.faiss",
    ):
        buf = (REPO_ROOT / rel).read_bytes()
        assert buf[:4] == b"IxF2"
        dim = struct.unpack("<i", buf[4:8])[0]
        ntotal = struct.unpack("<q", buf[8:16])[0]
        vecs = np.frombuffer(buf[45:], dtype=np.float32).reshape(ntotal, dim)
        assert np.isfinite(vecs).all()
        norms = np.linalg.norm(vecs, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        from app.config import settings
        assert settings.LEGACY_A0_L2_THRESHOLD == 80.0
        assert 4.0 < settings.LEGACY_A0_L2_THRESHOLD


@pytest.mark.security
def test_f09_post_fix_is_trusted_url_blocks_all_ssrf_bypasses():
    """Post-T03 regression guard: substring SSRF bypasses are now blocked."""
    from app.services import web_search

    assert web_search._is_trusted_url("https://evil.invalid/?next=uit.edu.vn") is False
    assert web_search._is_trusted_url("https://uit.edu.vn.evil.invalid/steal") is False
    assert web_search._is_trusted_url("http://127.0.0.1:8000/uit.edu.vn") is False
    assert web_search._is_trusted_url("https://www.uit.edu.vn/gioi-thieu") is True


def test_f01_f02_post_fix_cache_bypasses_history_and_enforces_case():
    """Post-T02 regression guard: cache bypasses history and preserves course-code case."""
    from app.services import cache as cache_svc

    cache_svc.answer_cache.clear()
    payload = {"answer": "Stateless SE114 answer", "suggestions": [], "sources": [], "scope": "cnpm"}
    cache_svc.set_cached_answer("SE114 là gì?", "cnpm", True, payload)
    assert cache_svc.get_cached_answer("SE114 là gì?", "cnpm", True, has_history=False) is not None
    assert cache_svc.get_cached_answer("SE114 là gì?", "cnpm", True, has_history=True) is None
    assert cache_svc.get_cached_answer("se114 là gì?", "cnpm", True, has_history=False) is None


def test_f15_post_fix_sanitize_does_not_misclassify_valid_answer():
    """Post-T02 regression guard: legitimate Vietnamese prose is never flagged as error."""
    from app.utils.sanitize import is_error_response

    legit = "Năm 2006, rất tiếc cơ sở vật chất ban đầu còn nhiều khó khăn nhưng trường vẫn thành lập."
    assert is_error_response(legit) is False
    assert is_error_response(legit, status="answered") is False


def test_f11_post_fix_legacy_session_respects_max_history_turns():
    """Post-T03 regression guard: session wrapper enforces exact MAX_HISTORY_TURNS (not 2x)."""
    from app.services import session as legacy_session
    from app.config import settings

    legacy_session._mem_store.clear()
    sid = "00000000-0000-4000-8000-000000000001"
    for idx in range(10):
        legacy_session.append_turn(sid, f"Q{idx}", f"Câu trả lời hợp lệ số {idx}.", "uit")
    assert len(legacy_session.get_history(sid)) == settings.MAX_HISTORY_TURNS
