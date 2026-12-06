"""T04 Corpus Migration, Quarantine, Checksum Integrity, Atomic Activation & Rollback Tests."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from app.config import settings
from app.core.errors import IndexIncompatibleError
from app.ingestion.migrate_legacy import migrate_legacy_corpus, rechunk_structure_aware
from app.ingestion.registry import SourceRegistry
from app.main import create_app
from app.storage.bundle import (
    activate_bundle,
    build_staged_bundle,
    load_active_bundle_snapshot,
    rollback_bundle,
    validate_bundle,
)
from app.storage.feedback import FeedbackStore
from app.storage.session import SessionStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t04_legacy_migration_exact_counts_quarantine_and_stable_ids():
    registry = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
    out1 = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=registry,
        allow_limited_local=True,
    )
    out2 = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=registry,
        allow_limited_local=True,
    )

    # Exact audited counts from T00/ADR-003
    assert out1.quarantine_report.total_raw_rows == 274
    assert out1.quarantine_report.eligible_rows == 182
    assert out1.quarantine_report.quarantined_rows == 92
    assert out1.quarantine_report.counts_by_reason["missing_source_url"] == 36
    assert out1.quarantine_report.counts_by_reason["unverified_third_party_google_doc"] == 54
    assert out1.quarantine_report.counts_by_host["docs.google.com"] == 54

    # Deterministic bit-identical rebuild IDs & corpus_version
    assert out1.corpus_version == out2.corpus_version
    assert [c.chunk_id for c in out1.chunks] == [c.chunk_id for c in out2.chunks]
    assert [d.version_id for d in out1.documents] == [d.version_id for d in out2.documents]

    # Public-only policy (allow_limited_local=False) quarantines limited-rights official pages too
    out_pub = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=registry,
        allow_limited_local=False,
    )
    assert out_pub.quarantine_report.eligible_rows == 0
    assert out_pub.quarantine_report.quarantined_rows == 274


def test_t04_structure_aware_rechunk_preserves_exact_spans():
    registry = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
    out = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=registry,
    )
    parent_by_ver = {c.version_id: c.text for c in out.chunks}
    rechunked = rechunk_structure_aware(out.chunks, target_words=100, max_words=140, overlap_words=20)
    assert len(rechunked) > len(out.chunks)
    for ch in rechunked:
        parent = parent_by_ver[ch.version_id]
        assert parent[ch.start_char : ch.end_char] == ch.text


def test_t04_bundle_checksum_tamper_activation_and_rollback(tmp_path: Path):
    registry = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
    out = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=registry,
    )

    # Stage and activate bundle v1 (first 20 chunks)
    staged_v1 = build_staged_bundle(
        data_dir=tmp_path,
        bundle_id="legacy_v1",
        corpus_version=out.corpus_version + "_v1",
        splitter_version="legacy_fixed_chunks_v1",
        rights_policy="local_limited_allowed",
        sources=out.sources,
        documents=out.documents[:20],
        chunks=out.chunks[:20],
        quarantine_report=out.quarantine_report,
    )
    manifest_v1, chunks_v1, _ = validate_bundle(staged_v1)
    assert manifest_v1.num_chunks == 20
    assert len(chunks_v1) == 20
    ptr1 = activate_bundle(tmp_path, "legacy_v1")
    assert ptr1["active_bundle_id"] == "legacy_v1"

    # Stage and activate bundle v2 (all 182 chunks)
    build_staged_bundle(
        data_dir=tmp_path,
        bundle_id="legacy_v2",
        corpus_version=out.corpus_version,
        splitter_version="legacy_fixed_chunks_v1",
        rights_policy="local_limited_allowed",
        sources=out.sources,
        documents=out.documents,
        chunks=out.chunks,
        quarantine_report=out.quarantine_report,
    )
    ptr2 = activate_bundle(tmp_path, "legacy_v2")
    assert ptr2["active_bundle_id"] == "legacy_v2"
    assert ptr2["previous_bundle_id"] == "legacy_v1"

    snap2 = load_active_bundle_snapshot(tmp_path)
    assert len(snap2.chunks) == 182

    # Rollback atomically to legacy_v1
    ptr_rb = rollback_bundle(tmp_path)
    assert ptr_rb["active_bundle_id"] == "legacy_v1"
    snap_rb = load_active_bundle_snapshot(tmp_path)
    assert len(snap_rb.chunks) == 20

    # Tampering 1 byte in chunks.jsonl MUST fail validation!
    tampered_chunks = tmp_path / "bundles" / "legacy_v1" / "chunks.jsonl"
    tampered_chunks.write_text(tampered_chunks.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(IndexIncompatibleError, match="Checksum mismatch"):
        validate_bundle(tmp_path / "bundles" / "legacy_v1")


async def test_t04_missing_bundle_fails_readiness_503_with_no_auto_build(tmp_path: Path):
    """F13/T04: Missing bundle returns HTTP 503 on /health/ready and NEVER auto-builds on startup."""
    app = create_app(
        snapshot=None,
        session_store=SessionStore(db_path=tmp_path / "s.db"),
        feedback_store=FeedbackStore(db_path=tmp_path / "f.db"),
    )
    # Ensure lifespan loads from empty tmp V2_DATA_DIR
    orig = settings.V2_DATA_DIR
    settings.V2_DATA_DIR = str(tmp_path / "empty_v2")
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                assert (await client.get("/health/live")).status_code == 200
                r_ready = await client.get("/health/ready")
                assert r_ready.status_code == 503
                assert r_ready.json()["status"] == "unavailable"
    finally:
        settings.V2_DATA_DIR = orig
