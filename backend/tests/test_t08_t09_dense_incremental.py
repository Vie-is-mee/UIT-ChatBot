"""P1 Tests (T08/T09/T10/T11): Incremental disk vector cache, ONNX E5/mMiniLMv2 adapters, and abstention gate."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import List

import numpy as np
import pytest

from app.core.contracts import (
    AnswerStatus,
    Chunk,
    DocumentVersion,
    EmbeddingFingerprint,
    QueryPlan,
    RightsStatus,
    ScopeValue,
    SourceKind,
    SourceRecord,
    sha256_text,
)
from app.rag.abstention import (
    check_private_record_refusal,
    compute_risk_coverage_curve,
    evaluate_abstention_gate,
)
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.dense import (
    DenseRetriever,
    DeterministicFixtureEmbedder,
    create_pinned_e5_small_embedder,
)
from app.rag.retrievers.reranker import create_pinned_mmarco_reranker
from app.storage.bundle import (
    activate_bundle,
    build_staged_bundle_incremental,
    load_active_bundle_snapshot,
    validate_bundle,
)
from app.storage.vector_cache import DiskDocumentVectorCache


def _mk_chunk(cid: str, title: str, text: str, scope: str = "uit") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        version_id=f"ver_{cid}",
        source_id=f"src_{cid}",
        scope=[scope],  # type: ignore[list-item]
        title=title,
        text=text,
        start_char=0,
        end_char=len(text),
        token_count=len(text.split()),
        content_hash=sha256_text(text),
        rights_status=RightsStatus.ALLOWED,
    )


def _mk_src_doc(ch: Chunk) -> tuple[SourceRecord, DocumentVersion]:
    src = SourceRecord(
        source_id=ch.source_id,
        canonical_url=f"https://www.uit.edu.vn/{ch.doc_id}",
        source_kind=SourceKind.OFFICIAL_PUBLIC,
        publisher="UIT",
        authority_tier=2,
        scope=ch.scope,
        rights_status=RightsStatus.ALLOWED,
    )
    doc = DocumentVersion(
        doc_id=ch.doc_id,
        version_id=ch.version_id,
        source_id=ch.source_id,
        title=ch.title,
        scope=ch.scope,
        content_hash=ch.content_hash,
        raw_checksum=ch.content_hash,
        rights_status=RightsStatus.ALLOWED,
    )
    return src, doc


def test_incremental_vector_cache_exact_parity_and_zero_reencode(tmp_path: Path) -> None:
    chunks_v1 = [
        _mk_chunk("c1", "Thành lập UIT", "Trường ĐH CNTT được thành lập ngày 08/06/2006."),
        _mk_chunk("c2", "Học kỳ hè", "Học kỳ hè tại UIT kéo dài 8 tuần và không bắt buộc."),
        _mk_chunk("c3", "Khoa CNPM", "Khoa Công nghệ Phần mềm đào tạo 130 tín chỉ trong 8 học kỳ.", scope="cnpm"),
    ]
    emb_full = DeterministicFixtureEmbedder(dim=64)
    emb_inc = DeterministicFixtureEmbedder(dim=64)
    cache = DiskDocumentVectorCache(tmp_path / "vcache")

    # Initial cold build
    mat_v1, stats_v1 = cache.encode_chunks_incremental(chunks_v1, emb_inc)
    assert stats_v1.total_chunks == 3
    assert stats_v1.reused_vectors == 0
    assert stats_v1.newly_encoded_vectors == 3
    assert emb_inc.doc_calls == 3

    # Exact replay with 0 changes -> ZERO encoder calls
    mat_v1_replay, stats_replay = cache.encode_chunks_incremental(chunks_v1, emb_inc, prior_chunk_ids=["c1", "c2", "c3"])
    assert stats_replay.reused_vectors == 3
    assert stats_replay.newly_encoded_vectors == 0
    assert stats_replay.removed_from_prior == 0
    assert emb_inc.doc_calls == 3
    assert np.array_equal(mat_v1, mat_v1_replay)

    # Incremental update: keep c1 & c2 unchanged, withdraw c3, add c4
    chunks_v2 = [
        chunks_v1[0],
        chunks_v1[1],
        _mk_chunk("c4", "Chuẩn ngoại ngữ", "Sinh viên cần hoàn thành chuẩn đầu ra tiếng Anh trước khi tốt nghiệp."),
    ]
    mat_v2_inc, stats_v2 = cache.encode_chunks_incremental(chunks_v2, emb_inc, prior_chunk_ids=["c1", "c2", "c3"])
    assert stats_v2.reused_vectors == 2
    assert stats_v2.newly_encoded_vectors == 1
    assert stats_v2.removed_from_prior == 1
    assert emb_inc.doc_calls == 4  # only 1 new doc encoded!

    # Compare against full clean rebuild from scratch -> BIT-EXACT float32 parity
    mat_v2_full, _ = cache.encode_chunks_incremental(chunks_v2, emb_full, use_cache=False)
    assert np.array_equal(mat_v2_inc, mat_v2_full)


def test_vector_cache_detects_tampering_and_invalidates_cleanly(tmp_path: Path) -> None:
    chunks = [_mk_chunk("c1", "T1", "Nội dung kiểm thử tính toàn vẹn của cache vector.")]
    emb = DeterministicFixtureEmbedder(dim=32)
    cache = DiskDocumentVectorCache(tmp_path / "vcache")

    mat_orig, _ = cache.encode_chunks_incremental(chunks, emb)
    assert emb.doc_calls == 1

    # Tamper vectors.npy bytes on disk
    fp_dir = tmp_path / "vcache" / cache.fingerprint_dir_name(emb.describe())
    vec_file = fp_dir / "vectors.npy"
    raw = bytearray(vec_file.read_bytes())
    raw[-1] ^= 0xFF
    vec_file.write_bytes(bytes(raw))

    mat_rebuilt, stats = cache.encode_chunks_incremental(chunks, emb)
    assert stats.cache_invalidated is True
    assert stats.reused_vectors == 0
    assert stats.newly_encoded_vectors == 1
    assert emb.doc_calls == 2
    assert np.array_equal(mat_orig, mat_rebuilt)


def test_incremental_bundle_stage_activate_and_load_dense_snapshot(tmp_path: Path) -> None:
    chunks = [
        _mk_chunk("c1", "Thành lập", "Trường Đại học Công nghệ Thông tin thành lập năm 2006."),
        _mk_chunk("c2", "Học phí", "Cơ chế tính học phí dựa trên số tín chỉ học phí đăng ký."),
    ]
    pairs = [_mk_src_doc(c) for c in chunks]
    sources = [p[0] for p in pairs]
    docs = [p[1] for p in pairs]
    emb = DeterministicFixtureEmbedder(dim=64)

    staging_dir, stats = build_staged_bundle_incremental(
        data_dir=tmp_path,
        bundle_id="inc_bundle_v1",
        corpus_version="sha256:inc_v1",
        splitter_version="test_v1",
        rights_policy="public_allowed",
        sources=sources,
        documents=docs,
        chunks=chunks,
        embedder=emb,
    )
    assert stats.newly_encoded_vectors == 2
    manifest, loaded_chunks, vec_index = validate_bundle(staging_dir)
    assert manifest.num_vectors == 2
    assert vec_index is not None and vec_index.ntotal == 2

    activate_bundle(tmp_path, "inc_bundle_v1", from_staging=True)
    snap = load_active_bundle_snapshot(tmp_path, embedder=emb)
    assert snap.dense is not None
    assert isinstance(snap.dense, DenseRetriever)
    res = snap.dense.search(build_query_plan("UIT thành lập năm nào?"), k=2)
    assert res.candidates and res.candidates[0].chunk_id == "c1"


def test_private_record_refusal_and_abstention_gate() -> None:
    # Private student records & credentials must be refused (accented and unaccented)
    assert check_private_record_refusal("Mã số sinh viên 22520001 hiện đang nợ bao nhiêu tín chỉ?") is not None
    assert check_private_record_refusal("Mat khau wifi ky tuc xa khu B la gi?") is not None
    assert check_private_record_refusal("Số điện thoại di động cá nhân của giảng viên Khoa CNPM?") is not None

    # Legitimate public institutional queries must NOT be falsely refused
    assert check_private_record_refusal("Trường UIT được thành lập năm nào?") is None
    assert check_private_record_refusal("Khoa CNPM gồm bao nhiêu tín chỉ?") is None
    assert check_private_record_refusal("Thực đơn bữa trưa căn tin UIT có gì?") is None  # Handled by semantic threshold, NOT regex!

    # Cross-encoder relevance threshold gate
    d_low = evaluate_abstention_gate(query="Câu hỏi ngoài phạm vi", top_rerank_logit=-3.2, min_logit_threshold=0.5)
    assert d_low.should_abstain is True
    assert d_low.reason_code and "low_cross_encoder_relevance" in d_low.reason_code

    d_high = evaluate_abstention_gate(query="UIT thành lập năm nào?", top_rerank_logit=4.1, second_rerank_logit=1.2, min_logit_threshold=0.5)
    assert d_high.should_abstain is False
    assert d_high.logit_gap == pytest.approx(2.9)

    # Risk-Coverage sweep selects separating threshold on DEV
    dev_records = [
        {"answerable": True, "top_logit": 4.2, "base_correct_if_answered": True, "private_refused": False},
        {"answerable": True, "top_logit": 2.1, "base_correct_if_answered": True, "private_refused": False},
        {"answerable": False, "top_logit": -2.5, "base_correct_if_answered": False, "private_refused": False},
        {"answerable": False, "top_logit": -0.4, "base_correct_if_answered": False, "private_refused": False},
    ]
    curve, best_tau = compute_risk_coverage_curve(dev_records, thresholds=[-3.0, -1.0, 0.0, 1.0, 3.0])
    assert len(curve) == 5
    assert 0.0 <= best_tau <= 1.0


def test_orchestrator_applies_private_refusal_and_logit_threshold() -> None:
    chunks = [_mk_chunk("c1", "Thành lập UIT", "Trường Đại học Công nghệ Thông tin (UIT) thành lập năm 2006.")]
    snap = build_snapshot_from_chunks(chunks, corpus_version="sha256:t10", bundle_id="t10")

    class _LowScoreReranker:
        reranker_id = "stub_ce"

        def rerank(self, query, candidates, chunks_by_id, *, top_k=5, budget=None, strict=False):
            from app.core.contracts import RetrievalResult, RetrievalStatus

            out = [
                c.model_copy(update={"raw_score": -2.5, "score_type": "cross_logit", "rank": idx})
                for idx, c in enumerate(list(candidates)[:top_k], start=1)
            ]
            return RetrievalResult(status=RetrievalStatus.OK, candidates=out, retriever_id=self.reranker_id)

    orch = RagOrchestrator(snapshot=snap, reranker=_LowScoreReranker(), min_rerank_logit=0.0)
    env_priv = asyncio.run(orch.handle_chat(message="MSSV 22520001 nợ bao nhiêu tín chỉ?", scope=ScopeValue.UIT))
    assert env_priv.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "private_or_personal_record_refused" in env_priv.warnings

    env_low = asyncio.run(orch.handle_chat(message="Trường UIT thành lập năm nào?", scope=ScopeValue.UIT))
    assert env_low.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("low_cross_encoder_relevance" in w for w in env_low.warnings)


def test_pinned_onnx_e5_and_mmarco_reranker_if_cached() -> None:
    e5 = create_pinned_e5_small_embedder(onnx_variant="qint8_avx512_vnni", local_files_only=True)
    try:
        dvecs = e5.embed_documents([
            "Trường Đại học Công nghệ Thông tin (UIT) thành lập năm 2006.",
            "Cách nấu món phở bò truyền thống.",
        ])
        qvec = e5.embed_query("UIT thành lập năm nào?")
    except Exception:
        e5.close()
        pytest.skip("Local pinned ONNX models not cached in this environment.")
    finally:
        e5.close()

    assert dvecs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(dvecs, axis=1), 1.0, atol=1e-4)
    sims = (dvecs @ qvec).tolist()
    assert sims[0] > sims[1] + 0.05

    ce = create_pinned_mmarco_reranker(onnx_variant="qint8_avx512_vnni", local_files_only=True)
    try:
        logits = ce.score_pairs([
            ("UIT thành lập năm nào?", "Trường Đại học Công nghệ Thông tin (UIT) thành lập năm 2006."),
            ("UIT thành lập năm nào?", "Cách nấu món phở bò truyền thống."),
        ])
    finally:
        ce.close()
    assert len(logits) == 2
    assert logits[0] > logits[1] + 2.0


def test_p1_redteam_audit_guards(tmp_path: Path) -> None:
    # 1. Public academic-warning regulation question must NOT trigger private record refusal
    assert check_private_record_refusal("Sinh viên nợ bao nhiêu tín chỉ thì bị cảnh báo học vụ?") is None
    assert check_private_record_refusal("Nợ mấy môn thì bị buộc thôi học theo quy chế UIT?") is None
    # Personal debt & explicit MSSV MUST still be refused
    assert check_private_record_refusal("Em hiện đang nợ bao nhiêu tín chỉ?") is not None
    assert check_private_record_refusal("MSSV 22520001 hiện đang nợ bao nhiêu tín chỉ?") is not None

    # 2. Non-finite abstention threshold rejected immediately at construction
    chunks = [_mk_chunk("c1", "T1", "UIT thành lập năm 2006.")]
    snap = build_snapshot_from_chunks(chunks, corpus_version="sha256:rt", bundle_id="rt")
    with pytest.raises(ValueError, match="finite"):
        RagOrchestrator(snapshot=snap, min_rerank_logit=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        RagOrchestrator(snapshot=snap, min_rerank_logit=float("inf"))

    # 3. Path-traversal / unknown onnx_variant rejected cleanly
    with pytest.raises(ValueError, match="Unsupported onnx_variant"):
        create_pinned_e5_small_embedder(onnx_variant="../evil.onnx")
    with pytest.raises(ValueError, match="Unsupported onnx_variant"):
        create_pinned_mmarco_reranker(onnx_variant="../../evil.onnx")

    # 4. Malicious pickled object array inside DiskDocumentVectorCache rejected safely (allow_pickle=False)
    emb = DeterministicFixtureEmbedder(dim=16)
    cache = DiskDocumentVectorCache(tmp_path / "vcache")
    mat_orig, _ = cache.encode_chunks_incremental(chunks, emb)
    fp_dir = tmp_path / "vcache" / cache.fingerprint_dir_name(emb.describe())
    vec_file = fp_dir / "vectors.npy"
    keys_file = fp_dir / "keys.json"
    np.save(str(vec_file), np.array([{"evil": 1}], dtype=object), allow_pickle=True)
    # Even if attacker updates vectors_sha256 in keys.json, allow_pickle=False must reject it!
    import hashlib
    meta = json.loads(keys_file.read_text(encoding="utf-8"))
    meta["vectors_sha256"] = hashlib.sha256(vec_file.read_bytes()).hexdigest()
    keys_file.write_text(json.dumps(meta), encoding="utf-8")
    mat_safe, stats = cache.encode_chunks_incremental(chunks, emb)
    assert stats.cache_invalidated is True
    assert np.array_equal(mat_orig, mat_safe)

    # 5. D1-P1 zero-leakage check (test_p1 shares 0 chunks with P0 test and dev_p1)
    d1_p1_manifest = json.loads(
        Path("benchmarks/uit_rag_bench/datasets/uit_rag_bench_p1/dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert d1_p1_manifest["stats"]["zero_chunk_overlap_test_p1_vs_p0_test"] is True
    assert d1_p1_manifest["stats"]["zero_chunk_overlap_test_p1_vs_dev_p1"] is True

