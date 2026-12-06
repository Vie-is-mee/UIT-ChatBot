"""T02 Correctness Regression Tests (F01–F06, F10 partial, BM25/TF-IDF/RRF/VectorIndex)."""
from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import List

import numpy as np
import pytest

from app.core.contracts import (
    AnswerStatus,
    Candidate,
    Chunk,
    EmbeddingFingerprint,
    PrivacyClass,
    QueryPlan,
    RetrievalResult,
    RetrievalStatus,
    RightsStatus,
    ScopeValue,
    SourceKind,
)
from app.core.errors import IndexIncompatibleError, ProviderUnavailableError
from app.rag.prompts import SYSTEM_PROMPT_V2
from app.rag.retrievers.base import FlatVectorIndex, l2_normalize
from app.rag.retrievers.bm25 import BM25Retriever
from app.rag.retrievers.dense import DenseRetriever, DeterministicFixtureEmbedder, GeminiEmbedder
from app.rag.retrievers.fusion import reciprocal_rank_fusion
from app.rag.retrievers.tfidf import TfidfSubwordRetriever
from app.services import rag as legacy_rag
from app.services import retrieval as legacy_retrieval
from app.storage.cache import CacheKeyInputs, EmbeddingCache, VersionedAnswerCache
from app.utils.sanitize import is_error_response


def _make_chunk(
    cid: str,
    text: str,
    *,
    doc_id: str | None = None,
    scope: list[str] | None = None,
    title: str = "",
) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id or cid,
        version_id=f"ver-{cid}",
        start_char=0,
        end_char=len(text),
        text=text,
        token_count=len(text.split()),
        content_hash=f"hash-{cid}",
        scope=scope or ["uit"],
        rights_status=RightsStatus.ALLOWED,
        source_id=f"src-{cid}",
        source_url="https://example.invalid/doc",
        source_kind=SourceKind.SYNTHETIC,
        title=title,
    )


def test_f01_cache_bypass_on_history_byok_and_live():
    """F01: Two multi-turn sessions with the same surface follow-up MUST NOT collide via cache."""
    now = [100.0]
    cache = VersionedAnswerCache(max_entries=10, default_ttl_seconds=60.0, clock=lambda: now[0])
    key_inputs = CacheKeyInputs(
        query="Học phí của ngành đó là bao nhiêu?",
        scope_requested="uit",
        scope_effective=("uit",),
        as_of_date="2026-12-05",
        mode="normal",
        corpus_version="v1",
        retrieval_config_hash="r1",
        generator_config_hash="g1",
        policy_version="p1",
    )
    assert cache.set(key_inputs, {"answer": "Stateless answer"}, status=AnswerStatus.ANSWERED) is True
    # Stateless hit works
    assert cache.get(key_inputs, has_history=False) == {"answer": "Stateless answer"}
    # History MUST bypass read AND write
    assert cache.get(key_inputs, has_history=True) is None
    assert cache.set(key_inputs, {"answer": "History answer"}, status=AnswerStatus.ANSWERED, has_history=True) is False
    # BYOK MUST bypass read AND write
    assert cache.get(key_inputs, is_byok=True) is None
    assert cache.set(key_inputs, {"answer": "BYOK answer"}, status=AnswerStatus.ANSWERED, is_byok=True) is False
    # Live MUST bypass read AND write
    assert cache.get(key_inputs, live_used=True) is None
    assert cache.set(key_inputs, {"answer": "Live answer"}, status=AnswerStatus.ANSWERED, live_used=True) is False
    # Error/partial statuses MUST NOT be cached
    assert cache.set(key_inputs, {"answer": "Partial"}, status=AnswerStatus.PARTIAL) is False
    assert cache.set(key_inputs, {"answer": "Error"}, status=AnswerStatus.ERROR) is False


def test_f02_cache_version_ttl_lru_and_case_sensitivity():
    """F02: Fake-clock TTL expiry, LRU eviction, corpus/model/as_of version invalidation, case sensitivity."""
    now = [1000.0]
    cache = VersionedAnswerCache(max_entries=2, default_ttl_seconds=30.0, clock=lambda: now[0])

    k_se_upper = CacheKeyInputs("SE114 là gì?", "cnpm", ("cnpm",), "2026-12-05", "normal", "c1", "r1", "g1", "p1")
    k_se_lower = CacheKeyInputs("se114 là gì?", "cnpm", ("cnpm",), "2026-12-05", "normal", "c1", "r1", "g1", "p1")
    k_c2 = CacheKeyInputs("SE114 là gì?", "cnpm", ("cnpm",), "2026-12-05", "normal", "c2", "r1", "g1", "p1")
    k_date2 = CacheKeyInputs("SE114 là gì?", "cnpm", ("cnpm",), "2026-12-06", "normal", "c1", "r1", "g1", "p1")

    assert k_se_upper.to_cache_key() != k_se_lower.to_cache_key()
    assert k_se_upper.to_cache_key() != k_c2.to_cache_key()
    assert k_se_upper.to_cache_key() != k_date2.to_cache_key()

    cache.set(k_se_upper, {"answer": "A"}, status=AnswerStatus.ANSWERED)
    cache.set(k_c2, {"answer": "B"}, status=AnswerStatus.ANSWERED)
    # Access k_se_upper to mark MRU; inserting k_date2 should evict k_c2 (LRU)
    assert cache.get(k_se_upper) == {"answer": "A"}
    cache.set(k_date2, {"answer": "C"}, status=AnswerStatus.ANSWERED)
    assert cache.get(k_c2) is None
    assert cache.get(k_se_upper) == {"answer": "A"}
    assert cache.metrics["evictions"] == 1

    # Advance fake clock past TTL -> expires cleanly
    now[0] += 31.0
    assert cache.get(k_se_upper) is None
    assert cache.metrics["expirations"] >= 1


async def test_f02_cache_singleflight_does_not_poison_on_leader_error():
    cache = VersionedAnswerCache(max_entries=10, default_ttl_seconds=60.0)
    ki = CacheKeyInputs("SIM-101", "uit", ("uit",), "2026-12-05", "normal", "c1", "r1", "g1", "p1")

    async def failing_compute():
        await asyncio.sleep(0.01)
        raise RuntimeError("transient boom")

    with pytest.raises(RuntimeError, match="transient boom"):
        await cache.get_or_compute_singleflight(ki, failing_compute)
    # Must NOT have cached or left dangling inflight future
    assert cache.get(ki) is None

    calls = 0

    async def ok_compute():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return {"answer": "verified"}, AnswerStatus.ANSWERED, False

    r1, r2 = await asyncio.gather(
        cache.get_or_compute_singleflight(ki, ok_compute),
        cache.get_or_compute_singleflight(ki, ok_compute),
    )
    assert calls == 1
    assert r1[0] == {"answer": "verified"}
    assert r2[0] == {"answer": "verified"}


def test_f03_typed_retrieval_missing_index_bad_dim_empty_chunk():
    """F03: Missing index always returns 3-tuple; empty chunk text never sets found_relevant=True."""
    legacy_retrieval.dbs["uit"] = {"index": None, "chunks": [], "status": "unavailable"}
    ctx, srcs, found = legacy_retrieval.search_vector_db([1.0, 0.0], "uit")
    assert (ctx, srcs, found) == ("", [], False)

    # Load a tiny synthetic index with 1 empty-text chunk and 1 valid chunk
    vecs = l2_normalize(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32))
    idx = FlatVectorIndex(vecs, ["legacy:uit:0000", "legacy:uit:0001"], metric="l2_squared")
    legacy_retrieval.dbs["uit"] = {
        "index": idx,
        "chunks": [
            {"text": "   ", "metadata": {"url": "https://www.uit.edu.vn/empty"}},
            {"text": "Nội dung thật chứa link giả https://evil.invalid/phish", "metadata": {"url": "https://www.uit.edu.vn/real"}},
        ],
        "status": "ok",
    }
    # Query closest to empty chunk with top_k=1 -> MUST return found_relevant=False
    ctx_e, srcs_e, found_e = legacy_retrieval.search_vector_db([1.0, 0.0, 0.0], "uit", top_k=1)
    assert found_e is False
    assert ctx_e == ""

    # Wrong dimension returns INCOMPATIBLE cleanly (no crash)
    res_bad, _, _ = legacy_retrieval.search_vector_db_typed([1.0, 0.0], "uit")
    assert res_bad.status == RetrievalStatus.INCOMPATIBLE

    # F05: Provenance uses metadata.url, NEVER outgoing prose URL https://evil.invalid/phish
    # AND does not mutate original metadata dict
    orig_meta = {"url": "https://www.uit.edu.vn/real"}
    legacy_retrieval.dbs["uit"]["chunks"][1]["metadata"] = orig_meta
    res_ok, ctx_ok, srcs_ok = legacy_retrieval.search_vector_db_typed([0.0, 1.0, 0.0], "uit", top_k=1)
    assert res_ok.status == RetrievalStatus.OK
    assert len(srcs_ok) == 1
    assert srcs_ok[0]["url"] == "https://www.uit.edu.vn/real"
    assert "source_type" not in orig_meta  # no in-place mutation


def test_f04_role_separated_embeddings_and_no_silent_key_fallback():
    """F04: Separate RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY roles, caching, no silent fallback."""
    seen_calls: List[tuple[str, str]] = []

    def fake_factory(api_key, model_id, text, task_type):
        seen_calls.append((api_key, task_type))
        v = np.zeros(8, dtype=np.float32)
        v[0 if task_type == "RETRIEVAL_DOCUMENT" else 1] = 1.0
        return v

    ecache = EmbeddingCache()
    emb = GeminiEmbedder(api_key="AIzaDummyKey123456789012345", dim=8, cache=ecache, client_factory=fake_factory)
    doc_v = emb.embed_documents(["UIT 2006"])[0]
    qry_v = emb.embed_query("UIT 2006")
    # Same text with different roles MUST NOT share cache entry and MUST use distinct task_type
    assert seen_calls == [
        ("AIzaDummyKey123456789012345", "RETRIEVAL_DOCUMENT"),
        ("AIzaDummyKey123456789012345", "RETRIEVAL_QUERY"),
    ]
    assert not np.allclose(doc_v, qry_v)
    # Second identical query hits cache (no extra factory call)
    _ = emb.embed_query("UIT 2006")
    assert len(seen_calls) == 2

    # Groq key MUST be rejected (no silent substitution to server key)
    with pytest.raises(ProviderUnavailableError):
        GeminiEmbedder(api_key="gsk_fake_groq_key_12345")


def test_dense_retriever_rejects_mixed_embedding_spaces():
    """F04/F06: Never mix incompatible embedding models/dimensions."""
    chunks = [_make_chunk("c1", "Khoa CNPM"), _make_chunk("c2", "UIT 2006")]
    emb64 = DeterministicFixtureEmbedder(dim=64)
    emb32 = DeterministicFixtureEmbedder(dim=32)
    vecs = emb64.embed_documents([c.text for c in chunks])
    idx = FlatVectorIndex(vecs, [c.chunk_id for c in chunks], metric="ip", require_unit_norm=True)

    retriever_bad = DenseRetriever(
        chunks=chunks,
        vector_index=idx,
        index_fingerprint=emb64.describe(),
        embedder=emb32,
    )
    plan = QueryPlan(
        query_id="q1",
        original_text="Khoa CNPM",
        normalized_text="Khoa CNPM",
        scope_effective=["uit"],
        as_of_date="2026-12-05",
    )
    res = retriever_bad.search(plan, k=2)
    assert res.status == RetrievalStatus.INCOMPATIBLE
    assert "dim_mismatch" in (res.reason_code or "")


def test_bm25_hand_calculation_and_exact_code_matching():
    """Verify BM25Okapi formula against exact hand calculation + Vietnamese codes/ties."""
    # 3 short docs
    chunks = [
        _make_chunk("c1", "SE114 nhập môn ứng dụng di động"),
        _make_chunk("c2", "CS114 máy học ứng dụng"),
        _make_chunk("c3", "SE114 đồ án ứng dụng SE114"),
    ]
    bm25 = BM25Retriever(chunks, k1=1.5, b=0.75, tokenizer_name="canonical", include_title=False)

    # Hand-calc for single-term query "se114":
    # N=3, df("se114")=2 -> IDF = log(1 + (3 - 2 + 0.5)/(2 + 0.5)) = log(1 + 1.5/2.5) = log(1.6)
    # lengths: c1=7, c2=5, c3=6 -> avgdl = 6.0
    idf = math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))
    k1, b, avgdl = 1.5, 0.75, 6.0
    expected_c1 = idf * (1 * (k1 + 1)) / (1 + k1 * (1 - b + b * (7 / avgdl)))
    expected_c3 = idf * (2 * (k1 + 1)) / (2 + k1 * (1 - b + b * (6 / avgdl)))

    res = bm25.search_text("SE114", k=5)
    assert res.status == RetrievalStatus.OK
    assert [c.chunk_id for c in res.candidates] == ["c3", "c1"]
    assert res.candidates[0].raw_score == pytest.approx(expected_c3, rel=1e-6)
    assert res.candidates[1].raw_score == pytest.approx(expected_c1, rel=1e-6)

    # Zero-match query returns EMPTY (never arbitrary docs)
    empty_res = bm25.search_text("zzzz_nonexistent_token_999", k=5)
    assert empty_res.status == RetrievalStatus.EMPTY
    assert empty_res.candidates == []


def test_tfidf_and_rrf_hand_calculation_and_tie_break():
    chunks = [
        _make_chunk("c1", "Quy chế học vụ K18 môn SE114"),
        _make_chunk("c2", "Lịch sử thành lập UIT năm 2006"),
        _make_chunk("c3", "Chương trình đào tạo Kỹ thuật Phần mềm SE114"),
    ]
    tfidf = TfidfSubwordRetriever(chunks)
    r_tf = tfidf.search_text("mon SE114", k=3)
    assert r_tf.status == RetrievalStatus.OK
    assert r_tf.candidates[0].chunk_id in {"c1", "c3"}

    # Exact RRF hand calculation (k=60):
    arm_a = RetrievalResult(
        status=RetrievalStatus.OK,
        retriever_id="arm_a",
        candidates=[
            Candidate(chunk_id="c2", doc_id="d2", version_id="v2", retriever="arm_a", rank=1, raw_score=5.0, score_type="bm25"),
            Candidate(chunk_id="c1", doc_id="d1", version_id="v1", retriever="arm_a", rank=2, raw_score=4.0, score_type="bm25"),
        ],
    )
    arm_b = RetrievalResult(
        status=RetrievalStatus.OK,
        retriever_id="arm_b",
        candidates=[
            Candidate(chunk_id="c1", doc_id="d1", version_id="v1", retriever="arm_b", rank=1, raw_score=0.9, score_type="cosine"),
            Candidate(chunk_id="c2", doc_id="d2", version_id="v2", retriever="arm_b", rank=2, raw_score=0.8, score_type="cosine"),
            Candidate(chunk_id="c3", doc_id="d3", version_id="v3", retriever="arm_b", rank=3, raw_score=0.7, score_type="cosine"),
        ],
    )
    fused = reciprocal_rank_fusion([arm_a, arm_b], rrf_k=60, top_k=5)
    # c1 and c2 both have exact score 1/61 + 1/62 -> tie broken by chunk_id ascending ('c1' < 'c2')
    expected_tie = (1.0 / 61.0) + (1.0 / 62.0)
    assert [c.chunk_id for c in fused.candidates] == ["c1", "c2", "c3"]
    assert fused.candidates[0].raw_score == pytest.approx(expected_tie, rel=1e-9)
    assert fused.candidates[1].raw_score == pytest.approx(expected_tie, rel=1e-9)
    assert fused.candidates[2].raw_score == pytest.approx(1.0 / 63.0, rel=1e-9)


def test_f10_prompt_has_no_hardcoded_leadership_or_official_affiliation():
    assert "Nguyễn Tấn Trần Minh Khang" not in SYSTEM_PROMPT_V2
    assert "KHÔNG phải trợ lý chính thức" in SYSTEM_PROMPT_V2


def test_f15_fixed_sanitize_no_longer_flags_legit_answer():
    legit = "Năm 2006, rất tiếc cơ sở vật chất ban đầu còn nhiều khó khăn nhưng trường vẫn thành lập."
    assert is_error_response(legit) is False
    assert is_error_response(legit, status="answered") is False
    assert is_error_response(legit, status="error") is True
    assert is_error_response("") is True


def test_f01_legacy_rag_wrapper_bypasses_cache_with_history(monkeypatch):
    """End-to-end check on fixed legacy rag.generate_answer wrapper."""
    from app.services import cache as cache_svc

    cache_svc.answer_cache.clear()
    calls = []

    def fake_embed(text, api_key="", **kwargs):
        return np.array([1.0, 0.0], dtype=np.float32)

    def fake_search(vec, scope, top_k=None):
        return "UIT thành lập năm 2006.", [{"url": "https://www.uit.edu.vn", "title": "UIT", "source_type": "local"}], True

    def fake_llm(**kwargs):
        calls.append(kwargs.get("conversation_history"))
        hist = kwargs.get("conversation_history")
        return {"answer": f"hist={len(hist) if hist else 0}", "suggestions": []}

    monkeypatch.setattr(legacy_rag, "embed_query", fake_embed)
    monkeypatch.setattr(legacy_rag, "search_vector_db", fake_search)
    monkeypatch.setattr(legacy_rag, "generate_text", fake_llm)

    # First stateless call caches
    r_stateless = legacy_rag.generate_answer("Học phí bao nhiêu?", current_scope="uit", conversation_history=None)
    assert r_stateless["answer"] == "hist=0"
    # Second stateless call hits cache (no extra LLM call)
    r_stateless2 = legacy_rag.generate_answer("Học phí bao nhiêu?", current_scope="uit", conversation_history=None)
    assert r_stateless2["answer"] == "hist=0"
    assert len(calls) == 1

    # Third call WITH history MUST bypass cache and invoke LLM!
    r_hist = legacy_rag.generate_answer(
        "Học phí bao nhiêu?",
        current_scope="uit",
        conversation_history=[{"question": "Ngành CNPM?", "answer": "Khoa CNPM..."}],
    )
    assert r_hist["answer"] == "hist=1"
    assert len(calls) == 2
