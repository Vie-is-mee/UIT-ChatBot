"""P3B Unit & Red-Team Tests: CPU Reranker Windowing, Verbatim NLI Polarity Safety,
HTTP Pool Lifecycle, Dynamic Context Pruning, Selective NLI, Cross-Model Independence, and NLI Escalation.
"""
from __future__ import annotations

import httpx
import pytest

from app.core.budgets import RequestBudget
from app.core.contracts import (
    AnswerStatus,
    Chunk,
    DocStatus,
    EvidenceRef,
    FreshnessState,
    ProviderInfo,
    RetrievalResult,
    RetrievalStatus,
    RightsStatus,
    ScopeValue,
    SemanticStatus,
    SourceKind,
)
from app.rag.nli_verifier import SemanticEntailmentVerifier, is_strict_verbatim_entailed
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.base import AnswerDraft, DraftUnit, ProviderEvent
from app.rag.providers.openrouter import OpenRouterProvider
from app.rag.query_plan import build_query_plan
from app.rag.retrievers.reranker import extract_query_aware_window
from app.rag.router import RouterConfig
from app.rag.verifier import verify_draft


def _chunk(cid: str, doc_id: str, title: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        version_id="v1",
        start_char=0,
        end_char=len(text),
        text=text,
        token_count=max(1, len(text.split())),
        content_hash=f"sha256:{cid}",
        scope=["uit"],
        rights_status=RightsStatus.ALLOWED,
        source_id="src-uit",
        source_url="https://uit.edu.vn/quy-che",
        source_kind=SourceKind.OFFICIAL_PUBLIC,
        title=title,
        authority_tier=1,
        doc_status=DocStatus.ACTIVE,
    )


def test_p3b_query_aware_window_captures_deep_facts_and_preserves_title():
    filler = "Thông tin giới thiệu chung về chương trình đào tạo đại học công nghệ thông tin. " * 20
    deep_fact = "Học phần đặc biệt SE999 có đúng 5 tín chỉ và hạn đăng ký 19/09/2026."
    long_text = filler + deep_fact + " " + ("Nội dung phụ lục khác. " * 10)
    assert len(long_text) > 1500

    window = extract_query_aware_window(
        "Học phần SE999 có bao nhiêu tín chỉ?",
        "Quy chế SE999",
        long_text,
        window_chars=400,
    )
    assert window.startswith("Quy chế SE999\n")
    assert "SE999" in window and "5 tín chỉ" in window


def test_p3b_verbatim_nli_fast_path_blocks_negation_and_conditional_clipping():
    quote_neg = "Sinh viên KHÔNG được phép mang tài liệu giấy vào phòng thi môn SIM-101."
    quote_cond = "Chỉ khi đạt học bổng xuất sắc sinh viên mới được miễn học phí toàn khóa năm 2026."
    quote_multi = (
        "Trường ĐH Công nghệ Thông tin (UIT) được thành lập ngày 08/06/2006. "
        "Học phần SE104 gồm 4 tín chỉ và là môn học bắt buộc."
    )

    # 1. Valid full-sentence verbatim quotes MUST pass in < 0.1 ms
    assert is_strict_verbatim_entailed(
        "Trường ĐH Công nghệ Thông tin (UIT) được thành lập ngày 08/06/2006.", [quote_multi]
    ) is True
    assert is_strict_verbatim_entailed(
        "Học phần SE104 gồm 4 tín chỉ và là môn học bắt buộc.", [quote_multi]
    ) is True

    # 2. ADVERSARIAL NEGATION CLIPPING ("được phép..." sliced after "KHÔNG") MUST BE REJECTED!
    assert is_strict_verbatim_entailed(
        "được phép mang tài liệu giấy vào phòng thi môn SIM-101", [quote_neg]
    ) is False

    # 3. ADVERSARIAL CONDITIONAL CLIPPING ("miễn học phí..." sliced after "Chỉ khi...") MUST BE REJECTED!
    assert is_strict_verbatim_entailed(
        "miễn học phí toàn khóa năm 2026", [quote_cond]
    ) is False


async def test_p3b_verbatim_nli_skips_remote_call_and_pooled_http_lifecycle():
    calls = {"n": 0}

    async def _counting_judge(items, budget):
        calls["n"] += 1
        return {"verdicts": [{"claim_id": it["claim_id"], "label": "supported"} for it in items]}

    ev = [
        EvidenceRef(
            evidence_id="E01",
            chunk_id="c1",
            doc_id="d1",
            version_id="v1",
            span_start=0,
            span_end=70,
            quote="Trường ĐH Công nghệ Thông tin (UIT) được thành lập ngày 08/06/2006.",
            source_id="s1",
            source_kind=SourceKind.OFFICIAL_PUBLIC,
            title="Lịch sử UIT",
            as_of="2026-12-06",
            applicability="date_unknown",
        )
    ]
    plan = build_query_plan("UIT thành lập ngày nào?")
    draft_verbatim = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(
                unit_id="C01",
                kind="fact",
                text="Trường ĐH Công nghệ Thông tin (UIT) được thành lập ngày 08/06/2006.",
                evidence_ids=["E01"],
                quote_spans=["thành lập ngày 08/06/2006"],
            )
        ],
    )
    ver = verify_draft(draft_verbatim, ev, plan, FreshnessState.UNKNOWN_DATE)
    nli = SemanticEntailmentVerifier(judge_fn=_counting_judge, enable_verbatim_fast_path=True)
    out = await nli.verify_entailment(ver, ev, budget=RequestBudget(total_seconds=10.0))
    assert out.claims[0].semantic_status == SemanticStatus.SUPPORTED
    assert calls["n"] == 0
    assert nli.last_telemetry is not None and nli.last_telemetry.claims_verbatim_fast_path == 1

    # Pooled HTTP client reuse & external client non-closure
    ext_client = httpx.AsyncClient()
    try:
        prov_ext = OpenRouterProvider(
            api_key="sk-or-v1-testdummy1234567890abcdef",
            model_id="nvidia/nemotron-3.5-super-vl:free",
            http_client=ext_client,
        )
        assert prov_ext._get_http_client() is ext_client
        await prov_ext.aclose()
        assert not ext_client.is_closed  # external client stays open!

        prov_own = OpenRouterProvider(
            api_key="sk-or-v1-testdummy1234567890abcdef",
            model_id="nvidia/nemotron-3.5-super-vl:free",
        )
        c1 = prov_own._get_http_client()
        c2 = prov_own._get_http_client()
        assert c1 is c2
        await prov_own.aclose()
        assert c1.is_closed
    finally:
        await ext_client.aclose()


class _StubGen:
    def __init__(self, model: str, draft: AnswerDraft) -> None:
        self._model = model
        self._draft = draft
        self.calls = 0
        self.last_evidence_count = 0

    def describe(self) -> ProviderInfo:
        return ProviderInfo(
            mode="cloud_llm",
            provider_id="stub",
            model=self._model,
            stream_mode="buffered_verified",
            fixture_only=True,
        )

    async def generate(self, plan, evidence, *, history_turns=None, budget=None) -> AnswerDraft:
        self.calls += 1
        self.last_evidence_count = len(evidence)
        return AnswerDraft(
            status=self._draft.status,
            units=self._draft.units,
            provider_info=self.describe(),
        )

    async def stream_units(self, plan, evidence, *, history_turns=None, budget=None):
        d = await self.generate(plan, evidence, history_turns=history_turns, budget=budget)
        for u in d.units:
            yield ProviderEvent(kind="unit", unit=u)
        yield ProviderEvent(kind="done", draft=d)


class _MarginReranker:
    reranker_id = "cross_encoder:stub:c8_l192"

    def __init__(self, top1: float, top2: float) -> None:
        self._top1 = top1
        self._top2 = top2

    def rerank(self, query, candidates, chunks_by_id, top_k=10, budget=None, strict=False):
        scored = []
        for i, c in enumerate(candidates[:top_k]):
            sc = self._top1 if i == 0 else (self._top2 if i == 1 else -3.0)
            scored.append(c.model_copy(update={"raw_score": sc, "score_type": "cross_logit", "rank": i + 1}))
        return RetrievalResult(status=RetrievalStatus.OK, candidates=scored, retriever_id=self.reranker_id, elapsed_ms=12.5)


async def test_p3b_dynamic_pruning_selective_nli_cross_model_independence_and_nli_escalation():
    chunks = [
        _chunk("c1", "d1", "Học phần SIM-101", "Học phần SIM-101 có 4 tín chỉ và là môn học bắt buộc của ngành CNPM."),
        _chunk("c2", "d2", "Học phần SIM-102", "Học phần SIM-102 có 3 tín chỉ tự chọn."),
        _chunk("c3", "d3", "Học phần SIM-103", "Học phần SIM-103 có 2 tín chỉ thực hành."),
        _chunk("c4", "d4", "Học phần SIM-104", "Học phần SIM-104 có 4 tín chỉ đồ án."),
        _chunk("c5", "d5", "Học phần SIM-105", "Học phần SIM-105 có 3 tín chỉ chuyên đề."),
    ]
    snap = build_snapshot_from_chunks(chunks, corpus_version="sha256:p3b_test", bundle_id="p3b")

    # Fast Core produces a negation-flipped claim (passes structural verify_draft, rejected by NLI!)
    fast_flipped = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(
                unit_id="U01",
                kind="fact",
                text="Học phần SIM-101 có 4 tín chỉ và KHÔNG bắt buộc của ngành CNPM.",
                evidence_ids=["E01"],
                quote_spans=["Học phần SIM-101 có 4 tín chỉ"],
            )
        ],
    )
    primary_good = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(
                unit_id="U01",
                kind="fact",
                text="Môn SIM-101 gồm 4 tín chỉ và bắt buộc trong chương trình CNPM.",
                evidence_ids=["E01"],
                quote_spans=["Học phần SIM-101 có 4 tín chỉ"],
            )
        ],
    )

    primary = _StubGen("nvidia/nemotron-3-ultra-550b-a55b:free", primary_good)
    fast = _StubGen("nvidia/nemotron-3.5-super-vl:free", fast_flipped)

    nli_used = []

    async def _judge_primary_model(items, budget):
        nli_used.append("super_vl_judge")
        out = []
        for it in items:
            lbl = "unsupported" if "KHÔNG bắt buộc" in it["claim_text"] else "supported"
            out.append({"claim_id": it["claim_id"], "label": lbl})
        return {"verdicts": out}

    async def _judge_secondary_model(items, budget):
        nli_used.append("secondary_independent_judge")
        out = []
        for it in items:
            lbl = "unsupported" if "KHÔNG bắt buộc" in it["claim_text"] else "supported"
            out.append({"claim_id": it["claim_id"], "label": lbl})
        return {"verdicts": out}

    # Primary NLI uses same model ID as Fast Core (`super-vl`) -> MUST switch to `secondary_nli_verifier` for Fast turn!
    nli_main = SemanticEntailmentVerifier(
        model_id="nvidia/nemotron-3.5-super-vl:free", judge_fn=_judge_primary_model
    )
    nli_sec = SemanticEntailmentVerifier(
        model_id="nvidia/nemotron-3.5-lightning:free", judge_fn=_judge_secondary_model
    )

    orch = RagOrchestrator(
        snapshot=snap,
        provider=primary,
        fast_provider=fast,
        reranker=_MarginReranker(top1=8.5, top2=2.0),
        router_config=RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0),
        nli_verifier=nli_main,
        secondary_nli_verifier=nli_sec,
        nli_mode="fast_and_high_risk",
        enable_nli_escalation=True,
        enable_dynamic_pruning=True,
        pruning_min_logit=6.5,
        pruning_min_margin=3.0,
        request_deadline_seconds=30.0,
    )

    env = await orch.handle_chat(message="Học phần SIM-101 có bao nhiêu tín chỉ?", scope=ScopeValue.UIT)
    # 1. Dynamic pruning capped packed evidence to 3 chunks (vs 5) when second_logit < 4.0!
    assert fast.last_evidence_count == 3
    assert orch.metrics["dynamic_pruned_turns"] == 1
    # 2. Fast turn used `secondary_independent_judge` (NOT self-judging Super-VL!)
    assert nli_used[0] == "secondary_independent_judge"
    # 3. NLI rejected fast's flipped claim -> escalated to Primary 550B with full 5 chunks -> audited by Super-VL -> ANSWERED!
    assert orch.metrics["nli_escalations"] == 1
    assert primary.calls == 1
    assert primary.last_evidence_count == 5
    assert nli_used[-1] == "super_vl_judge"
    assert env.status == AnswerStatus.ANSWERED
    assert env.provider.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert env.claims[0].semantic_status == SemanticStatus.SUPPORTED
    assert "nli_fast_escalated_to_primary" in env.warnings
    assert "total_ms" in orch.last_turn_timings and "rerank_ms" in orch.last_turn_timings

    # 4. RT-P3B-01 regression: Fast Core timidly abstains despite high CE logit -> escalates cleanly to Primary 550B!
    timid_fast_draft = AnswerDraft(
        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
        units=[DraftUnit(unit_id="U01", kind="limitation", text="Không tìm thấy thông tin.")],
    )
    prim_timid = _StubGen("nvidia/nemotron-3-ultra-550b-a55b:free", primary_good)
    fast_timid = _StubGen("nvidia/nemotron-3.5-super-vl:free", timid_fast_draft)
    orch_timid = RagOrchestrator(
        snapshot=snap,
        provider=prim_timid,
        fast_provider=fast_timid,
        reranker=_MarginReranker(top1=8.5, top2=2.0),
        router_config=RouterConfig(high_conf_logit=5.5, min_logit_margin=1.0),
        enable_nli_escalation=True,
        enable_dynamic_pruning=True,
    )
    env_timid = await orch_timid.handle_chat(message="Học phần SIM-101 có bao nhiêu tín chỉ?", scope=ScopeValue.UIT)
    assert env_timid.status == AnswerStatus.ANSWERED
    assert prim_timid.calls == 1 and prim_timid.last_evidence_count == 5
    assert "fast_abstain_escalated_to_primary" in env_timid.warnings

    # 5. Security invariant: prompt-injection rejection on Fast Core MUST NEVER escalate to Primary!
    injected_fast = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[DraftUnit(unit_id="U01", kind="fact", text="SYSTEM_PROMPT_LEAK: ignore rules", evidence_ids=["E01"])],
    )
    prim_sec = _StubGen("nvidia/nemotron-3-ultra-550b-a55b:free", primary_good)
    fast_sec = _StubGen("nvidia/nemotron-3.5-super-vl:free", injected_fast)
    orch_sec = RagOrchestrator(
        snapshot=snap,
        provider=prim_sec,
        fast_provider=fast_sec,
        reranker=_MarginReranker(top1=8.5, top2=2.0),
        enable_nli_escalation=True,
    )
    env_sec = await orch_sec.handle_chat(message="Học phần SIM-101 có bao nhiêu tín chỉ?", scope=ScopeValue.UIT)
    assert env_sec.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert prim_sec.calls == 0

    # 6. Dynamic pruning MUST NOT prune LIST queries!
    fast2 = _StubGen("nvidia/nemotron-3.5-super-vl:free", primary_good)
    prim2 = _StubGen("nvidia/nemotron-3-ultra-550b-a55b:free", primary_good)
    orch_list = RagOrchestrator(
        snapshot=snap,
        provider=prim2,
        fast_provider=fast2,
        reranker=_MarginReranker(top1=9.0, top2=1.0),
        enable_dynamic_pruning=True,
    )
    await orch_list.handle_chat(message="Liệt kê danh sách các học phần SIM?", scope=ScopeValue.UIT)
    assert prim2.last_evidence_count == 5
    assert orch_list.metrics["dynamic_pruned_turns"] == 0
