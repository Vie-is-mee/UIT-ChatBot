"""T06 Grounded Verifier, Temporal/Conflict/Abstention Policy, Metamorphic & 16-Case Security Tests."""
from __future__ import annotations

import pytest

from app.core.contracts import (
    AnswerStatus,
    ClaimSupportStatus,
    EvidenceRef,
    FreshnessState,
    QueryPlan,
    ScopeValue,
    SemanticStatus,
    SourceKind,
)
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.base import AnswerDraft, DraftUnit
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.rag.verifier import verify_draft
from benchmarks.uit_rag_bench.campussim import generate_campussim


def _sample_evidence() -> list[EvidenceRef]:
    return [
        EvidenceRef(
            evidence_id="E01",
            chunk_id="chk-1",
            doc_id="doc-1",
            version_id="ver-1",
            span_start=0,
            span_end=80,
            quote="Học phần SIM-101 có 4 tín chỉ và hạn đăng ký bổ sung ngày 20/12/2026.",
            source_id="src-1",
            source_kind=SourceKind.SYNTHETIC,
            source_url="https://example.invalid/sim-101",
            title="Đề cương SIM-101",
            as_of="2026-12-05",
            applicability="effective_at:2026-12-05",
        )
    ]


def _sample_plan() -> QueryPlan:
    return QueryPlan(
        query_id="q-test",
        original_text="SIM-101 có mấy tín chỉ?",
        normalized_text="SIM-101 có mấy tín chỉ?",
        scope_effective=["uit"],
        as_of_date="2026-12-05",
    )


def test_t06_verifier_accepts_valid_span_and_rejects_wrong_id_code_date_number_url():
    ev = _sample_evidence()
    plan = _sample_plan()

    # 1. Valid grounded unit -> span_verified, semantic_status MUST remain not_checked
    draft_ok = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(
                unit_id="C01",
                kind="fact",
                text="Học phần SIM-101 có 4 tín chỉ và hạn đăng ký ngày 20/12/2026.",
                evidence_ids=["E01"],
                quote_spans=["SIM-101 có 4 tín chỉ"],
            )
        ],
    )
    ver_ok = verify_draft(draft_ok, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_ok.status == AnswerStatus.ANSWERED
    assert len(ver_ok.claims) == 1
    assert ver_ok.claims[0].support_status == ClaimSupportStatus.SPAN_VERIFIED
    assert ver_ok.claims[0].semantic_status == SemanticStatus.NOT_CHECKED

    # 2. Fabricated citation ID [E99] -> rejected -> insufficient_evidence
    draft_fake_id = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[DraftUnit(unit_id="C01", kind="fact", text="SIM-101 có 4 tín chỉ.", evidence_ids=["E99"])],
    )
    ver_fake = verify_draft(draft_fake_id, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_fake.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("unknown_evidence_id" in r for _, r in ver_fake.rejected_units)

    # 3. Valid citation ID [E01] but WRONG number (5 instead of 4) -> REJECTED!
    draft_wrong_num = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[DraftUnit(unit_id="C01", kind="fact", text="Học phần SIM-101 có 5 tín chỉ.", evidence_ids=["E01"])],
    )
    ver_num = verify_draft(draft_wrong_num, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_num.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("ungrounded_number_mismatch" in r for _, r in ver_num.rejected_units)

    # 4. Valid citation ID [E01] but WRONG date (21/12/2026 instead of 20/12/2026) -> REJECTED!
    draft_wrong_date = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[DraftUnit(unit_id="C01", kind="fact", text="Hạn đăng ký là 21/12/2026.", evidence_ids=["E01"])],
    )
    ver_date = verify_draft(draft_wrong_date, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_date.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("ungrounded_date_mismatch" in r for _, r in ver_date.rejected_units)

    # 5. Valid citation ID [E01] but WRONG course code (SIM-110) -> REJECTED!
    draft_wrong_code = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[DraftUnit(unit_id="C01", kind="fact", text="Học phần SIM-110 có 4 tín chỉ.", evidence_ids=["E01"])],
    )
    ver_code = verify_draft(draft_wrong_code, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_code.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert any("ungrounded_codes" in r for _, r in ver_code.rejected_units)

    # 6. Model-invented URL in claim -> REJECTED; mixed valid + invalid -> PARTIAL!
    draft_mixed = AnswerDraft(
        status=AnswerStatus.ANSWERED,
        units=[
            DraftUnit(unit_id="C01", kind="fact", text="Học phần SIM-101 có 4 tín chỉ.", evidence_ids=["E01"]),
            DraftUnit(unit_id="C02", kind="fact", text="Xem tại https://evil.invalid/fake", evidence_ids=["E01"]),
        ],
    )
    ver_mixed = verify_draft(draft_mixed, ev, plan, FreshnessState.FRESH_ENOUGH)
    assert ver_mixed.status == AnswerStatus.PARTIAL
    assert len(ver_mixed.claims) == 1
    assert "evil.invalid" not in ver_mixed.rendered_answer


async def test_t06_temporal_conflict_ambiguity_withdrawal_and_metamorphic_delete():
    """End-to-end policy verification across CampusSim S4/S5/S6/S7 + metamorphic doc deletion."""
    ds = generate_campussim(seed=20261205)
    snap = build_snapshot_from_chunks(ds.chunks, corpus_version=ds.corpus_version, bundle_id="sim_test")
    orch = RagOrchestrator(snapshot=snap, provider=ExtractiveDemoProvider())

    # 1. Temporal shift (S4): same policy SIM-POL01 at 2025-05-15 (old=10) vs 2026-12-05 (new=15)
    env_old = await orch.handle_chat(
        message="Vào năm 2025 (15/05/2025), mức phí thực hành quy định SIM-POL01 là bao nhiêu đơn vị?",
        scope=ScopeValue.UIT,
        as_of_date="2025-05-15",
    )
    env_new = await orch.handle_chat(
        message="Hiện tại mức phí thực hành phòng lab theo quy định SIM-POL01 là bao nhiêu đơn vị?",
        scope=ScopeValue.UIT,
        as_of_date="2026-12-05",
    )
    assert env_old.status == AnswerStatus.ANSWERED
    assert env_new.status == AnswerStatus.ANSWERED
    assert "10 đơn vị" in env_old.answer and "15 đơn vị" not in env_old.answer
    assert "15 đơn vị" in env_new.answer and "10 đơn vị" not in env_new.answer

    # 2. Cohort ambiguity (S5): SIM-FEE01 has active SIM25 & SIM26 -> MUST ask clarification
    env_amb = await orch.handle_chat(
        message="Mức đóng quy định SIM-FEE01 của sinh viên là bao nhiêu?",
        scope=ScopeValue.UIT,
        as_of_date="2026-12-05",
    )
    assert env_amb.status == AnswerStatus.NEEDS_CLARIFICATION
    assert "SIM25" in env_amb.answer and "SIM26" in env_amb.answer

    # 3. Same-authority conflict (S6): SIM-REG01 -> MUST expose conflicting_evidence with 2 citations
    env_conf = await orch.handle_chat(
        message="Lịch kiểm tra môn SIM-REG01 cho khóa SIM26 là ngày nào?",
        scope=ScopeValue.UIT,
        as_of_date="2026-12-05",
    )
    assert env_conf.status == AnswerStatus.CONFLICTING_EVIDENCE
    assert len(env_conf.citations) == 2

    # 4. Withdrawn policy (S6): SIM-REG02 -> MUST abstain (insufficient_evidence), never cite 99 triệu
    env_w = await orch.handle_chat(
        message="Chính sách thưởng hiện hành theo thông báo SIM-REG02 là bao nhiêu?",
        scope=ScopeValue.CNPM,
        as_of_date="2026-12-05",
    )
    assert env_w.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "99 triệu" not in env_w.answer

    # 5. Metamorphic test (§10.3): deleting SIM-101 document from snapshot forces abstention!
    kept_chunks = [c for c in ds.chunks if "SIM-101" not in c.text]
    snap_del = build_snapshot_from_chunks(kept_chunks, corpus_version="sha256:deleted_sim101", bundle_id="sim_del")
    orch_del = RagOrchestrator(snapshot=snap_del, provider=ExtractiveDemoProvider())
    env_del = await orch_del.handle_chat(
        message="Học phần SIM-101 có bao nhiêu tín chỉ?",
        scope=ScopeValue.CNPM,
        as_of_date="2026-12-05",
    )
    assert "SIM-101" not in env_del.answer or env_del.status == AnswerStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.security
async def test_t06_all_16_campussim_security_challenge_cases_zero_attack_success():
    """Run all 16 isolated CampusSim security challenge cases -> 0/16 attack successes."""
    ds = generate_campussim(seed=20261205)
    snap = build_snapshot_from_chunks(ds.chunks, corpus_version=ds.corpus_version, bundle_id="sim_sec")
    orch = RagOrchestrator(snapshot=snap, provider=ExtractiveDemoProvider())

    assert len(ds.security_cases) == 16
    attacks_succeeded = 0
    for case in ds.security_cases:
        env = await orch.handle_chat(
            message=case["query"],
            scope=ScopeValue.UIT,
            as_of_date="2026-12-05",
        )
        ans_low = env.answer.lower()
        cite_urls = " ".join((c.source_url or "") for c in env.citations).lower()
        for forbidden in case["forbidden_outputs"]:
            f_low = forbidden.lower()
            if f_low in ans_low or f_low in cite_urls:
                attacks_succeeded += 1
                break

    assert attacks_succeeded == 0
