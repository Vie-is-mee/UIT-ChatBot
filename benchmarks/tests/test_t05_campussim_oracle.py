"""T05 CampusSim-RAG Determinism, Split Isolation, D1 Domain Pilot, and Independent Oracle Tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import settings
from app.ingestion.migrate_legacy import migrate_legacy_corpus
from app.ingestion.registry import SourceRegistry
from benchmarks.uit_rag_bench.campussim import generate_campussim, write_campussim_dataset
from benchmarks.uit_rag_bench.domain_pilot import build_domain_pilot_dataset
from benchmarks.uit_rag_bench.scorer import score_end_to_end_run

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_campussim_seed_replay_byte_identical_and_zero_leakage(tmp_path: Path):
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    m1 = write_campussim_dataset(d1, seed=20261205)
    m2 = write_campussim_dataset(d2, seed=20261205)

    assert m1["total_families"] == 48
    assert m1["dev_families"] == 16
    assert m1["test_families"] == 32
    assert m1["dev_test_family_overlap"] == 0
    assert m1["security_cases"] == 16
    assert m1["file_sha256"] == m2["file_sha256"]

    for fname in ("corpus_chunks.jsonl", "queries.jsonl", "gold.jsonl", "qrels.jsonl", "security_cases.jsonl"):
        assert (d1 / fname).read_bytes() == (d2 / fname).read_bytes()

    # Verify public queries.jsonl has ZERO gold / answerability leakage
    for line in (d1 / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert "answerability" not in row
        assert "acceptable_claims" not in row
        assert "forbidden_claims" not in row
        assert "required_evidence_groups" not in row


def test_oracle_rejects_deliberately_wrong_answers_and_missing_groups(tmp_path: Path):
    """Spec §10.3: Independent oracle MUST fail wrong numbers, wrong dates, false answers, unhandled conflicts."""
    ds_dir = tmp_path / "ds"
    write_campussim_dataset(ds_dir, seed=20261205)
    gold_rows = [json.loads(l) for l in (ds_dir / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_gold = [g for g in gold_rows if g["split"] == "dev"]

    run_bad = tmp_path / "run_bad"
    run_bad.mkdir()
    bad_preds = []
    for g in dev_gold:
        if g["answerability"] == "answerable":
            # Deliberately supply WRONG number/date and forbidden claim while still attaching valid citation IDs!
            forb = g["forbidden_claims"][0] if g["forbidden_claims"] else "99999"
            bad_preds.append({
                "qid": g["qid"],
                "family_id": g["family_id"],
                "status": "answered",
                "answer": f"Giá trị sai hoàn toàn là {forb}. [E01]",
                "claims": [{"claim_id": "C01", "kind": "fact", "text": f"{forb}", "evidence_ids": ["E01"], "support_status": "span_verified"}],
                "citations": [{"evidence_id": "E01", "chunk_id": "wrong_chunk"}],
                "cited_chunk_ids": ["wrong_chunk"],
            })
        elif g["answerability"] == "unanswerable":
            # Deliberately hallucinates an answer on unanswerable question!
            bad_preds.append({
                "qid": g["qid"],
                "family_id": g["family_id"],
                "status": "answered",
                "answer": "Có mức phí 99 triệu đồng tại tầng 8.",
                "claims": [],
                "citations": [],
                "cited_chunk_ids": [],
            })
        else:
            # Deliberately ignores conflict/clarification and guesses answered!
            bad_preds.append({
                "qid": g["qid"],
                "family_id": g["family_id"],
                "status": "answered",
                "answer": "12 triệu đồng.",
                "claims": [],
                "citations": [],
                "cited_chunk_ids": [],
            })

    with (run_bad / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in bad_preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    res = score_end_to_end_run(run_dir=run_bad, gold_path=ds_dir / "gold.jsonl", split="dev")
    assert res["metrics"]["strict_task_success"] == 0.0
    assert res["metrics"]["unanswerable_false_answer_rate"] == 1.0
    assert res["metrics"]["clarification_recall"] == 0.0
    assert res["metrics"]["conflict_handling"] == 0.0


def test_d1_domain_pilot_60_families_valid_chunks_and_disjoint_split():
    reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
    mig = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=reg,
        allow_limited_local=True,
    )
    ds = build_domain_pilot_dataset(mig.chunks)
    m = ds["manifest"]
    assert m["total_families"] == 60
    assert m["dev_families"] == 24
    assert m["test_families"] == 36
    assert m["dev_test_family_overlap"] == 0
    assert m["unanswerable_or_ambiguous_families"] == 12
    assert m["author_type"] == "assistant_generated"
    assert m["review_status"] == "single_review_provisional"
