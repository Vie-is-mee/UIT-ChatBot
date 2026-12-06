"""Hand-verified mathematical unit tests for IR evaluation metrics."""
from __future__ import annotations

import math
import pytest

from benchmarks.uit_rag_bench.metrics import (
    dcg_at_k,
    evaluate_retrieval_run,
    group_coverage_at_k,
    judged_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_cluster_bootstrap,
    recall_at_k,
    success_at_k,
)


def test_spec_section_12_2_hand_example():
    """Exact example from Technical Spec §12.2."""
    ranked = ["unrelated", "docA", "irrelevant", "docB"]
    relevant = {"docA", "docB"}
    groups = [["docA"], ["docB"]]

    assert recall_at_k(ranked, relevant, 3) == pytest.approx(0.5)
    assert mrr_at_k(ranked, relevant, 3) == pytest.approx(0.5)
    assert success_at_k(ranked, relevant, 3) == pytest.approx(1.0)
    cov3, all3 = group_coverage_at_k(ranked, groups, 3)
    assert cov3 == pytest.approx(0.5)
    assert all3 == pytest.approx(0.0)

    assert recall_at_k(ranked, relevant, 5) == pytest.approx(1.0)
    cov5, all5 = group_coverage_at_k(ranked, groups, 5)
    assert cov5 == pytest.approx(1.0)
    assert all5 == pytest.approx(1.0)


def test_duplicate_candidates_do_not_double_count():
    ranked = ["docA", "docA", "docA", "docB"]
    relevant = {"docA", "docB"}
    # After dedup: ["docA", "docB"]
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1.0)
    assert recall_at_k(["docA", "docA"], relevant, 2) == pytest.approx(0.5)


def test_ndcg_hand_calculation_with_graded_relevance():
    grades = {"d1": 3, "d2": 2, "d3": 1, "d4": 0}
    # Ideal top-3: (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4) = 7 + 3/log2(3) + 0.5
    idcg = 7.0 + 3.0 / math.log2(3) + 1.0 / math.log2(4)
    # Actual ranked: ["d2", "d4", "d1"] -> 3/log2(2) + 0 + 7/log2(4) = 3 + 3.5 = 6.5
    actual_dcg = dcg_at_k(["d2", "d4", "d1"], grades, 3)
    assert actual_dcg == pytest.approx(6.5)
    assert ndcg_at_k(["d2", "d4", "d1"], grades, 3) == pytest.approx(6.5 / idcg)
    assert ndcg_at_k(["d1", "d2", "d3"], grades, 3) == pytest.approx(1.0)


def test_no_positive_queries_excluded_from_primary_denominators():
    qrels = {
        "q1": {"d1": 3, "d2": 0},
        "q_unanswerable": {"d1": 0, "d2": 0},
    }
    preds = {"q1": ["d1"], "q_unanswerable": ["d2"]}
    res = evaluate_retrieval_run(preds, qrels, ks=(1, 5))
    assert res["denominators"]["total_qids"] == 2
    assert res["denominators"]["positive_qids_for_recall_mrr"] == 1
    assert res["denominators"]["excluded_no_positive_qids"] == 1
    assert res["denominators"]["ndcg_qids_idcg_gt_0"] == 1
    assert res["metrics"]["recall@1"] == pytest.approx(1.0)
    assert res["metrics"]["ndcg@1"] == pytest.approx(1.0)
    assert judged_at_k(["d1", "unjudged_x"], {"d1", "d2"}, 2) == pytest.approx(0.5)


def test_missing_and_extra_qids_flagged():
    qrels = {"q1": {"d1": 3}, "q2": {"d2": 3}}
    preds = {"q1": ["d1"], "q_extra": ["d1"]}
    res = evaluate_retrieval_run(preds, qrels, ks=(1,))
    assert res["missing_qids"] == ["q2"]
    assert res["extra_qids"] == ["q_extra"]
    assert res["metrics"]["recall@1"] == pytest.approx(0.5)


def test_paired_cluster_bootstrap_reproducible_and_marks_exploratory():
    base = {f"q{i}": 0.2 for i in range(10)}
    cand = {f"q{i}": 0.7 for i in range(10)}
    fams = {f"q{i}": f"fam{i // 2}" for i in range(10)}
    ci1 = paired_cluster_bootstrap(base, cand, fams, n_resamples=500, seed=42)
    ci2 = paired_cluster_bootstrap(base, cand, fams, n_resamples=500, seed=42)
    assert ci1 == ci2
    assert ci1.mean_delta == pytest.approx(0.5)
    assert ci1.n_clusters == 5
    assert ci1.exploratory is True
