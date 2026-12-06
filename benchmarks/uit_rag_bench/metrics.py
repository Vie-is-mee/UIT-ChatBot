"""Independent IR, RAG citation, abstention, and paired bootstrap evaluation metrics.

Zero external serving dependencies. Every metric implements exact denominators
and explicit handling of empty lists, duplicates, unjudged docs, and failures.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple


def dedup_preserve_order(items: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Macro Recall@k for a single query with |relevant_ids| > 0."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = dedup_preserve_order(ranked_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def success_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Hit rate / Success@k (1.0 if at least one relevant item in top-k, else 0.0)."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = dedup_preserve_order(ranked_ids)[:k]
    return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0


def mrr_at_k(ranked_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Reciprocal rank of the first relevant item within top-k."""
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = dedup_preserve_order(ranked_ids)[:k]
    for idx, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0


def dcg_at_k(ranked_ids: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    """Standard exponential-gain DCG@k = sum_{i=1..k} (2^rel_i - 1) / log2(i + 1)."""
    if k <= 0:
        return 0.0
    top_k = dedup_preserve_order(ranked_ids)[:k]
    total = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = max(0, int(grades.get(doc_id, 0)))
        if rel > 0:
            total += ((2 ** rel) - 1) / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_ids: Sequence[str], grades: Mapping[str, int], k: int) -> float:
    """Normalized DCG@k; caller must exclude queries where IDCG == 0."""
    if k <= 0:
        return 0.0
    pos_grades = sorted((max(0, int(g)) for g in grades.values() if int(g) > 0), reverse=True)
    if not pos_grades:
        return 0.0
    idcg = sum(((2 ** rel) - 1) / math.log2(idx + 1) for idx, rel in enumerate(pos_grades[:k], start=1))
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, grades, k) / idcg


def judged_at_k(ranked_ids: Sequence[str], judged_ids: Set[str], k: int) -> float:
    """Fraction of unique top-k results that have explicit relevance judgments."""
    top_k = dedup_preserve_order(ranked_ids)[:k]
    if not top_k:
        return 1.0
    return sum(1 for doc_id in top_k if doc_id in judged_ids) / len(top_k)


def group_coverage_at_k(
    ranked_ids: Sequence[str],
    required_groups: Sequence[Sequence[str]],
    k: int,
) -> Tuple[float, float]:
    """Return (GroupCoverage@k, AllEvidence@k) over required evidence groups."""
    if not required_groups:
        return 1.0, 1.0
    top_k_set = set(dedup_preserve_order(ranked_ids)[:k])
    matched = sum(1 for grp in required_groups if any(doc_id in top_k_set for doc_id in grp))
    cov = matched / len(required_groups)
    return cov, 1.0 if matched == len(required_groups) else 0.0


@dataclass(frozen=True)
class BootstrapCI:
    mean_delta: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_resamples: int
    exploratory: bool


def paired_cluster_bootstrap(
    baseline_by_qid: Mapping[str, float],
    candidate_by_qid: Mapping[str, float],
    qid_to_family: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    seed: int = 20261205,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Paired family-clustered bootstrap CI for (candidate - baseline) mean delta.

    Prevents treating paraphrase variants within the same query family as IID.
    """
    shared_qids = sorted(set(baseline_by_qid.keys()) & set(candidate_by_qid.keys()))
    if not shared_qids:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples, True)

    fam_deltas: Dict[str, List[float]] = {}
    for qid in shared_qids:
        fam = qid_to_family.get(qid, qid)
        fam_deltas.setdefault(fam, []).append(candidate_by_qid[qid] - baseline_by_qid[qid])

    clusters = sorted(fam_deltas.keys())
    cluster_means = [sum(fam_deltas[c]) / len(fam_deltas[c]) for c in clusters]
    n_clusters = len(clusters)
    observed = sum(cluster_means) / n_clusters

    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(n_resamples):
        draw = [cluster_means[rng.randrange(n_clusters)] for _ in range(n_clusters)]
        samples.append(sum(draw) / n_clusters)
    samples.sort()

    lo_idx = max(0, int(math.floor((alpha / 2) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1 - alpha / 2) * n_resamples)) - 1)
    return BootstrapCI(
        mean_delta=observed,
        ci_low=samples[lo_idx],
        ci_high=samples[hi_idx],
        n_clusters=n_clusters,
        n_resamples=n_resamples,
        exploratory=n_clusters < 30,
    )


def evaluate_retrieval_run(
    predictions_by_qid: Mapping[str, Sequence[str]],
    qrels_by_qid: Mapping[str, Mapping[str, int]],
    required_groups_by_qid: Mapping[str, Sequence[Sequence[str]]] | None = None,
    *,
    rel_threshold: int = 2,
    ks: Iterable[int] = (1, 3, 5, 10, 20),
) -> Dict[str, object]:
    """Evaluate retrieval predictions against graded qrels with strict denominators."""
    ks_list = list(ks)
    all_qids = sorted(qrels_by_qid.keys())
    missing_qids = [q for q in all_qids if q not in predictions_by_qid]
    extra_qids = [q for q in predictions_by_qid.keys() if q not in qrels_by_qid]

    per_query: Dict[str, Dict[str, float]] = {}
    pos_qids: List[str] = []
    excluded_no_pos: List[str] = []
    ndcg_qids: List[str] = []
    group_qids: List[str] = []

    for qid in all_qids:
        grades = qrels_by_qid[qid]
        ranked = list(predictions_by_qid.get(qid, ()))
        relevant = {doc_id for doc_id, g in grades.items() if int(g) >= rel_threshold}
        judged = set(grades.keys())
        has_any_pos_grade = any(int(g) > 0 for g in grades.values())
        groups = (required_groups_by_qid or {}).get(qid) or []

        q_metrics: Dict[str, float] = {}
        if relevant:
            pos_qids.append(qid)
            for k in ks_list:
                q_metrics[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
                q_metrics[f"success@{k}"] = success_at_k(ranked, relevant, k)
                q_metrics[f"mrr@{k}"] = mrr_at_k(ranked, relevant, k)
                q_metrics[f"judged@{k}"] = judged_at_k(ranked, judged, k)
        else:
            excluded_no_pos.append(qid)

        if has_any_pos_grade:
            ndcg_qids.append(qid)
            for k in ks_list:
                q_metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, grades, k)

        if groups:
            group_qids.append(qid)
            for k in ks_list:
                cov, all_ev = group_coverage_at_k(ranked, groups, k)
                q_metrics[f"group_coverage@{k}"] = cov
                q_metrics[f"all_evidence@{k}"] = all_ev

        per_query[qid] = q_metrics

    agg: Dict[str, float | None] = {}
    for k in ks_list:
        agg[f"recall@{k}"] = (
            sum(per_query[q][f"recall@{k}"] for q in pos_qids) / len(pos_qids) if pos_qids else None
        )
        agg[f"success@{k}"] = (
            sum(per_query[q][f"success@{k}"] for q in pos_qids) / len(pos_qids) if pos_qids else None
        )
        agg[f"mrr@{k}"] = (
            sum(per_query[q][f"mrr@{k}"] for q in pos_qids) / len(pos_qids) if pos_qids else None
        )
        agg[f"judged@{k}"] = (
            sum(per_query[q][f"judged@{k}"] for q in pos_qids) / len(pos_qids) if pos_qids else None
        )
        agg[f"ndcg@{k}"] = (
            sum(per_query[q][f"ndcg@{k}"] for q in ndcg_qids) / len(ndcg_qids) if ndcg_qids else None
        )
        agg[f"group_coverage@{k}"] = (
            sum(per_query[q][f"group_coverage@{k}"] for q in group_qids) / len(group_qids)
            if group_qids
            else None
        )
        agg[f"all_evidence@{k}"] = (
            sum(per_query[q][f"all_evidence@{k}"] for q in group_qids) / len(group_qids)
            if group_qids
            else None
        )

    return {
        "metrics": agg,
        "denominators": {
            "total_qids": len(all_qids),
            "positive_qids_for_recall_mrr": len(pos_qids),
            "excluded_no_positive_qids": len(excluded_no_pos),
            "ndcg_qids_idcg_gt_0": len(ndcg_qids),
            "multi_evidence_group_qids": len(group_qids),
            "missing_prediction_qids": len(missing_qids),
            "extra_prediction_qids": len(extra_qids),
        },
        "missing_qids": missing_qids,
        "extra_qids": extra_qids,
        "per_query": per_query,
    }
