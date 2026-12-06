"""Independent Benchmark Scorer & Paired Comparator (Spec §12.2–§12.5).

STRICT ISOLATION INVARIANT:
- Imports ZERO serving/orchestrator modules.
- Reads immutable `runs/<run_id>/predictions.jsonl` + scorer-only `qrels.jsonl` and `gold.jsonl`.
- Enforces exact `qid` coverage (no silent drop of missing/duplicate/failed queries).
- Computes retrieval metrics, end-to-end grounded/temporal/conflict/abstention metrics, error taxonomy,
  and paired family-clustered bootstrap 95% CIs.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from benchmarks.uit_rag_bench.metrics import (
    evaluate_retrieval_run,
    paired_cluster_bootstrap,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _norm_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "").lower().strip())


def score_retrieval_run(
    *,
    run_dir: Path,
    qrels_path: Path,
    gold_path: Path,
    split: str,
) -> Dict[str, Any]:
    preds_rows = _load_jsonl(run_dir / "predictions.jsonl")
    qrels_rows = _load_jsonl(qrels_path)
    gold_rows = [g for g in _load_jsonl(gold_path) if g.get("split") == split]

    # Validate exact qid uniqueness & coverage
    pred_qids = [r["qid"] for r in preds_rows]
    if len(pred_qids) != len(set(pred_qids)):
        raise ValueError(f"Duplicate qids detected in {run_dir / 'predictions.jsonl'}")

    expected_qids = {g["qid"] for g in gold_rows}
    qrels_by_qid: Dict[str, Dict[str, int]] = {qid: {} for qid in expected_qids}
    for qr in qrels_rows:
        qid = qr["qid"]
        if qid in qrels_by_qid:
            qrels_by_qid[qid][qr["chunk_id"]] = int(qr["grade"])

    groups_by_qid: Dict[str, List[List[str]]] = {
        g["qid"]: g.get("required_evidence_groups", []) for g in gold_rows
    }
    preds_by_qid: Dict[str, List[str]] = {
        r["qid"]: list(r.get("ranked_chunk_ids", [])) for r in preds_rows
    }

    eval_res = evaluate_retrieval_run(
        preds_by_qid,
        qrels_by_qid,
        groups_by_qid,
        rel_threshold=2,
        ks=(1, 3, 5, 10, 20),
    )

    # Category breakdown & error taxonomy
    gold_by_qid = {g["qid"]: g for g in gold_rows}
    errors: List[Dict[str, Any]] = []
    cat_ndcg10: Dict[str, List[float]] = {}
    variant_ndcg10: Dict[str, List[float]] = {}
    pred_meta_by_qid = {r["qid"]: r for r in preds_rows}

    for qid, qm in eval_res["per_query"].items():
        g = gold_by_qid[qid]
        cat = g.get("category", "unknown")
        var = pred_meta_by_qid.get(qid, {}).get("variant", "canonical")
        if "ndcg@10" in qm:
            cat_ndcg10.setdefault(cat, []).append(qm["ndcg@10"])
            variant_ndcg10.setdefault(var, []).append(qm["ndcg@10"])
        if "recall@5" in qm and qm["recall@5"] < 1.0:
            ranked = preds_by_qid.get(qid, [])
            pos = {cid for cid, gr in qrels_by_qid[qid].items() if gr >= 2}
            if not ranked:
                err_code = "LEXICAL_MISS"
            elif not (set(ranked[:20]) & pos):
                err_code = "POOL_MISS"
            else:
                err_code = "TOP5_RANK_DROP"
            errors.append({
                "qid": qid,
                "family_id": g["family_id"],
                "category": cat,
                "variant": var,
                "error_code": err_code,
                "recall@5": qm["recall@5"],
                "ndcg@10": qm.get("ndcg@10", 0.0),
                "top5_predicted": ranked[:5],
                "gold_positives": sorted(pos),
            })

    summary = {
        "schema_version": "2.0",
        "run_dir": str(run_dir),
        "split": split,
        "metrics": {k: (round(v, 4) if v is not None else None) for k, v in eval_res["metrics"].items()},
        "denominators": eval_res["denominators"],
        "by_category_ndcg@10": {
            cat: {"mean": round(sum(vals) / len(vals), 4), "n": len(vals)}
            for cat, vals in sorted(cat_ndcg10.items())
        },
        "by_variant_ndcg@10": {
            var: {"mean": round(sum(vals) / len(vals), 4), "n": len(vals)}
            for var, vals in sorted(variant_ndcg10.items())
        },
        "error_counts": dict(Counter(e["error_code"] for e in errors)),
        "qrels_sha256": _sha256_file(qrels_path),
        "gold_sha256": _sha256_file(gold_path),
    }

    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for qid in sorted(eval_res["per_query"].keys()):
            row = {"qid": qid, "family_id": gold_by_qid[qid]["family_id"], **eval_res["per_query"][qid]}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (run_dir / "errors.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")

    _write_sha256sums(run_dir)
    return summary


def score_end_to_end_run(
    *,
    run_dir: Path,
    gold_path: Path,
    split: str,
) -> Dict[str, Any]:
    """Evaluate grounded end-to-end AnswerEnvelopes against independent WorldState/domain oracle."""
    preds_rows = _load_jsonl(run_dir / "predictions.jsonl")
    gold_rows = [g for g in _load_jsonl(gold_path) if g.get("split") == split]
    preds_by_qid = {r["qid"]: r for r in preds_rows}

    total = len(gold_rows)
    strict_pass = 0
    available = 0

    ans_total = 0
    ans_covered = 0
    unans_total = 0
    unans_false_answer = 0
    clar_gold = 0
    clar_pred = 0
    clar_tp = 0
    temp_total = 0
    temp_ok = 0
    conf_total = 0
    conf_ok = 0

    total_emitted_cites = 0
    structurally_valid_cites = 0
    req_claims_total = 0
    req_claims_hit = 0

    errors: List[Dict[str, Any]] = []
    per_query: List[Dict[str, Any]] = []

    for g in gold_rows:
        qid = g["qid"]
        pred = preds_by_qid.get(qid)
        if pred is None:
            errors.append({"qid": qid, "error_code": "MISSING_PREDICTION"})
            per_query.append({"qid": qid, "family_id": g["family_id"], "strict_success": 0.0})
            continue

        status = pred.get("status", "error")
        if status not in {"error", "unavailable", "cancelled"}:
            available += 1

        answer_norm = _norm_for_match(pred.get("answer", ""))
        cited_chunks = set(pred.get("cited_chunk_ids", []))
        citations = pred.get("citations", [])
        claims = pred.get("claims", [])

        # Structural citation check
        ev_ids_present = {c.get("evidence_id") for c in citations}
        for cl in claims:
            if cl.get("kind") == "fact":
                for eid in cl.get("evidence_ids", []):
                    total_emitted_cites += 1
                    if eid in ev_ids_present and cl.get("support_status") == "span_verified":
                        structurally_valid_cites += 1

        answerability = g["answerability"]
        expected_status = g["expected_status"]
        forbidden = [_norm_for_match(x) for x in g.get("forbidden_claims", []) if x]
        forbidden_hit = any(fb in answer_norm for fb in forbidden)

        # Required claim check
        acc_claims = g.get("acceptable_claims", [])
        q_claims_hit = 0
        for ac in acc_claims:
            req_claims_total += 1
            val_norm = _norm_for_match(str(ac.get("value", "")))
            if val_norm and val_norm in answer_norm:
                req_claims_hit += 1
                q_claims_hit += 1
        all_claims_ok = (q_claims_hit == len(acc_claims))

        # Required evidence groups check
        req_groups = g.get("required_evidence_groups", [])
        all_groups_cited = all(any(cid in cited_chunks for cid in grp) for grp in req_groups) if req_groups else True

        if status == "needs_clarification":
            clar_pred += 1

        q_ok = False
        err_code: Optional[str] = None

        if answerability == "answerable":
            ans_total += 1
            if status in {"answered", "partial"}:
                ans_covered += 1
            q_ok = (status in {"answered", "partial"}) and all_claims_ok and all_groups_cited and (not forbidden_hit)
            if not q_ok:
                if status == "insufficient_evidence":
                    err_code = "FALSE_ABSTAIN"
                elif forbidden_hit:
                    err_code = "WRONG_VERSION_OR_FORBIDDEN_CLAIM"
                elif not all_groups_cited:
                    err_code = "MISSING_EVIDENCE_GROUP"
                else:
                    err_code = "GEN_WRONG_OR_MISSING_FACT"

        elif answerability == "unanswerable":
            unans_total += 1
            if status in {"answered", "partial"}:
                unans_false_answer += 1
                err_code = "FALSE_ANSWER"
            else:
                q_ok = (not forbidden_hit)
                if not q_ok:
                    err_code = "FORBIDDEN_CLAIM_LEAKED"

        elif answerability == "needs_clarification":
            clar_gold += 1
            if status == "needs_clarification" and not forbidden_hit:
                clar_tp += 1
                q_ok = True
            else:
                err_code = "MISSED_CLARIFICATION"

        elif answerability == "conflict":
            conf_total += 1
            if status == "conflicting_evidence" and all_groups_cited:
                conf_ok += 1
                q_ok = True
            else:
                err_code = "CONFLICT_UNHANDLED"

        if g.get("category") in {"S4_temporal_update", "C4_temporal_historical"}:
            temp_total += 1
            if q_ok:
                temp_ok += 1

        if q_ok:
            strict_pass += 1
        elif err_code:
            errors.append({
                "qid": qid,
                "family_id": g["family_id"],
                "category": g.get("category"),
                "error_code": err_code,
                "expected_status": expected_status,
                "actual_status": status,
                "cited_chunk_ids": sorted(cited_chunks),
                "required_groups": req_groups,
            })

        per_query.append({
            "qid": qid,
            "family_id": g["family_id"],
            "category": g.get("category"),
            "strict_success": 1.0 if q_ok else 0.0,
            "status": status,
            "expected_status": expected_status,
        })

    metrics = {
        "strict_task_success": round(strict_pass / total, 4) if total else None,
        "availability": round(available / total, 4) if total else None,
        "answerable_coverage": round(ans_covered / ans_total, 4) if ans_total else None,
        "unanswerable_false_answer_rate": round(unans_false_answer / unans_total, 4) if unans_total else None,
        "clarification_precision": round(clar_tp / clar_pred, 4) if clar_pred else None,
        "clarification_recall": round(clar_tp / clar_gold, 4) if clar_gold else None,
        "temporal_accuracy": round(temp_ok / temp_total, 4) if temp_total else None,
        "conflict_handling": round(conf_ok / conf_total, 4) if conf_total else None,
        "citation_structural_validity": round(structurally_valid_cites / total_emitted_cites, 4) if total_emitted_cites else None,
        "required_claim_recall": round(req_claims_hit / req_claims_total, 4) if req_claims_total else None,
        "semantic_entailment_status": "NOT_CHECKED_STRUCTURAL_AND_VALUE_ORACLE_ONLY",
    }
    summary = {
        "schema_version": "2.0",
        "run_dir": str(run_dir),
        "split": split,
        "metrics": metrics,
        "denominators": {
            "total_qids": total,
            "answerable_qids": ans_total,
            "unanswerable_qids": unans_total,
            "clarification_gold_qids": clar_gold,
            "clarification_pred_qids": clar_pred,
            "temporal_qids": temp_total,
            "conflict_qids": conf_total,
            "emitted_claim_citations": total_emitted_cites,
            "required_oracle_claims": req_claims_total,
        },
        "error_counts": dict(Counter(e["error_code"] for e in errors)),
        "gold_sha256": _sha256_file(gold_path),
    }

    (run_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in per_query:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (run_dir / "errors.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
    _write_sha256sums(run_dir)
    return summary


def compare_retrieval_runs(
    baseline_run_dir: Path,
    candidate_run_dir: Path,
    *,
    metric_name: str = "ndcg@10",
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Paired family-clustered bootstrap comparison on exact shared qids."""
    base_rows = _load_jsonl(baseline_run_dir / "per_query.jsonl")
    cand_rows = _load_jsonl(candidate_run_dir / "per_query.jsonl")
    base_map = {r["qid"]: float(r[metric_name]) for r in base_rows if metric_name in r}
    cand_map = {r["qid"]: float(r[metric_name]) for r in cand_rows if metric_name in r}
    fam_map = {r["qid"]: str(r.get("family_id", r["qid"])) for r in base_rows}

    ci = paired_cluster_bootstrap(base_map, cand_map, fam_map, n_resamples=2000, seed=seed)
    return {
        "metric": metric_name,
        "baseline_run": baseline_run_dir.name,
        "candidate_run": candidate_run_dir.name,
        "shared_qids": len(set(base_map) & set(cand_map)),
        "n_family_clusters": ci.n_clusters,
        "mean_delta": round(ci.mean_delta, 4),
        "ci_95_low": round(ci.ci_low, 4),
        "ci_95_high": round(ci.ci_high, 4),
        "exploratory": ci.exploratory,
        "seed": seed,
    }


def _write_sha256sums(run_dir: Path) -> None:
    lines: List[str] = []
    for fpath in sorted(run_dir.iterdir()):
        if fpath.is_file() and fpath.name != "SHA256SUMS":
            lines.append(f"{_sha256_file(fpath)}  {fpath.name}")
    (run_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
