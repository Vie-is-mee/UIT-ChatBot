"""Reproducible P0 Benchmark Execution Script (Strict Dev -> Lock -> Sealed Test Separation).

Usage:
    python benchmarks/uit_rag_bench/run_p0_suite.py --phase dev
    python benchmarks/uit_rag_bench/run_p0_suite.py --phase test
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.uit_rag_bench.scorer import compare_retrieval_runs
from benchmarks.workloads.load_bench import run_load_bench


def _run_cli(args: List[str]) -> str:
    return subprocess.check_output([sys.executable, "-m", "uit_rag", *args], text=True, cwd=str(REPO_ROOT)).strip()


def run_phase(split: str) -> Dict[str, Any]:
    d1_dir = REPO_ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "uit_domain_pilot_p0"
    d2_dir = REPO_ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"

    d1_cfgs = [
        "configs/experiments/d1_r0_bm25_canonical.yaml",
        "configs/experiments/d1_r0b_bm25_underthesea.yaml",
        "configs/experiments/d1_r0c_bm25_dual_accent.yaml",
        "configs/experiments/d1_r0d_tfidf_word_char.yaml",
        "configs/experiments/d1_r2_rrf_bm25_tfidf.yaml",
    ]
    d2_cfgs = [
        "configs/experiments/d2_r0_bm25_canonical.yaml",
        "configs/experiments/d2_r0c_bm25_dual_accent.yaml",
        "configs/experiments/d2_r2_rrf_bm25_tfidf.yaml",
    ]

    summary: Dict[str, Any] = {
        "split": split,
        "d1_retrieval": {},
        "d2_retrieval": {},
        "d1_paired_bootstrap_vs_r0": {},
        "d2_paired_bootstrap_vs_r0": {},
        "d1_e2e_extractive": None,
        "d2_e2e_extractive": None,
        "blocked_arms": {
            "A0_legacy_gemini_live": "BLOCKED_NO_API_KEY (GOOGLE_API_KEY unset; legacy IxF2 norms=1.0 vs threshold=80.0 proven statically)",
            "R1_dense_e5_small": "BLOCKED_MODEL_NOT_CACHED (intfloat/multilingual-e5-small not in HF cache; default_network=false)",
            "R2_hybrid_bm25_e5": "BLOCKED_MODEL_NOT_CACHED (depends on R1)",
            "R3_reranker_bge_v2_m3": "BLOCKED_MODEL_NOT_CACHED (BAAI/bge-reranker-v2-m3 not in HF cache; 8GB CPU RAM)",
            "G1_G5_cloud_llm_generation": "BLOCKED_NO_API_KEY (no Gemini/Groq API key; allow_paid_calls=false)",
            "P0_PERF_native_provider_ttft": "BLOCKED_NO_API_KEY (no live cloud streaming provider)",
        },
    }

    d1_runs: Dict[str, Path] = {}
    print(f"\n=== D1 UIT-RAGBench Pilot ({split.upper()} split) ===")
    for cfg in d1_cfgs:
        out = _run_cli(["bench", "retrieval", "--config", cfg, "--split", split])
        run_dir = Path(out.split("RUN_COMPLETED: ")[-1].strip())
        sc = json.loads(
            _run_cli([
                "bench", "score",
                "--run", str(run_dir),
                "--qrels", str(d1_dir / "qrels.jsonl"),
                "--gold", str(d1_dir / "gold.jsonl"),
            ])
        )
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        arm = manifest["arm_name"]
        d1_runs[arm] = run_dir
        summary["d1_retrieval"][arm] = {
            "run_id": run_dir.name,
            "metrics": sc["metrics"],
            "denominators": sc["denominators"],
            "by_variant_ndcg@10": sc["by_variant_ndcg@10"],
            "by_category_ndcg@10": sc["by_category_ndcg@10"],
            "error_counts": sc["error_counts"],
            "latency_ms": manifest["latency_ms"],
        }
        m = sc["metrics"]
        noacc = sc["by_variant_ndcg@10"].get("no_accent", {}).get("mean")
        print(
            f"  {arm:24s} | nDCG@10={m['ndcg@10']:.4f} | R@5={m['recall@5']:.4f} | MRR@10={m['mrr@10']:.4f} "
            f"| AllEv@5={m['all_evidence@5']:.4f} | no_acc_nDCG@10={noacc} | p95={manifest['latency_ms']['p95']}ms"
        )

    base_d1 = d1_runs["R0_bm25_canonical"]
    for arm, rdir in d1_runs.items():
        if arm == "R0_bm25_canonical":
            continue
        summary["d1_paired_bootstrap_vs_r0"][arm] = {
            "ndcg@10": compare_retrieval_runs(base_d1, rdir, metric_name="ndcg@10"),
            "recall@5": compare_retrieval_runs(base_d1, rdir, metric_name="recall@5"),
        }

    d2_runs: Dict[str, Path] = {}
    print(f"\n=== D2 CampusSim-RAG ({split.upper()} split) ===")
    for cfg in d2_cfgs:
        out = _run_cli(["bench", "retrieval", "--config", cfg, "--split", split])
        run_dir = Path(out.split("RUN_COMPLETED: ")[-1].strip())
        sc = json.loads(
            _run_cli([
                "bench", "score",
                "--run", str(run_dir),
                "--qrels", str(d2_dir / "qrels.jsonl"),
                "--gold", str(d2_dir / "gold.jsonl"),
            ])
        )
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        arm = manifest["arm_name"]
        d2_runs[arm] = run_dir
        summary["d2_retrieval"][arm] = {
            "run_id": run_dir.name,
            "metrics": sc["metrics"],
            "denominators": sc["denominators"],
            "by_variant_ndcg@10": sc["by_variant_ndcg@10"],
            "by_category_ndcg@10": sc["by_category_ndcg@10"],
            "error_counts": sc["error_counts"],
            "latency_ms": manifest["latency_ms"],
        }
        m = sc["metrics"]
        noacc = sc["by_variant_ndcg@10"].get("no_accent", {}).get("mean")
        print(
            f"  {arm:24s} | nDCG@10={m['ndcg@10']:.4f} | R@5={m['recall@5']:.4f} | MRR@10={m['mrr@10']:.4f} "
            f"| AllEv@5={m['all_evidence@5']:.4f} | no_acc_nDCG@10={noacc} | p95={manifest['latency_ms']['p95']}ms"
        )

    base_d2 = d2_runs["R0_bm25_canonical"]
    for arm, rdir in d2_runs.items():
        if arm == "R0_bm25_canonical":
            continue
        summary["d2_paired_bootstrap_vs_r0"][arm] = {
            "ndcg@10": compare_retrieval_runs(base_d2, rdir, metric_name="ndcg@10"),
            "recall@5": compare_retrieval_runs(base_d2, rdir, metric_name="recall@5"),
        }

    # End-to-End Grounded Extractive Demo evaluation (both D2 CampusSim oracle & D1 Domain pilot)
    for key, ddir in (("d2_e2e_extractive", d2_dir), ("d1_e2e_extractive", d1_dir)):
        out = _run_cli(["bench", "e2e-extractive", "--dataset-dir", str(ddir), "--split", split])
        run_dir = Path(out.split("RUN_COMPLETED: ")[-1].strip())
        sc = json.loads(_run_cli(["bench", "score", "--run", str(run_dir), "--gold", str(ddir / "gold.jsonl")]))
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        summary[key] = {
            "run_id": run_dir.name,
            "metrics": sc["metrics"],
            "denominators": sc["denominators"],
            "error_counts": sc["error_counts"],
            "latency_ms": manifest["latency_ms"],
        }
        print(f"\n=== {key.upper()} ({split.upper()}) ===")
        print(json.dumps(sc["metrics"], ensure_ascii=False, indent=2))
        print("  error_counts:", sc["error_counts"])

    if split == "test":
        lb = asyncio.run(run_load_bench(REPO_ROOT / "runs" / "loadbench_extractive_p0"))
        summary["d4_loadbench_extractive"] = lb["scenarios"]
        print("\n=== D4 LoadBench Offline ASGI (extractive_demo) ===")
        print(json.dumps(lb["scenarios"], ensure_ascii=False, indent=2))

    reports_dir = REPO_ROOT / "benchmarks" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / f"p0_summary_{split}.json"
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWROTE: {out_file}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dev", "test"], required=True)
    args = parser.parse_args()
    run_phase(args.phase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
