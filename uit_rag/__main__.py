"""Unified CLI for UIT-ChatBot V2 (`python -m uit_rag <command> ...`)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import yaml
from app.config import settings
from app.core.contracts import Chunk
from app.ingestion.migrate_legacy import migrate_legacy_corpus
from app.ingestion.registry import SourceRegistry
from app.storage.bundle import (
    activate_bundle,
    build_staged_bundle,
    rollback_bundle,
    validate_bundle,
)
from benchmarks.uit_rag_bench.campussim import generate_campussim, write_campussim_dataset
from benchmarks.uit_rag_bench.domain_pilot import write_domain_pilot_dataset
from benchmarks.uit_rag_bench.runner import (
    run_end_to_end_extractive_experiment,
    run_retrieval_experiment,
)
from benchmarks.uit_rag_bench.scorer import (
    compare_retrieval_runs,
    score_end_to_end_run,
    score_retrieval_run,
)


def _load_chunks_jsonl(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks


def cmd_audit(args: argparse.Namespace) -> int:
    reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
    out = migrate_legacy_corpus(
        raw_uit_path=Path(settings.RAW_UIT_PATH),
        raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
        registry=reg,
        allow_limited_local=True,
    )
    summary = {
        "network": "OFF" if args.no_network else "CONFIGURED",
        "web_search_enabled_default": settings.WEB_SEARCH_ENABLED,
        "runtime_profile": settings.RUNTIME_PROFILE,
        "raw_total_rows": out.quarantine_report.total_raw_rows,
        "official_eligible_rows": out.quarantine_report.eligible_rows,
        "quarantined_rows": out.quarantine_report.quarantined_rows,
        "quarantine_by_reason": out.quarantine_report.counts_by_reason,
        "corpus_version": out.corpus_version,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if args.action == "migrate":
        reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
        out = migrate_legacy_corpus(
            raw_uit_path=Path(settings.RAW_UIT_PATH),
            raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
            registry=reg,
            allow_limited_local=True,
        )
        if args.dry_run:
            print(json.dumps(out.quarantine_report.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 0
        staged = build_staged_bundle(
            data_dir=data_dir,
            bundle_id=args.bundle_id,
            corpus_version=out.corpus_version,
            splitter_version="legacy_fixed_chunks_v1",
            rights_policy="local_limited_pending_owner_review",
            sources=out.sources,
            documents=out.documents,
            chunks=out.chunks,
            quarantine_report=out.quarantine_report,
        )
        print(f"STAGED: {staged}")
        return 0

    if args.action == "build":
        if args.profile == "synthetic":
            ds = generate_campussim(seed=args.seed)
            staged = build_staged_bundle(
                data_dir=data_dir,
                bundle_id=args.bundle_id or f"campussim_s{args.seed}",
                corpus_version=ds.corpus_version,
                splitter_version="campussim_v1",
                rights_policy="public_synthetic_allowed",
                sources=ds.sources,
                documents=ds.documents,
                chunks=ds.chunks,
            )
            print(f"STAGED_SYNTHETIC: {staged}")
            return 0
        raise ValueError(f"Unsupported build profile: {args.profile}")

    if args.action == "validate":
        manifest, chunks, _ = validate_bundle(Path(args.bundle))
        print(json.dumps({"valid": True, "bundle_id": manifest.bundle_id, "num_chunks": len(chunks), "corpus_version": manifest.corpus_version}, indent=2))
        return 0

    if args.action == "activate":
        ptr = activate_bundle(data_dir, args.bundle, from_staging=not args.from_bundles)
        print(json.dumps(ptr, indent=2))
        return 0

    if args.action == "rollback":
        ptr = rollback_bundle(data_dir, target_bundle_id=args.bundle)
        print(json.dumps(ptr, indent=2))
        return 0

    return 1


def cmd_bench(args: argparse.Namespace) -> int:
    if args.action == "generate-synthetic":
        manifest = write_campussim_dataset(Path(args.output), seed=args.seed)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.action == "generate-domain-pilot":
        reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
        out = migrate_legacy_corpus(
            raw_uit_path=Path(settings.RAW_UIT_PATH),
            raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
            registry=reg,
            allow_limited_local=True,
        )
        manifest = write_domain_pilot_dataset(Path(args.output), out.chunks)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.action == "validate":
        mpath = Path(args.dataset)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert manifest.get("dev_test_family_overlap") == 0, "Dev/test overlap must be 0"
        print(json.dumps({"valid": True, "dataset_id": manifest["dataset_id"], "families": manifest["total_families"]}, indent=2))
        return 0

    if args.action == "retrieval":
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        dataset_dir = REPO_ROOT / cfg["dataset_dir"]
        if cfg["corpus_source"] == "campussim":
            chunks = _load_chunks_jsonl(dataset_dir / "corpus_chunks.jsonl")
            manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
            corpus_version = manifest["corpus_version"]
        else:
            reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
            out = migrate_legacy_corpus(
                raw_uit_path=Path(settings.RAW_UIT_PATH),
                raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
                registry=reg,
                allow_limited_local=True,
            )
            chunks = out.chunks
            corpus_version = out.corpus_version

        run_id = args.run_id or f"{cfg['arm_name']}_{cfg['dataset_id']}_{args.split}"
        run_dir = run_retrieval_experiment(
            run_id=run_id,
            arm_name=cfg["arm_name"],
            chunks=chunks,
            queries_path=dataset_dir / "queries.jsonl",
            split=args.split,
            runs_root=REPO_ROOT / "runs",
            corpus_version=corpus_version,
            dataset_id=cfg["dataset_id"],
            top_k=int(cfg.get("top_k", 20)),
            rrf_k=int(cfg.get("rrf_k", 60)),
            accent_alias_weight=float(cfg.get("accent_alias_weight", 0.25)),
            use_query_rewrite=bool(cfg.get("use_query_rewrite", True)),
        )
        print(f"RUN_COMPLETED: {run_dir}")
        return 0

    if args.action == "e2e-extractive":
        dataset_dir = Path(args.dataset_dir)
        manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        if (dataset_dir / "corpus_chunks.jsonl").exists():
            chunks = _load_chunks_jsonl(dataset_dir / "corpus_chunks.jsonl")
            corpus_version = manifest["corpus_version"]
        else:
            reg = SourceRegistry.from_yaml(REPO_ROOT / "configs" / "source_registry.yaml")
            out = migrate_legacy_corpus(
                raw_uit_path=Path(settings.RAW_UIT_PATH),
                raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
                registry=reg,
                allow_limited_local=True,
            )
            chunks = out.chunks
            corpus_version = out.corpus_version

        run_id = args.run_id or f"e2e_extractive_{manifest['dataset_id']}_{args.split}"
        run_dir = asyncio.run(
            run_end_to_end_extractive_experiment(
                run_id=run_id,
                chunks=chunks,
                queries_path=dataset_dir / "queries.jsonl",
                split=args.split,
                runs_root=REPO_ROOT / "runs",
                corpus_version=corpus_version,
                dataset_id=manifest["dataset_id"],
            )
        )
        print(f"RUN_COMPLETED: {run_dir}")
        return 0

    if args.action == "score":
        run_dir = Path(args.run)
        manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("run_type") == "end_to_end_extractive_demo":
            res = score_end_to_end_run(run_dir=run_dir, gold_path=Path(args.gold), split=manifest["split"])
        else:
            res = score_retrieval_run(
                run_dir=run_dir,
                qrels_path=Path(args.qrels),
                gold_path=Path(args.gold),
                split=manifest["split"],
            )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.action == "compare":
        cmp = compare_retrieval_runs(Path(args.baseline), Path(args.candidate), metric_name=args.metric)
        print(json.dumps(cmp, ensure_ascii=False, indent=2))
        return 0

    return 1


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings.RUNTIME_PROFILE = args.profile
    uvicorn.run("app.main:app", host=args.host, port=args.port, app_dir=str(BACKEND_DIR))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m uit_rag", description="UIT-ChatBot V2 CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("audit", help="Run offline privacy-safe corpus & config audit")
    pa.add_argument("--no-network", action="store_true", default=True)
    pa.set_defaults(func=cmd_audit)

    pc = sub.add_parser("corpus", help="Corpus migration, bundle build, validation, activation, rollback")
    pc.add_argument("action", choices=["migrate", "build", "validate", "activate", "rollback"])
    pc.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "v2"))
    pc.add_argument("--profile", default="synthetic")
    pc.add_argument("--seed", type=int, default=20261205)
    pc.add_argument("--bundle-id", default="legacy_official_v1")
    pc.add_argument("--bundle", default=None)
    pc.add_argument("--from-bundles", action="store_true")
    pc.add_argument("--dry-run", action="store_true")
    pc.set_defaults(func=cmd_corpus)

    pb = sub.add_parser("bench", help="Benchmark dataset generation, isolated runs, independent scoring")
    pb.add_argument("action", choices=["generate-synthetic", "generate-domain-pilot", "validate", "retrieval", "e2e-extractive", "score", "compare"])
    pb.add_argument("--seed", type=int, default=20261205)
    pb.add_argument("--output", default=str(REPO_ROOT / "benchmarks" / "uit_rag_bench" / "datasets" / "campussim_p0"))
    pb.add_argument("--dataset", default=None)
    pb.add_argument("--dataset-dir", default=None)
    pb.add_argument("--config", default=None)
    pb.add_argument("--split", default="dev")
    pb.add_argument("--run-id", default=None)
    pb.add_argument("--run", default=None)
    pb.add_argument("--qrels", default=None)
    pb.add_argument("--gold", default=None)
    pb.add_argument("--baseline", default=None)
    pb.add_argument("--candidate", default=None)
    pb.add_argument("--metric", default="ndcg@10")
    pb.set_defaults(func=cmd_bench)

    ps = sub.add_parser("serve", help="Run FastAPI server in selected runtime profile")
    ps.add_argument("--profile", default="extractive_demo")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)
    ps.set_defaults(func=cmd_serve)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
