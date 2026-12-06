"""Offline LoadBench Serving Workload Script (Spec §13.1, Track D4).

Uses strictly synthetic CampusSim queries over ASGI transport against `extractive_demo` profile.
Never contacts third-party APIs or external hosts. Separates warmup, unique (0% repeat),
50% repeat cache workload, and bounded concurrency overload bursts.
"""
from __future__ import annotations

import asyncio
import json
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import httpx

from app.main import create_app
from app.rag.orchestrator import build_snapshot_from_chunks
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.services.cache import answer_cache
from app.storage.feedback import FeedbackStore
from app.storage.session import SessionStore
from benchmarks.uit_rag_bench.campussim import generate_campussim


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


async def run_load_bench(out_dir: Path, *, seed: int = 20261205) -> Dict[str, Any]:
    ds = generate_campussim(seed=seed)
    snap = build_snapshot_from_chunks(ds.chunks, corpus_version=ds.corpus_version, bundle_id="loadbench_sim")
    stateless_queries = [q for q in ds.queries if not q.get("history")][:35]
    warmup_qs = stateless_queries[:5]
    unique_qs = stateless_queries[5:35]  # 30 unique queries
    # 50% repeat workload: 15 distinct queries each sent twice in interleaved order (30 total)
    repeat_qs = stateless_queries[5:20] + stateless_queries[5:20]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        app = create_app(
            snapshot=snap,
            session_store=SessionStore(db_path=tmp_path / "sessions.db"),
            feedback_store=FeedbackStore(db_path=tmp_path / "feedback.db"),
            provider=ExtractiveDemoProvider(),
            concurrency_limit=2,
            queue_limit=8,
            queue_wait_seconds=2.0,
        )
        # Allow enough rate limit headroom for local benchmark measurements
        async with app.router.lifespan_context(app):
            app.state.rate_limiter._max_requests = 500
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Warmup (5 requests, excluded from metrics)
                answer_cache.clear()
                for q in warmup_qs:
                    await client.post("/api/v2/chat", json={"message": q["text"], "scope": q["scope"], "as_of_date": q["as_of_date"]})

                # 2. Unique 0%-repeat sequential workload (30 requests)
                answer_cache.clear()
                lat_unique: List[float] = []
                cache_hits_u = 0
                ok_u = 0
                t_u0 = time.perf_counter()
                for q in unique_qs:
                    t0 = time.perf_counter()
                    r = await client.post("/api/v2/chat", json={"message": q["text"], "scope": q["scope"], "as_of_date": q["as_of_date"]})
                    lat_unique.append((time.perf_counter() - t0) * 1000.0)
                    if r.status_code == 200:
                        ok_u += 1
                        if r.json().get("cache_status") == "hit":
                            cache_hits_u += 1
                dur_u = time.perf_counter() - t_u0

                # 3. 50%-repeat sequential workload (30 requests: 15 unique + 15 repeats)
                answer_cache.clear()
                lat_rep: List[float] = []
                cache_hits_r = 0
                ok_r = 0
                t_r0 = time.perf_counter()
                for q in repeat_qs:
                    t0 = time.perf_counter()
                    r = await client.post("/api/v2/chat", json={"message": q["text"], "scope": q["scope"], "as_of_date": q["as_of_date"]})
                    lat_rep.append((time.perf_counter() - t0) * 1000.0)
                    if r.status_code == 200:
                        ok_r += 1
                        if r.json().get("cache_status") == "hit":
                            cache_hits_r += 1
                dur_r = time.perf_counter() - t_r0

                # 4. Concurrent burst (concurrency=4 closed loop across 20 unique queries)
                answer_cache.clear()
                sem = asyncio.Semaphore(4)
                lat_conc: List[float] = []
                status_counts: Dict[int, int] = {}

                async def _one(q):
                    async with sem:
                        t0 = time.perf_counter()
                        r = await client.post("/api/v2/chat", json={"message": q["text"], "scope": q["scope"], "as_of_date": q["as_of_date"]})
                        lat_conc.append((time.perf_counter() - t0) * 1000.0)
                        status_counts[r.status_code] = status_counts.get(r.status_code, 0) + 1

                t_c0 = time.perf_counter()
                await asyncio.gather(*[_one(q) for q in unique_qs[:20]])
                dur_c = time.perf_counter() - t_c0

    lat_unique.sort()
    lat_rep.sort()
    lat_conc.sort()

    report = {
        "schema_version": "2.0",
        "run_id": "loadbench_extractive_p0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "extractive_demo",
        "transport": "httpx_asgi_inprocess_offline",
        "disclaimer": (
            "Measures local CPU BM25+TF-IDF+RRF+temporal+verifier+extractive_demo overhead over ASGI. "
            "NOT cloud LLM serving latency and NOT native provider token TTFT."
        ),
        "environment": {"python": sys.version.split()[0], "os": platform.platform(), "cpu": "Intel i5-1135G7 (4C/8T)", "ram_gb": 7.67},
        "warmup_requests_excluded": len(warmup_qs),
        "scenarios": {
            "unique_0pct_repeat_seq": {
                "n_requests": len(unique_qs),
                "ok_requests": ok_u,
                "realized_cache_hit_ratio": round(cache_hits_u / len(unique_qs), 4),
                "p50_ms": _quantile(lat_unique, 0.50),
                "p95_ms": _quantile(lat_unique, 0.95),
                "mean_ms": round(sum(lat_unique) / len(lat_unique), 3),
                "throughput_rps": round(ok_u / max(1e-6, dur_u), 2),
            },
            "repeat_50pct_seq": {
                "n_requests": len(repeat_qs),
                "ok_requests": ok_r,
                "realized_cache_hit_ratio": round(cache_hits_r / len(repeat_qs), 4),
                "p50_ms": _quantile(lat_rep, 0.50),
                "p95_ms": _quantile(lat_rep, 0.95),
                "mean_ms": round(sum(lat_rep) / len(lat_rep), 3),
                "throughput_rps": round(ok_r / max(1e-6, dur_r), 2),
            },
            "concurrent_c4_unique": {
                "n_requests": 20,
                "concurrency": 4,
                "status_counts": {str(k): v for k, v in sorted(status_counts.items())},
                "p50_ms": _quantile(lat_conc, 0.50),
                "p95_ms": _quantile(lat_conc, 0.95),
                "mean_ms": round(sum(lat_conc) / len(lat_conc), 3),
                "throughput_rps": round(status_counts.get(200, 0) / max(1e-6, dur_c), 2),
            },
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_load_bench(REPO_ROOT / "runs" / "loadbench_extractive_p0"))
    print(json.dumps(res, ensure_ascii=False, indent=2))
