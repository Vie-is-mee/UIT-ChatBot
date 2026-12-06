"""Real Live UIT Web Search & End-to-End Request Latency Benchmark (P4).

Runs against live official `*.uit.edu.vn` portals via IP-pinned `AsyncSafeHttpFetcher`
and the production 3-Core OpenRouter `:free`-locked serving stack (`openrouter_fast`).
Zero mocked metrics; writes verified report to `benchmarks/reports/p4_web_search_latency_summary.json`.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

import httpx  # noqa: E402

from app.config import settings  # noqa: E402
from app.core.contracts import ScopeValue  # noqa: E402
from app.ingestion.safe_fetch import DEFAULT_ALLOWED_HOSTS, AsyncSafeHttpFetcher, normalize_and_validate_url  # noqa: E402
from app.rag.diacritics import GuardedDiacriticRestorer  # noqa: E402
from app.rag.nli_verifier import SemanticEntailmentVerifier  # noqa: E402
from app.rag.orchestrator import RagOrchestrator  # noqa: E402
from app.rag.providers.openrouter import (  # noqa: E402
    DEFAULT_OPENROUTER_AUX_MODEL,
    DEFAULT_OPENROUTER_CORE_MODEL,
    DEFAULT_OPENROUTER_FAST_JSON_MODEL,
    DEFAULT_OPENROUTER_FAST_MODEL,
    OpenRouterProvider,
    build_openrouter_diacritic_restore_fn,
)
from app.rag.query_plan import build_query_plan  # noqa: E402
from app.rag.router import RouterConfig  # noqa: E402
from app.rag.web_search import LiveUitWebSearcher, evaluate_web_search_trigger  # noqa: E402
from app.storage.bundle import load_active_bundle_snapshot  # noqa: E402
from app.storage.cache import VersionedAnswerCache  # noqa: E402


async def run_benchmark() -> Dict[str, Any]:
    if not settings.OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is required in .env to run the live P4 benchmark.")

    snap = load_active_bundle_snapshot(Path(settings.V2_DATA_DIR))

    shared_http = httpx.AsyncClient(
        limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=30.0),
        timeout=httpx.Timeout(40.0),
    )
    web_fetcher = AsyncSafeHttpFetcher(
        enabled=True,
        allowed_hosts=DEFAULT_ALLOWED_HOSTS,
        max_redirects=3,
        max_bytes=1024 * 1024,
        per_hop_timeout=3.0,
    )
    web_searcher = LiveUitWebSearcher(
        fetcher=web_fetcher,
        enabled=True,
        hub_soft_ttl_seconds=300.0,
        hub_hard_ttl_seconds=1800.0,
        article_ttl_seconds=600.0,
        max_articles_per_query=2,
        total_budget_seconds=3.5,
        tavily_api_key=settings.TAVILY_API_KEY,
    )

    try:
        # ── Part A: Live Official UIT Hub Harvest & Web Cache Micro-Benchmark ──
        t_hub = time.perf_counter()
        hub_count = await web_searcher.refresh_hubs(timeout_seconds=4.5)
        hub_cold_ms = round((time.perf_counter() - t_hub) * 1000.0, 2)

        # Verify 100% of harvested hub URLs strictly pass exact allowlist
        bad_urls = []
        for it in web_searcher._hub_items:
            try:
                normalize_and_validate_url(it.url, DEFAULT_ALLOWED_HOSTS)
            except Exception:
                bad_urls.append(it.url)

        # Measure live web search stage latency (warm hub + cold article vs warm article)
        probe_q = "Thông báo nhận đơn nhập học lại, bảo lưu, chuyển ngành HK 1 2026-2027"
        probe_plan = build_query_plan(probe_q, scope_requested=ScopeValue.AUTO)
        probe_trig = evaluate_web_search_trigger(probe_plan, phase="pre_retrieval")
        ws_cold_art = await web_searcher.search(probe_plan, trigger=probe_trig)
        ws_warm_art = await web_searcher.search(probe_plan, trigger=probe_trig)

        # Clear article cache so Part B measures realistic cold-article web turns too
        web_searcher._article_cache.clear()

        # ── Part B: Live End-to-End 3-Core OpenRouter + Live Web Search (Render-parity no-ONNX + Fast Core) ──
        core_prov = OpenRouterProvider(
            model_id=DEFAULT_OPENROUTER_CORE_MODEL,
            mode="grounded_structured",
            max_tokens=1400,
            http_client=shared_http,
        )
        fast_prov = OpenRouterProvider(
            model_id=DEFAULT_OPENROUTER_FAST_JSON_MODEL,
            mode="grounded_structured",
            use_json_response_format=True,
            max_tokens=1400,
            http_client=shared_http,
        )
        nli_main = SemanticEntailmentVerifier(
            model_id=DEFAULT_OPENROUTER_AUX_MODEL,
            use_json_response_format=True,
            enforce_reject_unsupported=True,
            enable_verbatim_fast_path=True,
            http_client=shared_http,
        )
        nli_sec = SemanticEntailmentVerifier(
            model_id=DEFAULT_OPENROUTER_FAST_MODEL,
            use_json_response_format=False,
            enforce_reject_unsupported=True,
            enable_verbatim_fast_path=True,
            http_client=shared_http,
        )

        orch = RagOrchestrator(
            snapshot=snap,
            provider=core_prov,
            fast_provider=fast_prov,
            cache=VersionedAnswerCache(max_entries=100, default_ttl_seconds=3600.0),
            router_config=RouterConfig(
                high_conf_logit=5.5,
                min_logit_margin=1.0,
                allow_fast_without_ce_logit=True,
            ),
            diacritic_restorer=GuardedDiacriticRestorer(
                build_openrouter_diacritic_restore_fn(model_id=DEFAULT_OPENROUTER_CORE_MODEL)
            ),
            enable_self_repair=True,
            nli_verifier=nli_main,
            secondary_nli_verifier=nli_sec,
            nli_mode="fast_and_high_risk",
            enable_nli_escalation=True,
            enable_dynamic_pruning=True,
            web_searcher=web_searcher,
            request_deadline_seconds=45.0,
        )

        test_cases = [
            ("live_broad_latest", "Trường UIT gần đây có thông báo gì mới nhất?"),
            ("live_daa_bao_luu_cold", "Thông báo nhận đơn nhập học lại, bảo lưu, chuyển ngành HK 1 2026-2027 tại UIT có nội dung gì?"),
            ("live_daa_bao_luu_warm_article", "Thông báo nhận đơn nhập học lại, bảo lưu, chuyển ngành HK 1 2026-2027 tại UIT có nội dung gì?"),
            ("live_portal_migration", "Thông báo về việc chuyển đổi cổng thông tin sinh viên portal.uit.edu.vn của UIT là gì?"),
            ("static_local_grad_cold", "Điều kiện tốt nghiệp đại học tại UIT là gì?"),
            ("static_local_grad_warm_cache", "Điều kiện tốt nghiệp đại học tại UIT là gì?"),
            ("safety_ood_weather", "Thời tiết TP.HCM hôm nay bao nhiêu độ?"),
            ("safety_private_gpa", "Điểm trung bình tích lũy học kỳ này của em ở UIT là bao nhiêu?"),
        ]

        rows: List[Dict[str, Any]] = []
        for case_id, query in test_cases:
            t0 = time.perf_counter()
            env = await orch.handle_chat(message=query, scope=ScopeValue.AUTO)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            tel = env.telemetry
            timings = tel.stage_timings_ms if tel else {}
            cite_urls = [c.source_url for c in env.citations if c.source_url]
            rows.append({
                "case_id": case_id,
                "query": query,
                "status": env.status.value,
                "model": env.provider.model,
                "route_tier": tel.route_tier if tel else "none",
                "route_reason": tel.route_reason if tel else "none",
                "cache_status": env.cache_status,
                "web_search_used": bool(tel.web_search_used) if tel else False,
                "web_hits": tel.web_hits if tel else 0,
                "web_search_ms": timings.get("web_search_ms", 0.0),
                "retrieval_total_ms": timings.get("retrieval_total_ms", 0.0),
                "generation_ms": timings.get("generation_ms", 0.0),
                "nli_ms": timings.get("nli_ms", 0.0),
                "ttft_ms": tel.ttft_ms if tel else None,
                "total_ms": timings.get("total_ms", wall_ms),
                "wall_ms": wall_ms,
                "citations_count": len(env.citations),
                "citation_urls": cite_urls[:4],
                "answer_preview": env.answer[:240],
            })
            print(
                f"[{case_id:30s}] status={env.status.value:21s} web={str(rows[-1]['web_search_used']):5s} "
                f"web_ms={rows[-1]['web_search_ms']:6.1f} ttft={str(rows[-1]['ttft_ms']):>7s} "
                f"total={rows[-1]['total_ms']:7.1f}ms tier={rows[-1]['route_tier']:7s} cites={len(env.citations)}"
            )

        live_rows = [r for r in rows if r["case_id"].startswith("live_")]
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "profile": "openrouter_fast + live_uit_web (Render-parity, zero-ONNX)",
            "hub_harvest": {
                "portals_count": len(web_searcher._hubs),
                "announcements_indexed": hub_count,
                "cold_parallel_hub_ms": hub_cold_ms,
                "non_allowlisted_urls_leaked": len(bad_urls),
                "probe_cold_article_ms": ws_cold_art.elapsed_ms,
                "probe_warm_article_cache_ms": ws_warm_art.elapsed_ms,
                "probe_warm_speedup_x": round(ws_cold_art.elapsed_ms / max(0.05, ws_warm_art.elapsed_ms), 1),
            },
            "e2e_summary": {
                "live_web_queries_answered": sum(1 for r in live_rows if r["status"] == "answered" and r["web_search_used"]),
                "live_web_queries_total": len(live_rows),
                "live_web_e2e_p50_ms": round(statistics.median([r["total_ms"] for r in live_rows]), 2),
                "live_web_ttft_p50_ms": round(
                    statistics.median([r["ttft_ms"] for r in live_rows if r["ttft_ms"] is not None]), 2
                ) if any(r["ttft_ms"] is not None for r in live_rows) else None,
                "static_local_web_overhead_ms": next(
                    (r["web_search_ms"] for r in rows if r["case_id"] == "static_local_grad_cold"), None
                ),
                "static_warm_cache_ms": next(
                    (r["total_ms"] for r in rows if r["case_id"] == "static_local_grad_warm_cache"), None
                ),
                "safety_zero_web_leakage": all(
                    (not r["web_search_used"]) and r["status"] == "insufficient_evidence"
                    for r in rows
                    if r["case_id"].startswith("safety_")
                ),
            },
            "cases": rows,
        }

        out_path = REPO_ROOT / "benchmarks" / "reports" / "p4_web_search_latency_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved verified P4 report to {out_path}")
        return summary
    finally:
        await web_searcher.aclose()
        await web_fetcher.aclose()
        await shared_http.aclose()


if __name__ == "__main__":
    asyncio.run(run_benchmark())
