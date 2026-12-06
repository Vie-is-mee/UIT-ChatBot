"""FastAPI application entrypoint for UIT-ChatBot V2 (fixes F13, F07, F11, F12).

- Zero cloud API calls or silent index building on startup.
- Explicit readiness vs liveness probes (/health/live, /health/ready).
- Bounded request body size middleware (413 Payload Too Large).
- Explicit CORS allowlist (no wildcard with credentials).
- Loads active immutable V2 bundle if present (else stays unready/503 cleanly until built/activated).
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.chat import router as v1_chat_router
from app.api.feedback import router as v1_feedback_router
from app.api.session import router as v1_session_router
from app.api.v2 import BoundedRateLimiter, health_router, router as v2_router
from app.config import settings
from app.rag.orchestrator import CorpusSnapshot, RagOrchestrator
from app.services.cache import answer_cache, close_redis_client, init_redis_client
from app.storage.feedback import FeedbackStore
from app.storage.session import SessionStore
from app.utils.logger import app_logger


def _try_load_active_v2_snapshot() -> Optional[CorpusSnapshot]:
    """Load currently activated immutable corpus bundle if present on disk.

    Offline-first invariant (F13): NEVER builds or calls cloud APIs on startup unless
    `AUTO_INIT_INDEX_ON_STARTUP=true` is explicitly opted in (e.g. Render ephemeral disk deploy),
    in which case it runs strictly offline local migration from `backend/data/raw/` only.
    """
    data_dir = Path(settings.V2_DATA_DIR)
    try:
        from app.storage.bundle import load_active_bundle_snapshot

        return load_active_bundle_snapshot(data_dir)
    except FileNotFoundError:
        if not settings.AUTO_INIT_INDEX_ON_STARTUP:
            return None
        try:
            from app.ingestion.migrate_legacy import migrate_legacy_corpus
            from app.ingestion.registry import SourceRegistry
            from app.storage.bundle import activate_bundle, build_staged_bundle, load_active_bundle_snapshot

            reg = SourceRegistry.from_yaml(Path(settings.SOURCE_REGISTRY_PATH))
            out = migrate_legacy_corpus(
                raw_uit_path=Path(settings.RAW_UIT_PATH),
                raw_cnpm_path=Path(settings.RAW_CNPM_PATH),
                registry=reg,
                allow_limited_local=True,
            )
            build_staged_bundle(
                data_dir=data_dir,
                bundle_id="legacy_official_v1",
                corpus_version=out.corpus_version,
                splitter_version="legacy_fixed_chunks_v1",
                rights_policy="local_limited_pending_owner_review",
                sources=out.sources,
                documents=out.documents,
                chunks=out.chunks,
                quarantine_report=out.quarantine_report,
            )
            activate_bundle(data_dir, "legacy_official_v1", from_staging=True)
            app_logger.info("Initialized offline corpus bundle legacy_official_v1 (AUTO_INIT_INDEX_ON_STARTUP=true).")
            return load_active_bundle_snapshot(data_dir)
        except Exception as exc:
            app_logger.warning("Offline bundle auto-init failed: %s", type(exc).__name__)
            return None
    except Exception as exc:
        app_logger.warning("Active corpus bundle could not be loaded: %s", type(exc).__name__)
        return None


def create_app(
    *,
    snapshot: Optional[CorpusSnapshot] = None,
    session_store: Optional[SessionStore] = None,
    feedback_store: Optional[FeedbackStore] = None,
    provider=None,
    concurrency_limit: Optional[int] = None,
    queue_limit: Optional[int] = None,
    queue_wait_seconds: Optional[float] = None,
    request_deadline_seconds: Optional[float] = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        app_logger.info(
            "Starting UIT-RAG | profile=%s | web_live=%s | auto_init=%s",
            settings.RUNTIME_PROFILE,
            settings.WEB_SEARCH_ENABLED,
            settings.AUTO_INIT_INDEX_ON_STARTUP,
        )
        if settings.REDIS_URL:
            init_redis_client()

        active_snap = snapshot if snapshot is not None else _try_load_active_v2_snapshot()
        runtime_dir = Path(settings.V2_RUNTIME_DIR)
        sess_store = session_store or SessionStore(
            db_path=runtime_dir / "sessions.db",
            ttl_seconds=settings.SESSION_TTL_SECONDS,
            max_sessions=settings.SESSION_MAX_ENTRIES,
            max_history_turns=settings.MAX_HISTORY_TURNS,
            lease_ttl_seconds=settings.SESSION_LEASE_TTL_SECONDS,
        )
        fb_store = feedback_store or FeedbackStore(db_path=runtime_dir / "feedback.db")

        shared_http = None
        fast_reranker = None
        web_searcher = None
        web_fetcher = None
        orch_kwargs = {}
        eff_provider = provider
        if settings.WEB_SEARCH_ENABLED:
            from app.ingestion.safe_fetch import AsyncSafeHttpFetcher
            from app.rag.web_search import LiveUitWebSearcher

            web_fetcher = AsyncSafeHttpFetcher(
                enabled=True,
                max_redirects=settings.WEB_SEARCH_MAX_REDIRECTS,
                max_bytes=settings.WEB_SEARCH_MAX_BYTES,
                per_hop_timeout=min(3.0, max(1.0, float(settings.WEB_SEARCH_TOTAL_BUDGET_SECONDS))),
            )
            web_searcher = LiveUitWebSearcher(
                fetcher=web_fetcher,
                enabled=True,
                hub_soft_ttl_seconds=float(settings.WEB_SEARCH_HUB_TTL_SECONDS),
                hub_hard_ttl_seconds=float(settings.WEB_SEARCH_HUB_SWR_SECONDS),
                article_ttl_seconds=float(settings.WEB_SEARCH_PAGE_TTL_SECONDS),
                max_articles_per_query=settings.WEB_SEARCH_MAX_RESULTS,
                total_budget_seconds=float(settings.WEB_SEARCH_TOTAL_BUDGET_SECONDS),
                tavily_api_key=settings.TAVILY_API_KEY,
            )
            orch_kwargs["web_searcher"] = web_searcher
        if eff_provider is None and settings.RUNTIME_PROFILE == "openrouter_fast" and not settings.OPENROUTER_API_KEY:
            app_logger.warning(
                "RUNTIME_PROFILE=openrouter_fast requested without OPENROUTER_API_KEY; falling back to extractive_demo."
            )
        if eff_provider is None and settings.RUNTIME_PROFILE == "openrouter_fast" and settings.OPENROUTER_API_KEY:
            import httpx
            from app.rag.diacritics import GuardedDiacriticRestorer
            from app.rag.nli_verifier import SemanticEntailmentVerifier
            from app.rag.providers.openrouter import (
                DEFAULT_OPENROUTER_AUX_MODEL,
                DEFAULT_OPENROUTER_CORE_MODEL,
                DEFAULT_OPENROUTER_FAST_JSON_MODEL,
                DEFAULT_OPENROUTER_FAST_MODEL,
                OpenRouterProvider,
                build_openrouter_diacritic_restore_fn,
            )
            from app.rag.retrievers.reranker import create_fast_mmarco_reranker
            from app.rag.router import RouterConfig

            shared_http = httpx.AsyncClient(
                limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=30.0),
                timeout=httpx.Timeout(40.0),
            )
            core_model_id = (settings.OPENROUTER_MODEL or "").strip() or DEFAULT_OPENROUTER_CORE_MODEL
            eff_provider = OpenRouterProvider(
                model_id=core_model_id,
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
            fast_reranker = create_fast_mmarco_reranker(max_candidates=8, max_length=192, batch_size=8, local_files_only=True)
            orch_kwargs.update({
                "fast_provider": fast_prov,
                "reranker": fast_reranker,
                "router_config": RouterConfig(
                    high_conf_logit=5.5,
                    min_logit_margin=1.0,
                    allow_fast_without_ce_logit=True,
                ),
                "diacritic_restorer": GuardedDiacriticRestorer(
                    build_openrouter_diacritic_restore_fn(model_id=core_model_id)
                ),
                "enable_self_repair": True,
                "nli_verifier": nli_main,
                "secondary_nli_verifier": nli_sec,
                "nli_mode": "fast_and_high_risk",
                "enable_nli_escalation": True,
                "enable_dynamic_pruning": True,
                "pruning_min_logit": 6.5,
                "pruning_min_margin": 3.0,
            })

        orch = RagOrchestrator(
            snapshot=active_snap,
            provider=eff_provider,
            cache=answer_cache,
            session_store=sess_store,
            concurrency_limit=concurrency_limit or settings.CONCURRENCY_LIMIT,
            queue_limit=queue_limit if queue_limit is not None else settings.QUEUE_LIMIT,
            queue_wait_seconds=queue_wait_seconds or settings.QUEUE_WAIT_SECONDS,
            request_deadline_seconds=request_deadline_seconds or settings.REQUEST_DEADLINE_SECONDS,
            **orch_kwargs,
        )
        application.state.orchestrator = orch
        application.state.feedback_store = fb_store
        application.state.rate_limiter = BoundedRateLimiter(
            max_requests=settings.RATE_LIMIT_MAX_REQUESTS,
            window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
            max_buckets=settings.RATE_LIMIT_MAX_BUCKETS,
        )
        warmup_task = None
        web_warmup_task = None
        if fast_reranker is not None or web_searcher is not None:
            import asyncio

            if fast_reranker is not None:
                async def _warm_reranker() -> None:
                    try:
                        await asyncio.to_thread(fast_reranker._ensure_loaded)
                        app_logger.info("Pre-warmed fast ONNX reranker in background.")
                    except Exception as exc:
                        app_logger.warning("Background reranker warmup skipped: %s", type(exc).__name__)

                warmup_task = asyncio.create_task(_warm_reranker())

            if web_searcher is not None:
                async def _warm_web_hubs() -> None:
                    try:
                        cnt = await web_searcher.warm_hubs()
                        app_logger.info("Pre-warmed %d live official UIT web announcements in background.", cnt)
                    except Exception as exc:
                        app_logger.warning("Background UIT web hub warmup skipped: %s", type(exc).__name__)

                web_warmup_task = asyncio.create_task(_warm_web_hubs())
        yield
        if warmup_task is not None and not warmup_task.done():
            warmup_task.cancel()
        if web_warmup_task is not None and not web_warmup_task.done():
            web_warmup_task.cancel()
        if web_searcher is not None:
            await web_searcher.aclose()
        if web_fetcher is not None:
            await web_fetcher.aclose()
        if fast_reranker is not None:
            fast_reranker.close()
        if shared_http is not None:
            await shared_http.aclose()
        close_redis_client()
        app_logger.info("UIT-RAG stopped cleanly.")

    application = FastAPI(
        title="UIT-RAG — Evidence-Grounded Vietnamese RAG API",
        description="Independent student-built Vietnamese Evidence-Grounded RAG & Retrieval Lab.",
        version="2.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def enforce_max_body_size(request: Request, call_next):
        limit = settings.MAX_REQUEST_BODY_BYTES
        cl = request.headers.get("content-length")
        if cl:
            try:
                if int(cl) > limit:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "schema_version": "2.0",
                            "error_code": "payload_too_large",
                            "message": f"Request body exceeds {limit} bytes.",
                            "retryable": False,
                        },
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={
                        "schema_version": "2.0",
                        "error_code": "invalid_content_length",
                        "message": "Invalid Content-Length header.",
                        "retryable": False,
                    },
                )
        # Incremental bounded read protects against chunked-encoding memory exhaustion DoS
        chunks = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                return JSONResponse(
                    status_code=413,
                    content={
                        "schema_version": "2.0",
                        "error_code": "payload_too_large",
                        "message": f"Request body exceeds {limit} bytes.",
                        "retryable": False,
                    },
                )
            chunks.append(chunk)
        request._body = b"".join(chunks)

        # Defense-in-depth CSRF Origin check for cookie-only mutations
        if request.method in {"POST", "DELETE", "PUT", "PATCH"}:
            has_header_auth = bool(request.headers.get("X-Owner-Token") or request.headers.get("Authorization"))
            has_cookie_auth = bool(request.cookies.get("uit_rag_owner_token"))
            origin = request.headers.get("Origin", "").strip()
            if has_cookie_auth and not has_header_auth and origin and origin not in settings.allowed_origins:
                return JSONResponse(
                    status_code=403,
                    content={
                        "schema_version": "2.0",
                        "error_code": "csrf_origin_rejected",
                        "message": "Cross-origin cookie-authenticated mutation rejected.",
                        "retryable": False,
                    },
                )
        return await call_next(request)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Owner-Token", "X-API-Key", "X-Admin-Token"],
    )

    application.include_router(health_router, tags=["Health"])
    application.include_router(v2_router, prefix="/api/v2", tags=["API v2"])
    application.include_router(v1_chat_router, prefix="/api/v1", tags=["Legacy v1 Compat"])
    application.include_router(v1_feedback_router, prefix="/api/v1", tags=["Legacy v1 Compat"])
    application.include_router(v1_session_router, prefix="/api/v1", tags=["Legacy v1 Compat"])

    @application.get("/")
    async def root():
        return {
            "status": "ok",
            "service": "UIT-RAG (Independent Student Research Project)",
            "api_canonical": "/api/v2",
            "profile": settings.RUNTIME_PROFILE,
        }

    @application.get("/health")
    async def legacy_health(request: Request):
        orch = getattr(request.app.state, "orchestrator", None)
        ready = orch is not None and orch.is_ready()
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "healthy" if ready else "degraded",
                "version": "2.0.0",
                "profile": settings.RUNTIME_PROFILE,
            },
        )

    return application


app = create_app()
