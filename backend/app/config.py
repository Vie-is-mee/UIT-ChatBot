"""Application configuration for UIT-ChatBot V2 (secure, offline-first defaults)."""
from __future__ import annotations

import os
from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(_BACKEND_DIR)


class Settings(BaseSettings):
    # ── Runtime profile & safety gates ────────────────────────────────────────
    RUNTIME_PROFILE: str = "extractive_demo"  # offline_ci|local_retrieval|extractive_demo|local_llm|cloud_eval|serve_online
    AUTO_INIT_INDEX_ON_STARTUP: bool = False
    ENABLE_LEGACY_DEBUG_ROUTES: bool = False
    ENABLE_ADMIN_METRICS: bool = False
    ALLOW_SILENT_PROVIDER_FALLBACK: bool = False
    ADMIN_TOKEN: str = ""

    # ── Provider API keys (optional; never required for offline/extractive) ───
    GOOGLE_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = ""
    OPENROUTER_REQUIRE_FREE_ONLY: bool = True
    OPENROUTER_SITE_URL: str = "https://github.com/Vie-is-mee/UIT-ChatBot"
    OPENROUTER_APP_NAME: str = "UIT-RAG"
    # Failover chain (P5): abandon a model that sends no token in time, skip it while its breaker is open
    LLM_FIRST_TOKEN_TIMEOUT_SECONDS: float = 10.0
    LLM_ATTEMPT_TIMEOUT_SECONDS: float = 25.0
    LLM_BREAKER_COOLDOWN_SECONDS: float = 120.0
    # Degraded (extractive) answers need a confident cross-encoder match; calibrated on dev_p1 only
    LLM_DEGRADED_MIN_RERANK_LOGIT: float = 1.2

    LLM_MODEL: str = "models/gemini-2.5-flash-lite"
    LLM_FALLBACK_MODEL: str = "models/gemini-2.5-flash"
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    LOCAL_EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    LOCAL_RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    # ── Generation & retrieval budgets ────────────────────────────────────────
    MAX_TOKENS: int = 1536
    GEMINI_SHORT_OUTPUT_TOKENS: int = 512
    GEMINI_DEFAULT_OUTPUT_TOKENS: int = 1536
    GEMINI_LONG_OUTPUT_TOKENS: int = 3072
    GROQ_DEFAULT_OUTPUT_TOKENS: int = 1536
    GROQ_LONG_OUTPUT_TOKENS: int = 3072
    TEMPERATURE: float = 0.2
    GEMINI_THINKING_BUDGET: int = 0
    LLM_TRANSIENT_RETRIES: int = 1
    LLM_QUERY_REWRITE_ENABLED: bool = False
    ALLOW_SECOND_LLM_PASS: bool = False

    TOP_K_RETRIEVAL: int = 5
    CANDIDATE_POOL_K: int = 20
    RRF_K: int = 60
    MAX_CHUNKS_PER_DOC: int = 3
    MAX_EVIDENCE_CHARS: int = 4500
    MAX_INPUT_LENGTH: int = 1000
    MAX_REQUEST_BODY_BYTES: int = 32768

    # Preserved strictly as frozen legacy A0 constant (dead code for unit-norm vectors; see F06)
    SIMILARITY_THRESHOLD: float = 80.0
    LEGACY_A0_L2_THRESHOLD: float = 80.0

    # ── Concurrency, queueing, and monotonic deadlines ────────────────────────
    CONCURRENCY_LIMIT: int = 2
    QUEUE_LIMIT: int = 8
    QUEUE_WAIT_SECONDS: float = 2.0
    REQUEST_DEADLINE_SECONDS: float = 20.0

    # ── Sessions & Rate Limiting ──────────────────────────────────────────────
    MAX_HISTORY_TURNS: int = 3
    SESSION_TTL_SECONDS: int = 60 * 60 * 24 * 7  # 7 days
    SESSION_MAX_ENTRIES: int = 1000
    SESSION_LEASE_TTL_SECONDS: float = 35.0
    RATE_LIMIT_MAX_REQUESTS: int = 30
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_MAX_BUCKETS: int = 2048

    # ── Cache ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = ""
    CACHE_TTL: int = 3600
    CACHE_MAX_ENTRIES: int = 500
    FRONTEND_URL: str = "http://localhost:5173"
    CORS_ALLOWED_ORIGINS: str = ""

    # ── Web RAG (strictly OFF by default in CI/offline; SSRF-pinned async live search when enabled) ──
    WEB_SEARCH_ENABLED: bool = False
    WEB_SEARCH_TIMEOUT: int = 8
    WEB_SEARCH_MAX_RESULTS: int = 2
    WEB_SEARCH_MAX_BYTES: int = 1 * 1024 * 1024
    WEB_SEARCH_MAX_REDIRECTS: int = 3
    WEB_SEARCH_HUB_TTL_SECONDS: int = 300
    WEB_SEARCH_HUB_SWR_SECONDS: int = 1800
    WEB_SEARCH_PAGE_TTL_SECONDS: int = 600
    WEB_SEARCH_TOTAL_BUDGET_SECONDS: float = 3.5
    TAVILY_API_KEY: str = ""

    # ── Data paths ────────────────────────────────────────────────────────────
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    REPO_ROOT: str = os.path.dirname(BASE_DIR)

    RAW_UIT_PATH: str = os.path.join(BASE_DIR, "data", "raw", "uit", "data_uit.json")
    RAW_CNPM_PATH: str = os.path.join(BASE_DIR, "data", "raw", "cnpm", "data_cnpm.json")

    FAISS_UIT_PATH: str = os.path.join(BASE_DIR, "data", "vector_db", "uit_index", "index.faiss")
    DATA_UIT_PATH: str = os.path.join(BASE_DIR, "data", "processed", "uit", "chunks.json")

    FAISS_CNPM_PATH: str = os.path.join(BASE_DIR, "data", "vector_db", "cnpm_index", "index.faiss")
    DATA_CNPM_PATH: str = os.path.join(BASE_DIR, "data", "processed", "cnpm", "chunks.json")

    V2_DATA_DIR: str = os.path.join(REPO_ROOT, "data", "v2")
    V2_RUNTIME_DIR: str = os.path.join(REPO_ROOT, "data", "v2", "runtime")
    SOURCE_REGISTRY_PATH: str = os.path.join(REPO_ROOT, "configs", "source_registry.yaml")

    model_config = SettingsConfigDict(
        env_file=(os.path.join(_REPO_ROOT, ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def groq_api_keys(self) -> list[str]:
        if not self.GROQ_API_KEY:
            return []
        return [k.strip() for k in self.GROQ_API_KEY.split(",") if k.strip()]

    @property
    def allowed_origins(self) -> list[str]:
        defaults = [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]
        if self.FRONTEND_URL:
            defaults.append(self.FRONTEND_URL.strip().rstrip("/"))
        if self.CORS_ALLOWED_ORIGINS:
            for item in self.CORS_ALLOWED_ORIGINS.split(","):
                item = item.strip().rstrip("/")
                if item:
                    defaults.append(item)
        # Preserve order and deduplicate; never allow wildcard when credentials are enabled
        out: list[str] = []
        for origin in defaults:
            if origin and origin != "*" and origin not in out:
                out.append(origin)
        return out


settings = Settings()
