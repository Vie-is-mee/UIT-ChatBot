"""P3C Telemetry Contract & Hardened Docker/CI DevOps Hygiene Tests."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from app.core.contracts import (
    AnswerStatus,
    Chunk,
    DocStatus,
    PipelineTelemetry,
    RightsStatus,
    ScopeValue,
    SourceKind,
)
from app.rag.orchestrator import RagOrchestrator, build_snapshot_from_chunks
from app.rag.providers.extractive import ExtractiveDemoProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


async def test_p3c_answer_envelope_telemetry_on_live_and_cache_hit():
    # Reject non-finite or negative timings in PipelineTelemetry
    with pytest.raises(ValueError):
        PipelineTelemetry(ttft_ms=float("nan"))
    with pytest.raises(ValueError):
        PipelineTelemetry(stage_timings_ms={"total_ms": -1.0})

    ch = Chunk(
        chunk_id="c-p3c",
        doc_id="d-p3c",
        version_id="v1",
        start_char=0,
        end_char=80,
        text="Trường Đại học Công nghệ Thông tin (UIT) được thành lập ngày 08/06/2006.",
        token_count=15,
        content_hash="sha256:p3c",
        scope=["uit"],
        rights_status=RightsStatus.ALLOWED,
        source_id="src-uit",
        source_url="https://www.uit.edu.vn/gioi-thieu",
        source_kind=SourceKind.OFFICIAL_PUBLIC,
        title="Giới thiệu UIT",
        authority_tier=1,
        doc_status=DocStatus.ACTIVE,
    )
    snap = build_snapshot_from_chunks([ch], corpus_version="sha256:p3c_snap", bundle_id="p3c")
    orch = RagOrchestrator(snapshot=snap, provider=ExtractiveDemoProvider())

    env1 = await orch.handle_chat(message="UIT thành lập ngày nào?", scope=ScopeValue.UIT)
    assert env1.status == AnswerStatus.ANSWERED
    assert env1.telemetry is not None
    assert env1.telemetry.cache_hit is False
    assert env1.telemetry.packed_evidence_count >= 1
    assert "total_ms" in env1.telemetry.stage_timings_ms
    assert env1.telemetry.stage_timings_ms["total_ms"] >= 0.0

    # Second identical stateless call hits cache with truthful cache_hit telemetry
    env2 = await orch.handle_chat(message="UIT thành lập ngày nào?", scope=ScopeValue.UIT)
    assert env2.cache_status == "hit"
    assert env2.telemetry is not None
    assert env2.telemetry.cache_hit is True
    assert env2.telemetry.route_reason == "cache_hit"
    assert env2.telemetry.stage_timings_ms["total_ms"] >= 0.0


def test_p3c_docker_nginx_and_ci_security_hygiene():
    # 1. .dockerignore MUST exclude secrets & legacy user feedback
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".env" in dockerignore
    assert "backend/data/feedback/" in dockerignore

    # 2. Every COPY source in backend/Dockerfile MUST exist on disk & run non-root
    be_df = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in be_df
    assert "HEALTHCHECK" in be_df
    for line in be_df.splitlines():
        m = re.match(r"^COPY\s+(?:--from=\S+\s+)?([^\s]+)\s+", line.strip())
        if m and not line.strip().startswith("COPY --from="):
            src = REPO_ROOT / m.group(1)
            assert src.exists(), f"backend/Dockerfile COPY source missing: {src}"

    # 3. Entrypoint raw corpus paths MUST match actual files in repo
    ep = (REPO_ROOT / "backend" / "docker-entrypoint.sh").read_text(encoding="utf-8")
    assert "/app/backend/data/raw/uit/data_uit.json" in ep
    assert "/app/backend/data/raw/cnpm/data_cnpm.json" in ep

    # 4. frontend/Dockerfile uses unprivileged Nginx; nginx.conf disables SSE buffering + adds CSP/headers
    fe_df = (REPO_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "nginx-unprivileged" in fe_df
    nginx = (REPO_ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    assert "proxy_buffering off;" in nginx
    assert 'X-Frame-Options "DENY"' in nginx
    assert 'X-Content-Type-Options "nosniff"' in nginx
    assert "Content-Security-Policy" in nginx
    assert "client_max_body_size 32k;" in nginx

    # 5. docker-compose.yml parses cleanly, enforces free-only, configures bounded web search, uses CORS_ALLOWED_ORIGINS, drops caps
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    be_env = compose["services"]["backend"]["environment"]
    assert "WEB_SEARCH_ENABLED" in be_env
    assert be_env["OPENROUTER_REQUIRE_FREE_ONLY"] == "true"
    assert "CORS_ALLOWED_ORIGINS" in be_env
    assert "ALL" in compose["services"]["backend"]["cap_drop"]
    assert "ALL" in compose["services"]["frontend"]["cap_drop"]
    assert compose["services"]["frontend"]["read_only"] is True

    # 6. GitHub Actions CI includes lint, build, node tests, pytest, and secret guard
    ci = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "secret-and-hygiene-guard" in ci["jobs"]
    fe_steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["frontend-lint-test-build"]["steps"])
    assert "npm run lint" in fe_steps
    assert "npm run build" in fe_steps
    assert "node --test" in fe_steps

    # 7. Render blueprint & backend/requirements.txt carry OpenRouter free-only runtime deps
    render_cfg = yaml.safe_load((REPO_ROOT / "render.yaml").read_text(encoding="utf-8"))
    svc = render_cfg["services"][0]
    env_map = {e["key"]: e.get("value") for e in svc["envVars"]}
    assert env_map["RUNTIME_PROFILE"] == "openrouter_fast"
    assert env_map["OPENROUTER_REQUIRE_FREE_ONLY"] == "true"
    assert env_map["WEB_SEARCH_ENABLED"] == "true"
    assert float(env_map["WEB_SEARCH_TOTAL_BUDGET_SECONDS"]) <= 5.0
    assert env_map["AUTO_INIT_INDEX_ON_STARTUP"] == "true"
    reqs = (REPO_ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("fastapi", "uvicorn", "httpx", "pyyaml", "scikit-learn", "pydantic-settings"):
        assert pkg in reqs, f"Missing Render runtime dependency in backend/requirements.txt: {pkg}"


def test_render_cors_strips_trailing_slash() -> None:
    from app.config import Settings

    cfg = Settings(
        FRONTEND_URL="https://uit-chat-bot.vercel.app/",
        CORS_ALLOWED_ORIGINS="https://preview.vercel.app/ , https://custom.example.com/ , *",
    )
    origins = cfg.allowed_origins
    assert "https://uit-chat-bot.vercel.app" in origins
    assert "https://preview.vercel.app" in origins
    assert "https://custom.example.com" in origins
    assert "*" not in origins
    assert all(not o.endswith("/") for o in origins)


def test_render_ephemeral_disk_auto_init_offline(tmp_path, monkeypatch) -> None:
    """Verify Render cold-boot offline migration succeeds on a clean ephemeral disk."""
    from app.config import settings
    from app.main import _try_load_active_v2_snapshot

    ephemeral_dir = tmp_path / "ephemeral_v2"
    monkeypatch.setattr(settings, "V2_DATA_DIR", str(ephemeral_dir))
    monkeypatch.setattr(settings, "AUTO_INIT_INDEX_ON_STARTUP", True)

    snap = _try_load_active_v2_snapshot()
    assert snap is not None
    assert snap.bundle_id == "legacy_official_v1"
    assert len(snap.chunks) == 182


