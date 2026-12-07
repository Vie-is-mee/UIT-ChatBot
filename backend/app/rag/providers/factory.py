"""Single source of truth for the production `openrouter_fast` generation stack.

`app.main` (serving) and `benchmarks/uit_rag_bench/run_p5_failover_suite.py` (evaluation) both build
the stack here, so the benchmarked configuration is exactly the deployed one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import httpx

from app.config import settings
from app.rag.nli_verifier import SemanticEntailmentVerifier
from app.rag.providers.base import GeneratorProvider
from app.rag.providers.extractive import ExtractiveDemoProvider
from app.rag.providers.openrouter import (
    DEFAULT_OPENROUTER_AUX_MODEL,
    DEFAULT_OPENROUTER_CORE_MODEL,
    DEFAULT_OPENROUTER_FAST_JSON_MODEL,
    DEFAULT_OPENROUTER_FAST_MODEL,
    OpenRouterProvider,
    build_openrouter_diacritic_restore_fn,
)
from app.rag.providers.resilient import CircuitBreaker, ResilientProviderChain


@dataclass
class OpenRouterStack:
    primary: ResilientProviderChain
    fast: ResilientProviderChain
    nli_main: SemanticEntailmentVerifier
    nli_secondary: SemanticEntailmentVerifier
    restore_fn: Callable[[str], str]
    breakers: Dict[str, CircuitBreaker]


def build_openrouter_stack(
    shared_http: httpx.AsyncClient,
    *,
    core_model_id: Optional[str] = None,
    first_token_timeout_seconds: Optional[float] = None,
    attempt_timeout_seconds: Optional[float] = None,
    breaker_cooldown_seconds: Optional[float] = None,
    member_wrapper: Optional[Callable[[GeneratorProvider], GeneratorProvider]] = None,
) -> OpenRouterStack:
    """Build Primary/Fast failover chains (shared per-model breakers), NLI judges and restorer.

    Primary chain: core -> Super-VL (JSON) -> Lightning -> local extractive (degraded).
    Fast chain:    Super-VL (JSON) -> Lightning -> core -> local extractive (degraded).
    `member_wrapper` lets benchmarks inject faults (e.g. a stalled core) without touching serving code.
    """
    core = (core_model_id or settings.OPENROUTER_MODEL or "").strip() or DEFAULT_OPENROUTER_CORE_MODEL
    ft = settings.LLM_FIRST_TOKEN_TIMEOUT_SECONDS if first_token_timeout_seconds is None else first_token_timeout_seconds
    at = settings.LLM_ATTEMPT_TIMEOUT_SECONDS if attempt_timeout_seconds is None else attempt_timeout_seconds
    cd = settings.LLM_BREAKER_COOLDOWN_SECONDS if breaker_cooldown_seconds is None else breaker_cooldown_seconds
    wrap = member_wrapper or (lambda p: p)

    def member(model_id: str, *, json_mode: bool) -> GeneratorProvider:
        return wrap(OpenRouterProvider(
            model_id=model_id,
            mode="grounded_structured",
            use_json_response_format=json_mode,
            max_tokens=1400,
            max_retries=1,
            retry_on_timeout=False,
            timeout_seconds=at,
            first_token_timeout_seconds=ft,
            http_client=shared_http,
        ))

    # One breaker per upstream model, shared by both chains: a model that stalls for the Primary
    # chain is skipped by the Fast chain too until its cooldown ends.
    breakers = {
        m: CircuitBreaker(failure_threshold=3, cooldown_seconds=cd)
        for m in {core, DEFAULT_OPENROUTER_FAST_JSON_MODEL, DEFAULT_OPENROUTER_FAST_MODEL}
    }
    fallback = ExtractiveDemoProvider()
    primary = ResilientProviderChain(
        [
            member(core, json_mode=False),
            member(DEFAULT_OPENROUTER_FAST_JSON_MODEL, json_mode=True),
            member(DEFAULT_OPENROUTER_FAST_MODEL, json_mode=False),
        ],
        fallback=fallback,
        breakers=breakers,
    )
    fast = ResilientProviderChain(
        [
            member(DEFAULT_OPENROUTER_FAST_JSON_MODEL, json_mode=True),
            member(DEFAULT_OPENROUTER_FAST_MODEL, json_mode=False),
            member(core, json_mode=False),
        ],
        fallback=fallback,
        breakers=breakers,
    )
    nli_main = SemanticEntailmentVerifier(
        model_id=DEFAULT_OPENROUTER_AUX_MODEL,
        use_json_response_format=True,
        enforce_reject_unsupported=True,
        enable_verbatim_fast_path=True,
        timeout_seconds=12.0,
        max_retries=0,
        http_client=shared_http,
    )
    nli_secondary = SemanticEntailmentVerifier(
        model_id=DEFAULT_OPENROUTER_FAST_MODEL,
        use_json_response_format=False,
        enforce_reject_unsupported=True,
        enable_verbatim_fast_path=True,
        timeout_seconds=12.0,
        max_retries=0,
        http_client=shared_http,
    )
    # Short single-line task: fast model, tight timeout; the restorer fails open to the original query.
    restore_fn = build_openrouter_diacritic_restore_fn(model_id=DEFAULT_OPENROUTER_FAST_JSON_MODEL, timeout_seconds=ft)
    return OpenRouterStack(primary, fast, nli_main, nli_secondary, restore_fn, breakers)
