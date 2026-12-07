"""Canonical Pydantic v2 domain and API contracts (extra='forbid' at trust boundaries)."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def normalize_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(normalize_nfc(text).encode("utf-8")).hexdigest()


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceKind(str, Enum):
    OFFICIAL_PUBLIC = "official_public"
    AUTHORIZED_LOCAL = "authorized_local"
    SYNTHETIC = "synthetic"
    UNVERIFIED_LEGACY = "unverified_legacy"


class RightsStatus(str, Enum):
    ALLOWED = "allowed"
    LIMITED = "limited"
    UNKNOWN = "unknown"
    DENIED = "denied"


class DocStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    WITHDRAWN = "withdrawn"
    QUARANTINED = "quarantined"


class ScopeValue(str, Enum):
    AUTO = "auto"
    UIT = "uit"
    CNPM = "cnpm"


class QueryIntent(str, Enum):
    FACTOID = "factoid"
    LIST = "list"
    COMPARISON = "comparison"
    PROCEDURAL = "procedural"
    HISTORY = "history"
    STORY = "story"
    OTHER = "other"


class TemporalMode(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    UNSPECIFIED = "unspecified"


class PrivacyClass(str, Enum):
    PUBLIC_STATELESS = "public_stateless"
    SESSION_CONTEXT = "session_context"
    SENSITIVE = "sensitive"


class RetrievalStatus(str, Enum):
    OK = "ok"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"
    INCOMPATIBLE = "incompatible"
    TIMEOUT = "timeout"
    ERROR = "error"


class FreshnessState(str, Enum):
    FRESH_ENOUGH = "FRESH_ENOUGH"
    HISTORICAL_VALID = "HISTORICAL_VALID"
    UNKNOWN_DATE = "UNKNOWN_DATE"
    STALE = "STALE"
    CONFLICT = "CONFLICT"
    UNAVAILABLE = "UNAVAILABLE"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NEEDS_CLARIFICATION = "needs_clarification"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"
    ERROR = "error"


class ClaimSupportStatus(str, Enum):
    SPAN_VERIFIED = "span_verified"
    UNVERIFIED = "unverified"
    CONFLICTING = "conflicting"


class SemanticStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    NOT_CHECKED = "not_checked"


class RuntimeProfile(str, Enum):
    OFFLINE_CI = "offline_ci"
    LOCAL_RETRIEVAL = "local_retrieval"
    EXTRACTIVE_DEMO = "extractive_demo"
    LOCAL_LLM = "local_llm"
    CLOUD_EVAL = "cloud_eval"
    SERVE_ONLINE = "serve_online"


class SourceRecord(StrictModel):
    source_id: str
    canonical_url: Optional[str] = None
    source_kind: SourceKind
    publisher: str
    authority_tier: int = Field(ge=1, le=5)  # 1 = highest official regulation, 5 = unverified
    scope: List[Literal["uit", "cnpm"]]
    rights_status: RightsStatus
    license_ref: str = "unspecified"
    fetch_policy: Literal["offline_only", "allowlisted_cli", "quarantined"] = "offline_only"
    owner_review_status: Literal["pending", "approved_local", "approved_public", "denied"] = "pending"


class DocumentVersion(StrictModel):
    doc_id: str
    version_id: str
    source_id: str
    content_hash: str
    title: str
    language: str = "vi"
    published_at: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    retrieved_at: Optional[str] = None
    last_verified_at: Optional[str] = None
    date_precision: Literal["day", "month", "year", "unknown"] = "unknown"
    date_source: str = "unknown"
    status: DocStatus = DocStatus.ACTIVE
    supersedes: List[str] = Field(default_factory=list)
    scope: List[Literal["uit", "cnpm"]]
    cohort: Optional[str] = None
    program: Optional[str] = None
    parser_version: str = "legacy_json_v1"
    raw_checksum: str
    sections: List[str] = Field(default_factory=list)
    source_url: Optional[str] = None
    source_kind: SourceKind = SourceKind.UNVERIFIED_LEGACY
    authority_tier: int = Field(default=3, ge=1, le=5)
    rights_status: RightsStatus = RightsStatus.UNKNOWN


class Chunk(StrictModel):
    chunk_id: str
    doc_id: str
    version_id: str
    section_id: str = "sec-0"
    heading_path: List[str] = Field(default_factory=list)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str
    page: Optional[int] = Field(default=None, ge=1)
    table_ref: Optional[str] = None
    token_count: int = Field(ge=0)
    content_hash: str
    scope: List[Literal["uit", "cnpm"]]
    rights_status: RightsStatus
    source_id: str
    source_url: Optional[str] = None
    source_kind: SourceKind = SourceKind.UNVERIFIED_LEGACY
    title: str = ""
    authority_tier: int = Field(default=3, ge=1, le=5)
    doc_status: DocStatus = DocStatus.ACTIVE
    published_at: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    retrieved_at: Optional[str] = None
    last_verified_at: Optional[str] = None
    cohort: Optional[str] = None
    program: Optional[str] = None

    @field_validator("end_char")
    @classmethod
    def check_span(cls, v: int, info):
        start = info.data.get("start_char", 0)
        if v < start:
            raise ValueError("end_char must be >= start_char")
        return v


class EvidenceRef(StrictModel):
    evidence_id: str
    chunk_id: str
    doc_id: str
    version_id: str
    span_start: int = Field(ge=0)
    span_end: int = Field(ge=0)
    quote: str
    source_id: str
    source_kind: SourceKind
    source_url: Optional[str] = None
    title: str
    page: Optional[int] = None
    published_at: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    retrieved_at: Optional[str] = None
    last_verified_at: Optional[str] = None
    as_of: str
    applicability: str


class EmbeddingFingerprint(StrictModel):
    provider: str
    model_id: str
    revision: str = "unspecified"
    dim: int = Field(ge=1)
    metric: Literal["ip", "l2_squared", "cosine"] = "ip"
    normalized: bool = True
    doc_role: str = "RETRIEVAL_DOCUMENT"
    query_role: str = "RETRIEVAL_QUERY"
    fixture_only: bool = False


class IndexManifest(StrictModel):
    schema_version: str = "2.0"
    bundle_id: str
    corpus_version: str
    splitter_version: str
    rights_policy: str
    bm25_config: Dict[str, Any]
    embedding_fingerprint: Optional[EmbeddingFingerprint] = None
    faiss_metric: Optional[Literal["ip", "l2_squared"]] = None
    dim: Optional[int] = None
    num_documents: int = Field(ge=0)
    num_chunks: int = Field(ge=0)
    num_vectors: int = Field(default=0, ge=0)
    id_mapping_sha256: str
    component_sha256: Dict[str, str]
    source_manifest_sha256: str
    created_at_utc: str
    git_commit: str
    build_status: Literal["staged", "validated", "active", "rolled_back"] = "validated"


class QuarantineEntry(StrictModel):
    legacy_scope: Literal["uit", "cnpm"]
    row_index: int
    reason_code: str
    host: Optional[str] = None
    content_hash: str
    rights_status: RightsStatus = RightsStatus.UNKNOWN


class QuarantineReport(StrictModel):
    schema_version: str = "2.0"
    created_at_utc: str
    total_raw_rows: int
    eligible_rows: int
    quarantined_rows: int
    counts_by_reason: Dict[str, int]
    counts_by_host: Dict[str, int]
    entries: List[QuarantineEntry]


class QueryPlan(StrictModel):
    query_id: str
    original_text: str
    normalized_text: str
    standalone_query: Optional[str] = None
    scope_requested: ScopeValue = ScopeValue.AUTO
    scope_effective: List[Literal["uit", "cnpm"]]
    intent: QueryIntent = QueryIntent.OTHER
    temporal_mode: TemporalMode = TemporalMode.UNSPECIFIED
    as_of_date: str
    requested_cohort: Optional[str] = None
    requested_program: Optional[str] = None
    requested_academic_year: Optional[str] = None
    entities: List[str] = Field(default_factory=list)
    exact_terms: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    rewrite_used: bool = False
    rewrite_reason: Optional[str] = None
    candidate_budget: int = Field(default=20, ge=1, le=200)
    privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS
    live_allowed: bool = False
    mode: Literal["normal", "story"] = "normal"


class Candidate(StrictModel):
    chunk_id: str
    doc_id: str
    version_id: str
    retriever: str
    rank: int = Field(ge=1)
    raw_score: float
    score_type: Literal[
        "bm25",
        "tfidf_cosine",
        "l2_squared",
        "cosine",
        "rrf",
        "cross_logit",
        "web_relevance",
        "web_digest",
    ]
    provenance: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("raw_score")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("raw_score must be finite")
        return float(v)


class RetrievalResult(StrictModel):
    status: RetrievalStatus
    candidates: List[Candidate] = Field(default_factory=list)
    retriever_id: str
    index_fingerprint: str = ""
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    reason_code: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    degraded: bool = False

    @field_validator("elapsed_ms")
    @classmethod
    def check_elapsed_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("elapsed_ms must be finite")
        return float(v)


class ClaimUnit(StrictModel):
    claim_id: str
    kind: Literal["fact", "clarification", "limitation", "intro"] = "fact"
    text: str
    evidence_ids: List[str] = Field(default_factory=list)
    support_status: ClaimSupportStatus = ClaimSupportStatus.UNVERIFIED
    semantic_status: SemanticStatus = SemanticStatus.NOT_CHECKED
    rejection_reason: Optional[str] = None


class ProviderInfo(StrictModel):
    mode: str
    provider_id: str = "local"
    model: Optional[str] = None
    stream_mode: Literal["native_verified_units", "buffered_verified", "cache_hit"] = "buffered_verified"
    fixture_only: bool = False
    degraded: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class PipelineTelemetry(StrictModel):
    """Non-sensitive execution telemetry for UI observability and latency waterfalls."""

    route_tier: Literal["single", "primary", "fast"] = "single"
    route_reason: str = "default"
    cache_hit: bool = False
    dynamic_pruned: bool = False
    packed_evidence_count: int = Field(default=0, ge=0)
    self_repair_applied: bool = False
    nli_escalated: bool = False
    web_search_used: bool = False
    web_search_reason: str = ""
    web_hits: int = Field(default=0, ge=0)
    stage_timings_ms: Dict[str, float] = Field(default_factory=dict)
    ttft_ms: Optional[float] = None
    top_rerank_logit: Optional[float] = None

    @field_validator("ttft_ms")
    @classmethod
    def check_ttft_finite(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        if not math.isfinite(v) or v < 0:
            raise ValueError("ttft_ms must be finite and >= 0")
        return round(float(v), 2)

    @field_validator("stage_timings_ms")
    @classmethod
    def check_timings_finite(cls, v: Dict[str, float]) -> Dict[str, float]:
        clean: Dict[str, float] = {}
        for k, val in (v or {}).items():
            f = float(val)
            if not math.isfinite(f) or f < 0:
                raise ValueError(f"stage timing {k!r} must be finite and >= 0")
            clean[str(k)[:48]] = round(f, 2)
        return clean


class AnswerEnvelope(StrictModel):
    schema_version: str = "2.0"
    request_id: str
    turn_id: str
    status: AnswerStatus
    answer: str
    claims: List[ClaimUnit] = Field(default_factory=list)
    citations: List[EvidenceRef] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    scope: List[Literal["uit", "cnpm"]]
    as_of_date: str
    freshness_state: FreshnessState = FreshnessState.UNKNOWN_DATE
    corpus_version: str
    provider: ProviderInfo
    warnings: List[str] = Field(default_factory=list)
    trace_id: str
    session_revision: Optional[int] = None
    cache_status: Literal["hit", "miss", "bypass"] = "bypass"
    telemetry: Optional[PipelineTelemetry] = None


class ChatRequestV2(StrictModel):
    message: str = Field(min_length=1, max_length=1000)
    scope: ScopeValue = ScopeValue.AUTO
    session_id: Optional[str] = None
    client_request_id: Optional[str] = Field(default=None, min_length=8, max_length=128)
    expected_revision: Optional[int] = Field(default=None, ge=0)
    as_of_date: Optional[str] = None
    mode: Literal["normal", "story"] = "normal"
    allow_live: bool = False

    @field_validator("message")
    @classmethod
    def check_non_blank(cls, v: str) -> str:
        norm = normalize_nfc(v).strip()
        if not norm:
            raise ValueError("message must not be blank")
        return norm

    @field_validator("as_of_date")
    @classmethod
    def check_as_of_date(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        from datetime import datetime

        raw = v.strip()
        try:
            datetime.strptime(raw, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("as_of_date must be a valid ISO YYYY-MM-DD date") from exc
        return raw


class SessionCreateRequestV2(StrictModel):
    scope: ScopeValue = ScopeValue.UIT


class SessionCreateResponse(StrictModel):
    schema_version: str = "2.0"
    session_id: str
    owner_token: str
    revision: int
    expires_at_utc: str


class SessionTurnSummary(StrictModel):
    turn_id: str
    turn_seq: int
    question: str
    answer: str
    scope: List[Literal["uit", "cnpm"]]
    status: AnswerStatus
    evidence_ids: List[str] = Field(default_factory=list)
    created_at_utc: str


class SessionHistoryResponse(StrictModel):
    schema_version: str = "2.0"
    session_id: str
    revision: int
    turn_count: int
    expires_at_utc: str
    turns: List[SessionTurnSummary]


class CancelTurnResponse(StrictModel):
    schema_version: str = "2.0"
    turn_id: str
    status: Literal["cancelled", "already_final", "not_found"]


class FeedbackRequestV2(StrictModel):
    message_id: str = Field(min_length=4, max_length=128)
    session_id: str = Field(min_length=8, max_length=128)
    rating: Literal["like", "dislike"]
    consent_store_note: bool = False
    note: Optional[str] = Field(default=None, max_length=300)


class ErrorResponse(StrictModel):
    schema_version: str = "2.0"
    error_code: str
    message: str
    retryable: bool = False
    request_id: Optional[str] = None
