"""Role-separated dense embedders and DenseRetriever (fixes F03, F04, F06)."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.core.budgets import RequestBudget
from app.core.contracts import (
    Candidate,
    Chunk,
    EmbeddingFingerprint,
    PrivacyClass,
    QueryPlan,
    RetrievalResult,
    RetrievalStatus,
    normalize_nfc,
)
from app.core.errors import IndexIncompatibleError, ProviderUnavailableError
from app.rag.retrievers.base import FlatVectorIndex, l2_normalize
from app.rag.retrievers.tokenizer import tokenize_vietnamese_canonical
from app.storage.cache import EmbeddingCache


class DeterministicFixtureEmbedder:
    """Strictly unit-test-only deterministic embedder (NEVER used for real benchmark claims).

    Encodes token bag hashes into a fixed-dim unit vector; preserves distinct document vs query
    role tracking so role-separation and index-compatibility tests are 100% deterministic offline.
    """

    def __init__(self, *, dim: int = 64, cache: Optional[EmbeddingCache] = None) -> None:
        self._dim = int(dim)
        self._cache = cache
        self.doc_calls = 0
        self.query_calls = 0
        self._fp = EmbeddingFingerprint(
            provider="fixture_only",
            model_id="deterministic-hash-fixture",
            revision="v1",
            dim=self._dim,
            metric="ip",
            normalized=True,
            doc_role="RETRIEVAL_DOCUMENT",
            query_role="RETRIEVAL_QUERY",
            fixture_only=True,
        )

    def describe(self) -> EmbeddingFingerprint:
        return self._fp

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        toks = tokenize_vietnamese_canonical(text)
        if not toks:
            vec[0] = 1.0
            return vec
        for tok in toks:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        if float(np.linalg.norm(vec)) <= 1e-12:
            vec[0] = 1.0
        return l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        out: List[np.ndarray] = []
        for t in texts:
            cached = self._cache.get(t, self._fp.doc_role, self._fp) if self._cache else None
            if cached is not None:
                out.append(cached)
                continue
            self.doc_calls += 1
            vec = self._encode_one(t)
            if self._cache:
                self._cache.set(t, self._fp.doc_role, self._fp, vec)
            out.append(vec)
        return np.ascontiguousarray(np.vstack(out), dtype=np.float32)

    def embed_query(self, text: str, *, privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS) -> np.ndarray:
        cached = self._cache.get(text, self._fp.query_role, self._fp, privacy_class) if self._cache else None
        if cached is not None:
            return cached
        self.query_calls += 1
        vec = self._encode_one(text)
        if self._cache:
            self._cache.set(text, self._fp.query_role, self._fp, vec, privacy_class)
        return vec


class GeminiEmbedder:
    """Role-separated Google Gemini embedder (no silent user->server fallback, cached by role)."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = "models/gemini-embedding-001",
        dim: int = 3072,
        cache: Optional[EmbeddingCache] = None,
        client_factory=None,
    ) -> None:
        if not api_key or api_key.startswith("gsk_"):
            raise ProviderUnavailableError(
                "Valid Google Gemini API key is required for GeminiEmbedder (no cross-provider substitution)."
            )
        self._api_key = api_key
        self._cache = cache
        self._client_factory = client_factory
        self._fp = EmbeddingFingerprint(
            provider="google_gemini",
            model_id=model_id,
            revision="api_v1beta",
            dim=dim,
            metric="ip",
            normalized=True,
            doc_role="RETRIEVAL_DOCUMENT",
            query_role="RETRIEVAL_QUERY",
            fixture_only=False,
        )

    def describe(self) -> EmbeddingFingerprint:
        return self._fp

    def _embed_single(self, text: str, task_type: str, privacy_class: PrivacyClass) -> np.ndarray:
        cleaned = normalize_nfc(text).replace("\n", " ").strip()
        if not cleaned:
            raise ValueError("Cannot embed empty text.")
        if self._cache is not None:
            cached = self._cache.get(cleaned, task_type, self._fp, privacy_class)
            if cached is not None:
                return cached

        if self._client_factory is not None:
            raw_vec = self._client_factory(self._api_key, self._fp.model_id, cleaned, task_type)
        else:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ProviderUnavailableError("google-genai package is not installed.") from exc
            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(api_version="v1beta"),
            )
            resp = client.models.embed_content(
                model=self._fp.model_id,
                contents=cleaned,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            raw_vec = resp.embeddings[0].values

        arr = l2_normalize(np.asarray(raw_vec, dtype=np.float32))
        if arr.shape != (self._fp.dim,):
            raise IndexIncompatibleError(
                f"Gemini returned dim {arr.shape[0]}, expected {self._fp.dim}."
            )
        if self._cache is not None:
            self._cache.set(cleaned, task_type, self._fp, arr, privacy_class)
        return arr

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        rows = [
            self._embed_single(t, self._fp.doc_role, PrivacyClass.PUBLIC_STATELESS)
            for t in texts
        ]
        return np.ascontiguousarray(np.vstack(rows), dtype=np.float32)

    def embed_query(self, text: str, *, privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS) -> np.ndarray:
        return self._embed_single(text, self._fp.query_role, privacy_class)


PINNED_E5_SMALL_REPO = "intfloat/multilingual-e5-small"
PINNED_E5_SMALL_REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"

_ONNX_VARIANT_FILES = {
    "fp32": "onnx/model.onnx",
    "qint8_avx512_vnni": "onnx/model_qint8_avx512_vnni.onnx",
}


class SentenceTransformerEmbedder:
    """Local E5 / HuggingFace ONNX encoder using strict `passage:` / `query:` prefixes and local cache only.

    Uses ONNXRuntime + `tokenizers.Tokenizer` directly (no `trust_remote_code`, no runtime network calls
    when `local_files_only=True`) with exact mean pooling + L2 normalization verified against E5 config.
    """

    def __init__(
        self,
        *,
        model_id: str = PINNED_E5_SMALL_REPO,
        revision: str = PINNED_E5_SMALL_REV,
        dim: int = 384,
        max_length: int = 512,
        batch_size: int = 16,
        local_files_only: bool = True,
        onnx_variant: str = "qint8_avx512_vnni",
        num_threads: Optional[int] = None,
        cache: Optional[EmbeddingCache] = None,
    ) -> None:
        if onnx_variant not in _ONNX_VARIANT_FILES:
            raise ValueError(f"Unsupported onnx_variant={onnx_variant!r}; expected one of {sorted(_ONNX_VARIANT_FILES)}")
        self._model_id = model_id
        self._revision = revision
        self._onnx_variant = onnx_variant
        self._max_length = int(max_length)
        self._batch_size = max(1, int(batch_size))
        self._local_files_only = bool(local_files_only)
        self._num_threads = int(num_threads) if num_threads is not None else min(4, max(1, os.cpu_count() or 4))
        self._cache = cache
        self._tokenizer = None
        self._session = None
        self._input_names: List[str] = []
        self._snapshot_dir: Optional[Path] = None
        self._load_lock = threading.Lock()
        self._fp = EmbeddingFingerprint(
            provider=f"huggingface_onnx_{onnx_variant}",
            model_id=model_id,
            revision=f"{revision}:onnx_{onnx_variant}",
            dim=dim,
            metric="ip",
            normalized=True,
            doc_role="passage",
            query_role="query",
            fixture_only=False,
        )

    def describe(self) -> EmbeddingFingerprint:
        return self._fp

    def _resolve_local_files(self) -> tuple[Path, Path, Optional[Path]]:
        rel_onnx = _ONNX_VARIANT_FILES[self._onnx_variant]
        direct = Path(self._model_id)
        if direct.is_dir():
            onnx_path = direct / rel_onnx
            if not onnx_path.exists():
                raise ProviderUnavailableError(f"ONNX file missing in directory: {onnx_path}")
            tok_path = direct / "onnx" / "tokenizer.json"
            if not tok_path.exists():
                tok_path = direct / "tokenizer.json"
            if not tok_path.exists():
                raise ProviderUnavailableError(f"tokenizer.json missing in directory: {direct}")
            tcfg_path = direct / "onnx" / "tokenizer_config.json"
            if not tcfg_path.exists():
                tcfg_path = direct / "tokenizer_config.json"
            return onnx_path, tok_path, (tcfg_path if tcfg_path.exists() else None)

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ProviderUnavailableError("huggingface_hub is not installed.") from exc

        common = {"repo_id": self._model_id, "local_files_only": self._local_files_only}
        if self._revision and self._revision != "unspecified":
            common["revision"] = self._revision

        try:
            onnx_path = Path(hf_hub_download(filename=rel_onnx, **common))
        except Exception as exc:
            raise ProviderUnavailableError(
                f"Local ONNX model '{self._model_id}' ({rel_onnx}, rev={self._revision}) not cached offline."
            ) from exc

        tok_path: Optional[Path] = None
        for cand_tok in ("onnx/tokenizer.json", "tokenizer.json"):
            try:
                tok_path = Path(hf_hub_download(filename=cand_tok, **common))
                break
            except Exception:
                continue
        if tok_path is None:
            raise ProviderUnavailableError(f"tokenizer.json not cached locally for '{self._model_id}'.")

        tcfg_path: Optional[Path] = None
        for cand_cfg in ("onnx/tokenizer_config.json", "tokenizer_config.json"):
            try:
                tcfg_path = Path(hf_hub_download(filename=cand_cfg, **common))
                break
            except Exception:
                continue
        return onnx_path, tok_path, tcfg_path

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        with self._load_lock:
            if self._session is not None and self._tokenizer is not None:
                return
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise ProviderUnavailableError("onnxruntime/tokenizers not installed.") from exc

            onnx_path, tok_path, tcfg_path = self._resolve_local_files()
            self._snapshot_dir = onnx_path.parent

            pad_token = "<pad>"
            if tcfg_path is not None and tcfg_path.exists():
                tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
                if isinstance(tcfg.get("pad_token"), str):
                    pad_token = tcfg["pad_token"]

            tok = Tokenizer.from_file(str(tok_path))
            pad_id = tok.token_to_id(pad_token)
            if pad_id is None:
                pad_id = 1
            tok.enable_truncation(max_length=self._max_length)
            tok.enable_padding(pad_id=int(pad_id), pad_token=pad_token)

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = self._num_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

            self._tokenizer = tok
            self._session = session
            self._input_names = [inp.name for inp in session.get_inputs()]

    def close(self) -> None:
        """Release ONNX session and tokenizer memory explicitly (important on 8 GiB CPU hosts)."""
        with self._load_lock:
            self._session = None
            self._tokenizer = None
            self._input_names = []
        gc.collect()

    def _encode_prefixed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._fp.dim), dtype=np.float32)
        self._ensure_loaded()
        assert self._tokenizer is not None and self._session is not None

        prefixed = [f"{prefix}: {normalize_nfc(t or '').strip()}" for t in texts]
        # Length-bucketed mini-batching prevents one long passage from inflating activation RAM
        # across the entire batch (exact same float32 embeddings, 2-4x faster & safer on 8 GiB hosts).
        order = sorted(range(len(prefixed)), key=lambda idx: len(prefixed[idx]))
        ordered_texts = [prefixed[idx] for idx in order]
        batches: List[np.ndarray] = []
        for start in range(0, len(ordered_texts), self._batch_size):
            batch_texts = ordered_texts[start : start + self._batch_size]
            encs = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.asarray([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encs], dtype=np.int64)
            feeds: Dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.asarray([e.type_ids for e in encs], dtype=np.int64)

            outputs = self._session.run(None, feeds)
            hidden = np.asarray(outputs[0], dtype=np.float32)
            if hidden.ndim == 3:
                mask = attention_mask[:, :, None].astype(np.float32)
                summed = np.sum(hidden * mask, axis=1)
                denom = np.clip(np.sum(mask, axis=1), 1e-9, None)
                pooled = summed / denom
            elif hidden.ndim == 2:
                pooled = hidden
            else:
                raise ValueError(f"Unexpected ONNX embedding output shape: {hidden.shape}")
            if not np.isfinite(pooled).all():
                raise ValueError("Non-finite embedding produced by ONNX encoder.")
            normed = l2_normalize(pooled.astype(np.float32))
            if normed.shape[1] != self._fp.dim:
                raise IndexIncompatibleError(
                    f"Encoder output dim {normed.shape[1]} != expected {self._fp.dim}."
                )
            batches.append(normed)

        ordered_mat = np.vstack(batches)
        restored = np.empty_like(ordered_mat)
        for pos, orig_idx in enumerate(order):
            restored[orig_idx] = ordered_mat[pos]
        return np.ascontiguousarray(restored, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_prefixed(texts, "passage")

    def embed_query(self, text: str, *, privacy_class: PrivacyClass = PrivacyClass.PUBLIC_STATELESS) -> np.ndarray:
        if self._cache is not None:
            cached = self._cache.get(text, self._fp.query_role, self._fp, privacy_class)
            if cached is not None:
                return cached
        vec = self._encode_prefixed([text], "query")[0]
        if self._cache is not None:
            self._cache.set(text, self._fp.query_role, self._fp, vec, privacy_class)
        return vec


def create_pinned_e5_small_embedder(
    *,
    onnx_variant: str = "qint8_avx512_vnni",
    batch_size: int = 16,
    local_files_only: bool = True,
    cache: Optional[EmbeddingCache] = None,
) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        model_id=PINNED_E5_SMALL_REPO,
        revision=PINNED_E5_SMALL_REV,
        dim=384,
        max_length=512,
        batch_size=batch_size,
        local_files_only=local_files_only,
        onnx_variant=onnx_variant,
        cache=cache,
    )


class DenseRetriever:
    """Typed dense retriever enforcing strict index/encoder fingerprint compatibility."""

    def __init__(
        self,
        *,
        chunks: Sequence[Chunk],
        vector_index: FlatVectorIndex,
        index_fingerprint: EmbeddingFingerprint,
        embedder,
        retriever_id: Optional[str] = None,
    ) -> None:
        self.chunks_by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self.vector_index = vector_index
        self.index_fingerprint = index_fingerprint
        self.embedder = embedder
        self.retriever_id = retriever_id or f"dense_{index_fingerprint.model_id}"

    def _check_compatible(self) -> Optional[str]:
        enc_fp = self.embedder.describe()
        if enc_fp.model_id != self.index_fingerprint.model_id:
            return f"model_mismatch:{enc_fp.model_id}!={self.index_fingerprint.model_id}"
        if enc_fp.dim != self.index_fingerprint.dim or enc_fp.dim != self.vector_index.dim:
            return f"dim_mismatch:{enc_fp.dim}!={self.index_fingerprint.dim}"
        if enc_fp.metric != self.index_fingerprint.metric:
            return f"metric_mismatch:{enc_fp.metric}!={self.index_fingerprint.metric}"
        if enc_fp.normalized != self.index_fingerprint.normalized:
            return "normalization_mismatch"
        return None

    def search(
        self,
        plan: QueryPlan,
        *,
        k: int = 20,
        budget: Optional[RequestBudget] = None,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        if budget is not None:
            budget.check_active()

        incompat = self._check_compatible()
        if incompat is not None:
            return RetrievalResult(
                status=RetrievalStatus.INCOMPATIBLE,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint.model_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code=incompat,
            )

        query = plan.standalone_query or plan.normalized_text
        try:
            q_vec = self.embedder.embed_query(query)
            hits = self.vector_index.search(q_vec, top_k=k, allowed_chunk_ids=allowed_chunk_ids)
        except ProviderUnavailableError as exc:
            return RetrievalResult(
                status=RetrievalStatus.UNAVAILABLE,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint.model_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code=exc.error_code,
            )
        except IndexIncompatibleError as exc:
            return RetrievalResult(
                status=RetrievalStatus.INCOMPATIBLE,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint.model_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code=str(exc),
            )
        except Exception as exc:
            return RetrievalResult(
                status=RetrievalStatus.ERROR,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint.model_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code=type(exc).__name__,
            )

        score_type = "cosine" if self.vector_index.metric == "ip" else "l2_squared"
        candidates: List[Candidate] = []
        for rank_idx, (cid, raw_score) in enumerate(hits, start=1):
            ch = self.chunks_by_id.get(cid)
            if ch is None or not ch.text.strip():
                continue
            candidates.append(
                Candidate(
                    chunk_id=cid,
                    doc_id=ch.doc_id,
                    version_id=ch.version_id,
                    retriever=self.retriever_id,
                    rank=rank_idx,
                    raw_score=float(raw_score),
                    score_type=score_type,
                    provenance={
                        "backend": self.vector_index.backend,
                        "fixture_only": self.index_fingerprint.fixture_only,
                    },
                )
            )

        return RetrievalResult(
            status=RetrievalStatus.OK if candidates else RetrievalStatus.EMPTY,
            candidates=candidates,
            retriever_id=self.retriever_id,
            index_fingerprint=self.index_fingerprint.model_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reason_code=None if candidates else "no_dense_candidates",
        )
