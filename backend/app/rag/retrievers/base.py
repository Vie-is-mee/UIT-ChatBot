"""Base retrieval protocols and exact FlatVectorIndex (FAISS when installed, NumPy fallback)."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Literal, Optional, Protocol, Sequence, Tuple

import numpy as np

from app.core.budgets import RequestBudget
from app.core.contracts import (
    Chunk,
    EmbeddingFingerprint,
    QueryPlan,
    RetrievalResult,
)
from app.core.errors import IndexIncompatibleError

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class Embedder(Protocol):
    def describe(self) -> EmbeddingFingerprint: ...
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Retriever(Protocol):
    retriever_id: str

    def search(
        self,
        plan: QueryPlan,
        *,
        k: int = 20,
        budget: Optional[RequestBudget] = None,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> RetrievalResult: ...


def validate_vectors(
    vectors: np.ndarray,
    *,
    expected_dim: Optional[int] = None,
    require_unit_norm: bool = False,
) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    if arr.ndim != 2:
        raise IndexIncompatibleError(f"Expected 2D vector matrix, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise IndexIncompatibleError("Vector matrix is empty.")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise IndexIncompatibleError(
            f"Vector dimension mismatch: expected {expected_dim}, got {arr.shape[1]}."
        )
    if not np.isfinite(arr).all():
        raise IndexIncompatibleError("Vector matrix contains NaN or Inf values.")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms <= 1e-12):
        raise IndexIncompatibleError("Vector matrix contains zero-norm vector(s).")
    if require_unit_norm and not np.allclose(norms, 1.0, atol=1e-3):
        raise IndexIncompatibleError("Vectors are not unit-normalized as required by index contract.")
    return arr


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise IndexIncompatibleError("Cannot normalize zero or non-finite vector.")
        return (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise IndexIncompatibleError("Cannot normalize zero or non-finite vector matrix.")
    return np.ascontiguousarray((arr / norms).astype(np.float32))


class FlatVectorIndex:
    """Exact flat vector index supporting both FAISS (when installed) and identical float32 NumPy."""

    def __init__(
        self,
        vectors: np.ndarray,
        chunk_ids: Sequence[str],
        *,
        metric: Literal["ip", "l2_squared"] = "ip",
        require_unit_norm: bool = False,
    ) -> None:
        arr = validate_vectors(vectors, require_unit_norm=require_unit_norm)
        if len(chunk_ids) != arr.shape[0]:
            raise IndexIncompatibleError(
                f"Vector/chunk count mismatch: {arr.shape[0]} vectors vs {len(chunk_ids)} chunk_ids."
            )
        if len(set(chunk_ids)) != len(chunk_ids):
            raise IndexIncompatibleError("Duplicate chunk_ids in vector index mapping.")

        self.metric: Literal["ip", "l2_squared"] = metric
        self.dim: int = int(arr.shape[1])
        self.ntotal: int = int(arr.shape[0])
        self.chunk_ids: Tuple[str, ...] = tuple(chunk_ids)
        self._vectors: np.ndarray = arr
        self._faiss_index = None

        if faiss is not None:  # pragma: no cover
            idx = faiss.IndexFlatIP(self.dim) if metric == "ip" else faiss.IndexFlatL2(self.dim)
            idx.add(arr)
            self._faiss_index = idx

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss_index is not None else "numpy_exact_float32"

    def save_npy(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), self._vectors)

    @classmethod
    def load_npy(
        cls,
        path: Path,
        chunk_ids: Sequence[str],
        *,
        metric: Literal["ip", "l2_squared"] = "ip",
        expected_dim: Optional[int] = None,
        require_unit_norm: bool = False,
    ) -> "FlatVectorIndex":
        if not path.exists():
            raise IndexIncompatibleError(f"Vector artifact missing: {path.name}")
        arr = np.load(str(path), allow_pickle=False)
        validate_vectors(arr, expected_dim=expected_dim, require_unit_norm=require_unit_norm)
        return cls(arr, chunk_ids, metric=metric, require_unit_norm=require_unit_norm)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        *,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> List[Tuple[str, float]]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise IndexIncompatibleError(
                f"Query dim mismatch: expected {self.dim}, got {q.shape[0]}."
            )
        if not np.isfinite(q).all():
            raise IndexIncompatibleError("Query vector contains NaN or Inf.")
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            raise IndexIncompatibleError("Query vector has zero norm.")

        k = min(max(1, int(top_k)), self.ntotal)

        if self.metric == "ip":
            scores = self._vectors @ q
            # Sort descending score, tie-break by chunk_id ascending
            pairs = [
                (self.chunk_ids[i], float(scores[i]))
                for i in range(self.ntotal)
                if allowed_chunk_ids is None or self.chunk_ids[i] in allowed_chunk_ids
            ]
            pairs.sort(key=lambda item: (-item[1], item[0]))
            return pairs[:k]
        else:
            # Exact squared L2: ||x - q||^2
            diffs = self._vectors - q[None, :]
            dists = np.sum(diffs * diffs, axis=1)
            pairs = [
                (self.chunk_ids[i], float(dists[i]))
                for i in range(self.ntotal)
                if allowed_chunk_ids is None or self.chunk_ids[i] in allowed_chunk_ids
            ]
            # Sort ascending distance, tie-break by chunk_id ascending
            pairs.sort(key=lambda item: (item[1], item[0]))
            return pairs[:k]


def load_legacy_faiss_ixf2(path: Path) -> Tuple[np.ndarray, int, int, int]:
    """Read-only verified loader for legacy FAISS IndexFlatL2 ('IxF2') binaries without requiring faiss."""
    buf = path.read_bytes()
    if len(buf) < 45 or buf[:4] != b"IxF2":
        raise IndexIncompatibleError(f"Unsupported or corrupt FAISS IxF2 binary: {path.name}")
    dim = struct.unpack("<i", buf[4:8])[0]
    ntotal = struct.unpack("<q", buf[8:16])[0]
    metric_type = struct.unpack("<i", buf[33:37])[0]
    xb_size = struct.unpack("<q", buf[37:45])[0]
    expected_bytes = 45 + ntotal * dim * 4
    if xb_size != ntotal * dim or len(buf) != expected_bytes:
        raise IndexIncompatibleError(
            f"FAISS IxF2 byte size mismatch in {path.name}: expected {expected_bytes}, got {len(buf)}."
        )
    vecs = np.frombuffer(buf[45:], dtype=np.float32).reshape(ntotal, dim).copy()
    validate_vectors(vecs, expected_dim=dim)
    return vecs, dim, ntotal, metric_type


def filter_chunks_for_plan(chunks: Sequence[Chunk], plan: QueryPlan) -> set[str]:
    """Return eligible chunk IDs matching plan scope and non-quarantined/non-denied rights."""
    allowed_scopes = set(plan.scope_effective)
    eligible: set[str] = set()
    for ch in chunks:
        if not (allowed_scopes & set(ch.scope)):
            continue
        if ch.rights_status.value in {"denied", "unknown"}:
            continue
        if ch.doc_status.value == "quarantined":
            continue
        eligible.add(ch.chunk_id)
    return eligible
