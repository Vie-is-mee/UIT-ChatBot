"""Persistent content-addressed document vector cache & incremental index builder (Spec §4.5, T08, T11).

Keyed strictly by (content_hash, title+text, doc_role, encoder_fingerprint_canonical) with SHA-256
integrity verification on vectors.npy so:
- Unchanged chunks across rebuilds reuse exact float32 vectors with ZERO encoder calls.
- Any change to model_id, revision, dim, metric, normalization, or doc_role invalidates cleanly.
- Corrupted/tampered cache files are rejected cleanly (fall back to re-encoding).
- Withdrawn/deleted documents are excluded from the new immutable vector matrix & id_mapping.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.contracts import Chunk, EmbeddingFingerprint, sha256_canonical
from app.rag.retrievers.base import validate_vectors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class IncrementalBuildStats:
    total_chunks: int
    reused_vectors: int
    newly_encoded_vectors: int
    removed_from_prior: int
    elapsed_ms: float
    cache_dir: str
    cache_invalidated: bool = False


class DiskDocumentVectorCache:
    """Content-addressed float32 vector cache partitioned by EmbeddingFingerprint with SHA-256 verification."""

    def __init__(self, cache_root: Path) -> None:
        self._root = cache_root
        self._root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def fingerprint_dir_name(fp: EmbeddingFingerprint) -> str:
        return "fp_" + sha256_canonical(fp.model_dump(mode="json"))[:16]

    def _paths(self, fp: EmbeddingFingerprint) -> Tuple[Path, Path]:
        d = self._root / self.fingerprint_dir_name(fp)
        d.mkdir(parents=True, exist_ok=True)
        return d / "keys.json", d / "vectors.npy"

    def load_map(self, fp: EmbeddingFingerprint) -> Tuple[Dict[str, np.ndarray], bool]:
        """Load verified cached vectors. Returns (vectors_by_key, invalidated_flag)."""
        keys_path, vec_path = self._paths(fp)
        if not keys_path.exists() or not vec_path.exists():
            return {}, False
        try:
            meta = json.loads(keys_path.read_text(encoding="utf-8"))
        except Exception:
            return {}, True
        if meta.get("fingerprint") != fp.model_dump(mode="json"):
            return {}, True
        expected_sha = meta.get("vectors_sha256")
        if not expected_sha or _sha256_file(vec_path) != expected_sha:
            return {}, True
        keys: List[str] = meta.get("keys", [])
        try:
            arr = np.load(str(vec_path), allow_pickle=False)
            arr = validate_vectors(arr, expected_dim=fp.dim, require_unit_norm=fp.normalized)
        except Exception:
            return {}, True
        if arr.ndim != 2 or arr.shape[0] != len(keys) or arr.shape[1] != fp.dim:
            return {}, True
        return {k: arr[i].copy() for i, k in enumerate(keys)}, False

    def save_map(self, fp: EmbeddingFingerprint, vectors_by_key: Dict[str, np.ndarray]) -> None:
        keys_path, vec_path = self._paths(fp)
        sorted_keys = sorted(vectors_by_key.keys())
        if not sorted_keys:
            return
        mat = np.ascontiguousarray(np.vstack([vectors_by_key[k] for k in sorted_keys]), dtype=np.float32)
        validate_vectors(mat, expected_dim=fp.dim, require_unit_norm=fp.normalized)
        tmp_vec = vec_path.with_name(vec_path.name + ".tmp.npy")
        with tmp_vec.open("wb") as f:
            np.save(f, mat)
        os.replace(str(tmp_vec), str(vec_path))
        vec_sha = _sha256_file(vec_path)

        meta = {
            "schema_version": "2.1",
            "fingerprint": fp.model_dump(mode="json"),
            "vectors_sha256": vec_sha,
            "keys": sorted_keys,
        }
        tmp_keys = keys_path.with_name(keys_path.name + ".tmp.json")
        tmp_keys.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        os.replace(str(tmp_keys), str(keys_path))

    @staticmethod
    def chunk_cache_key(chunk: Chunk, include_title: bool = True) -> str:
        text_repr = f"{chunk.title}\n{chunk.text}" if (include_title and chunk.title) else chunk.text
        return sha256_canonical({"text": text_repr, "content_hash": chunk.content_hash})

    def encode_chunks_incremental(
        self,
        chunks: Sequence[Chunk],
        embedder,
        *,
        include_title: bool = True,
        prior_chunk_ids: Optional[Sequence[str]] = None,
        use_cache: bool = True,
    ) -> Tuple[np.ndarray, IncrementalBuildStats]:
        """Encode chunks reusing cached vectors for unchanged content; returns exact matrix aligned to `chunks`."""
        t0 = time.perf_counter()
        fp: EmbeddingFingerprint = embedder.describe()
        if not chunks:
            removed = len(set(prior_chunk_ids)) if prior_chunk_ids is not None else 0
            return np.zeros((0, fp.dim), dtype=np.float32), IncrementalBuildStats(
                total_chunks=0,
                reused_vectors=0,
                newly_encoded_vectors=0,
                removed_from_prior=removed,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cache_dir=str(self._root / self.fingerprint_dir_name(fp)),
                cache_invalidated=False,
            )

        cached_map, invalidated = self.load_map(fp) if use_cache else ({}, False)

        ordered_keys = [self.chunk_cache_key(c, include_title=include_title) for c in chunks]
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        rows: List[Optional[np.ndarray]] = [None] * len(chunks)

        reused = 0
        for idx, (ch, ckey) in enumerate(zip(chunks, ordered_keys)):
            hit = cached_map.get(ckey)
            if hit is not None and hit.shape == (fp.dim,) and np.isfinite(hit).all():
                rows[idx] = hit
                reused += 1
            else:
                missing_indices.append(idx)
                text_repr = f"{ch.title}\n{ch.text}" if (include_title and ch.title) else ch.text
                missing_texts.append(text_repr)

        if missing_texts:
            new_vecs = embedder.embed_documents(missing_texts)
            new_vecs = validate_vectors(new_vecs, expected_dim=fp.dim, require_unit_norm=fp.normalized)
            for local_i, orig_idx in enumerate(missing_indices):
                vec = new_vecs[local_i]
                rows[orig_idx] = vec
                if use_cache:
                    cached_map[ordered_keys[orig_idx]] = vec
            if use_cache:
                self.save_map(fp, cached_map)

        final_mat = np.ascontiguousarray(np.vstack([r for r in rows if r is not None]), dtype=np.float32)
        validate_vectors(final_mat, expected_dim=fp.dim, require_unit_norm=fp.normalized)

        cur_ids = {c.chunk_id for c in chunks}
        removed = len(set(prior_chunk_ids) - cur_ids) if prior_chunk_ids is not None else 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = IncrementalBuildStats(
            total_chunks=len(chunks),
            reused_vectors=reused,
            newly_encoded_vectors=len(missing_texts),
            removed_from_prior=removed,
            elapsed_ms=round(elapsed_ms, 2),
            cache_dir=str(self._root / self.fingerprint_dir_name(fp)),
            cache_invalidated=invalidated,
        )
        return final_mat, stats
