"""Immutable versioned corpus/index bundle builder, validator, atomic activator, and rollback (T04)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SAFE_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_bundle_id(bundle_id: str) -> str:
    if not bundle_id or not _SAFE_BUNDLE_ID_RE.match(bundle_id) or ".." in bundle_id:
        raise IndexIncompatibleError(f"Invalid or unsafe bundle_id: {bundle_id!r}")
    return bundle_id


def _safe_bundle_subdir(root: Path, bundle_id: str) -> Path:
    bid = _validate_bundle_id(bundle_id)
    candidate = (root / bid).resolve()
    base = root.resolve()
    if not candidate.is_relative_to(base) or candidate == base:
        raise IndexIncompatibleError(f"Bundle path escapes root directory: {bundle_id!r}")
    return candidate

import numpy as np

from app.core.contracts import (
    Chunk,
    DocumentVersion,
    EmbeddingFingerprint,
    IndexManifest,
    QuarantineReport,
    SourceRecord,
    sha256_canonical,
)
from app.core.errors import IndexIncompatibleError
from app.rag.orchestrator import CorpusSnapshot, build_snapshot_from_chunks
from app.rag.retrievers.base import FlatVectorIndex, validate_vectors
from app.rag.retrievers.dense import DenseRetriever
from app.storage.vector_cache import DiskDocumentVectorCache, IncrementalBuildStats


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _write_jsonl(path: Path, items: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            dumped = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            f.write(json.dumps(dumped, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_staged_bundle(
    *,
    data_dir: Path,
    bundle_id: str,
    corpus_version: str,
    splitter_version: str,
    rights_policy: str,
    sources: Sequence[SourceRecord],
    documents: Sequence[DocumentVersion],
    chunks: Sequence[Chunk],
    quarantine_report: Optional[QuarantineReport] = None,
    vectors: Optional[np.ndarray] = None,
    embedding_fingerprint: Optional[EmbeddingFingerprint] = None,
    bm25_config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write an immutable staged bundle with SHA-256 component hashes and manifest."""
    staging_dir = _safe_bundle_subdir(data_dir / "staging", bundle_id)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    sorted_chunks = sorted(chunks, key=lambda c: c.chunk_id)
    if len({c.chunk_id for c in sorted_chunks}) != len(sorted_chunks):
        raise IndexIncompatibleError("Duplicate chunk_id detected during bundle staging.")

    sources_path = staging_dir / "sources.jsonl"
    docs_path = staging_dir / "documents.jsonl"
    chunks_path = staging_dir / "chunks.jsonl"
    idmap_path = staging_dir / "id_mapping.json"

    _write_jsonl(sources_path, sources)
    _write_jsonl(docs_path, documents)
    _write_jsonl(chunks_path, sorted_chunks)

    id_mapping = [c.chunk_id for c in sorted_chunks]
    idmap_path.write_text(json.dumps(id_mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    component_hashes: Dict[str, str] = {
        "sources.jsonl": _sha256_file(sources_path),
        "documents.jsonl": _sha256_file(docs_path),
        "chunks.jsonl": _sha256_file(chunks_path),
        "id_mapping.json": _sha256_file(idmap_path),
    }

    if quarantine_report is not None:
        qpath = staging_dir / "quarantine_report.json"
        qpath.write_text(
            json.dumps(quarantine_report.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        component_hashes["quarantine_report.json"] = _sha256_file(qpath)

    num_vectors = 0
    dim: Optional[int] = None
    faiss_metric = None
    if vectors is not None:
        if embedding_fingerprint is None:
            raise IndexIncompatibleError("vectors provided without embedding_fingerprint.")
        arr = validate_vectors(
            vectors,
            expected_dim=embedding_fingerprint.dim,
            require_unit_norm=embedding_fingerprint.normalized,
        )
        if arr.shape[0] != len(sorted_chunks):
            raise IndexIncompatibleError(
                f"Vector count ({arr.shape[0]}) != chunk count ({len(sorted_chunks)})."
            )
        vec_path = staging_dir / "vectors.npy"
        np.save(str(vec_path), arr)
        component_hashes["vectors.npy"] = _sha256_file(vec_path)
        num_vectors = int(arr.shape[0])
        dim = int(arr.shape[1])
        faiss_metric = "ip" if embedding_fingerprint.metric in {"ip", "cosine"} else "l2_squared"

    manifest = IndexManifest(
        bundle_id=bundle_id,
        corpus_version=corpus_version,
        splitter_version=splitter_version,
        rights_policy=rights_policy,
        bm25_config=bm25_config or {"k1": 1.5, "b": 0.75, "tokenizer": "canonical", "accent_alias_weight": 0.25},
        embedding_fingerprint=embedding_fingerprint,
        faiss_metric=faiss_metric,
        dim=dim,
        num_documents=len(documents),
        num_chunks=len(sorted_chunks),
        num_vectors=num_vectors,
        id_mapping_sha256=component_hashes["id_mapping.json"],
        component_sha256=component_hashes,
        source_manifest_sha256=component_hashes["sources.jsonl"],
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        git_commit=_current_git_commit(),
        build_status="validated",
    )
    (staging_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return staging_dir


def validate_bundle(bundle_dir: Path) -> Tuple[IndexManifest, List[Chunk], Optional[FlatVectorIndex]]:
    """Verify manifest schema, EVERY component SHA-256, chunk/id/vector consistency, and finite norms."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise IndexIncompatibleError(f"Bundle missing manifest.json: {bundle_dir}")

    try:
        manifest = IndexManifest(**json.loads(manifest_path.read_text(encoding="utf-8")))
    except Exception as exc:
        raise IndexIncompatibleError(f"Invalid bundle manifest: {exc}") from exc

    # Verify every listed component hash
    for rel_name, expected_sha in manifest.component_sha256.items():
        fpath = bundle_dir / rel_name
        if not fpath.exists():
            raise IndexIncompatibleError(f"Missing bundle component: {rel_name}")
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected_sha:
            raise IndexIncompatibleError(
                f"Checksum mismatch for {rel_name}: expected {expected_sha[:12]}, got {actual_sha[:12]}."
            )

    raw_chunks = _read_jsonl(bundle_dir / "chunks.jsonl")
    chunks = [Chunk(**r) for r in raw_chunks]
    id_mapping = json.loads((bundle_dir / "id_mapping.json").read_text(encoding="utf-8"))

    if len(chunks) != manifest.num_chunks or len(id_mapping) != manifest.num_chunks:
        raise IndexIncompatibleError(
            f"Chunk count mismatch: manifest={manifest.num_chunks}, chunks={len(chunks)}, id_mapping={len(id_mapping)}"
        )
    if [c.chunk_id for c in chunks] != id_mapping:
        raise IndexIncompatibleError("Chunk ordering does not match id_mapping.json.")
    if len(set(id_mapping)) != len(id_mapping):
        raise IndexIncompatibleError("Duplicate chunk_ids in bundle.")

    vec_index: Optional[FlatVectorIndex] = None
    if manifest.num_vectors > 0:
        if manifest.embedding_fingerprint is None:
            raise IndexIncompatibleError("Bundle has num_vectors > 0 without embedding_fingerprint.")
        vec_path = bundle_dir / "vectors.npy"
        vec_index = FlatVectorIndex.load_npy(
            vec_path,
            id_mapping,
            metric=manifest.faiss_metric or "ip",
            expected_dim=manifest.dim,
            require_unit_norm=manifest.embedding_fingerprint.normalized,
        )
        if vec_index.ntotal != manifest.num_vectors:
            raise IndexIncompatibleError("Vector ntotal mismatch with manifest.")

    return manifest, chunks, vec_index


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(str(tmp_path), str(path))


def _append_audit_event(data_dir: Path, event: Dict[str, Any]) -> None:
    audit_path = data_dir / "activation_audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def activate_bundle(data_dir: Path, bundle_id: str, *, from_staging: bool = True) -> Dict[str, Any]:
    """Validate staged/stored bundle, publish immutably under bundles/, and atomically swap ACTIVE_BUNDLE.json."""
    target_dir = _safe_bundle_subdir(data_dir / "bundles", bundle_id)
    if from_staging:
        staging_dir = _safe_bundle_subdir(data_dir / "staging", bundle_id)
        if not staging_dir.exists():
            raise FileNotFoundError(f"Staged bundle not found: {staging_dir}")
        manifest, _chunks, _vec = validate_bundle(staging_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(staging_dir, target_dir)
    else:
        manifest, _chunks, _vec = validate_bundle(target_dir)

    pointer_path = data_dir / "ACTIVE_BUNDLE.json"
    prev_id: Optional[str] = None
    history: List[str] = []
    if pointer_path.exists():
        old_ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
        prev_id = old_ptr.get("active_bundle_id")
        history = list(old_ptr.get("history", []))
        if prev_id and prev_id != bundle_id:
            history = [prev_id] + [h for h in history if h != prev_id]
            history = history[:5]

    new_ptr = {
        "schema_version": "2.0",
        "active_bundle_id": bundle_id,
        "previous_bundle_id": prev_id if prev_id != bundle_id else (history[0] if history else None),
        "history": history,
        "corpus_version": manifest.corpus_version,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(pointer_path, new_ptr)
    _append_audit_event(
        data_dir,
        {
            "action": "activate",
            "bundle_id": bundle_id,
            "previous_bundle_id": prev_id,
            "corpus_version": manifest.corpus_version,
            "ts_utc": new_ptr["activated_at_utc"],
        },
    )
    return new_ptr


def rollback_bundle(data_dir: Path, target_bundle_id: Optional[str] = None) -> Dict[str, Any]:
    """Atomically roll back ACTIVE_BUNDLE.json to a validated prior bundle."""
    pointer_path = data_dir / "ACTIVE_BUNDLE.json"
    if not pointer_path.exists():
        raise FileNotFoundError("No ACTIVE_BUNDLE.json exists to roll back.")
    cur = json.loads(pointer_path.read_text(encoding="utf-8"))
    chosen = target_bundle_id or cur.get("previous_bundle_id")
    if not chosen:
        raise IndexIncompatibleError("No previous bundle recorded for rollback.")

    target_dir = _safe_bundle_subdir(data_dir / "bundles", chosen)
    manifest, _chunks, _vec = validate_bundle(target_dir)
    new_ptr = {
        "schema_version": "2.0",
        "active_bundle_id": chosen,
        "previous_bundle_id": cur.get("active_bundle_id"),
        "history": [cur.get("active_bundle_id")] + [h for h in cur.get("history", []) if h != chosen][:4],
        "corpus_version": manifest.corpus_version,
        "activated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(pointer_path, new_ptr)
    _append_audit_event(
        data_dir,
        {
            "action": "rollback",
            "bundle_id": chosen,
            "rolled_back_from": cur.get("active_bundle_id"),
            "corpus_version": manifest.corpus_version,
            "ts_utc": new_ptr["activated_at_utc"],
        },
    )
    return new_ptr


def build_staged_bundle_incremental(
    *,
    data_dir: Path,
    bundle_id: str,
    corpus_version: str,
    splitter_version: str,
    rights_policy: str,
    sources: Sequence[SourceRecord],
    documents: Sequence[DocumentVersion],
    chunks: Sequence[Chunk],
    embedder: Any,
    vector_cache_dir: Optional[Path] = None,
    prior_chunk_ids: Optional[Sequence[str]] = None,
    use_cache: bool = True,
    quarantine_report: Optional[QuarantineReport] = None,
    bm25_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, IncrementalBuildStats]:
    """Build staged bundle using persistent content-addressed vector cache for unchanged chunks."""
    sorted_chunks = sorted(chunks, key=lambda c: c.chunk_id)
    cache_root = vector_cache_dir or (data_dir / "runtime" / "vector_cache")
    cache = DiskDocumentVectorCache(cache_root)
    vectors, stats = cache.encode_chunks_incremental(
        sorted_chunks,
        embedder,
        include_title=True,
        prior_chunk_ids=prior_chunk_ids,
        use_cache=use_cache,
    )
    staging_dir = build_staged_bundle(
        data_dir=data_dir,
        bundle_id=bundle_id,
        corpus_version=corpus_version,
        splitter_version=splitter_version,
        rights_policy=rights_policy,
        sources=sources,
        documents=documents,
        chunks=sorted_chunks,
        quarantine_report=quarantine_report,
        vectors=vectors if len(sorted_chunks) > 0 else None,
        embedding_fingerprint=embedder.describe() if len(sorted_chunks) > 0 else None,
        bm25_config=bm25_config,
    )
    return staging_dir, stats


def load_active_bundle_snapshot(data_dir: Path, *, embedder: Any = None) -> CorpusSnapshot:
    pointer_path = data_dir / "ACTIVE_BUNDLE.json"
    if not pointer_path.exists():
        raise FileNotFoundError(f"No active bundle pointer at {pointer_path}")
    ptr = json.loads(pointer_path.read_text(encoding="utf-8"))
    bundle_id = ptr["active_bundle_id"]
    bundle_dir = _safe_bundle_subdir(data_dir / "bundles", bundle_id)
    manifest, chunks, vec_index = validate_bundle(bundle_dir)
    dense_retriever = None
    if vec_index is not None and embedder is not None and manifest.embedding_fingerprint is not None:
        dense_retriever = DenseRetriever(
            chunks=chunks,
            vector_index=vec_index,
            index_fingerprint=manifest.embedding_fingerprint,
            embedder=embedder,
        )
    return build_snapshot_from_chunks(
        chunks,
        corpus_version=manifest.corpus_version,
        bundle_id=bundle_id,
        accent_alias_weight=float(manifest.bm25_config.get("accent_alias_weight", 0.25)),
        enable_tfidf=True,
        dense_retriever=dense_retriever,
    )
