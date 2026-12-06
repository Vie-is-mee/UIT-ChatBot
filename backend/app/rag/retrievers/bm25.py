"""Self-contained mathematically exact BM25Okapi retriever for Vietnamese RAG.

Formula (per Technical Spec §5.1):
    IDF(t) = log(1 + (N - df(t) + 0.5) / (df(t) + 0.5))   # strictly nonnegative
    score(d, q) = sum_{t in q} IDF(t) * (tf(t,d) * (k1 + 1)) / (tf(t,d) + k1 * (1 - b + b * |d|/avgdl))

Deterministic tie-breaking: (-score, chunk_id ascending).
Zero-score candidates are excluded rather than returning arbitrary documents.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

from app.core.budgets import RequestBudget
from app.core.contracts import (
    Candidate,
    Chunk,
    QueryPlan,
    RetrievalResult,
    RetrievalStatus,
)
from app.rag.retrievers.tokenizer import (
    tokenize_vietnamese_accent_folded,
    tokenize_vietnamese_canonical,
    tokenize_vietnamese_underthesea,
)

TokenizerFn = Callable[[str], List[str]]


def resolve_tokenizer(name: str) -> TokenizerFn:
    if name == "canonical":
        return tokenize_vietnamese_canonical
    if name == "accent_folded":
        return tokenize_vietnamese_accent_folded
    if name == "underthesea":
        return tokenize_vietnamese_underthesea
    raise ValueError(f"Unknown tokenizer: {name}")


class _BM25Channel:
    def __init__(
        self,
        chunk_ids: Sequence[str],
        tokenized_docs: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.chunk_ids = list(chunk_ids)
        self.n_docs = len(tokenized_docs)
        self.doc_lens: List[int] = [len(toks) for toks in tokenized_docs]
        self.avgdl: float = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 0.0

        self.tf_by_doc: List[Counter[str]] = [Counter(toks) for toks in tokenized_docs]
        self.df: Counter[str] = Counter()
        self.postings: Dict[str, List[int]] = {}
        for idx, tf in enumerate(self.tf_by_doc):
            for term in tf.keys():
                self.df[term] += 1
                self.postings.setdefault(term, []).append(idx)

        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }

    def score_query_tokens(
        self,
        query_tokens: Sequence[str],
        allowed_indices: Optional[set[int]] = None,
    ) -> Dict[int, float]:
        if self.n_docs == 0 or not query_tokens or self.avgdl <= 0.0:
            return {}

        scores: Dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl

        for term in query_tokens:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            if idf <= 0.0:
                continue
            for doc_idx in postings:
                if allowed_indices is not None and doc_idx not in allowed_indices:
                    continue
                tf = self.tf_by_doc[doc_idx][term]
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (k1 + 1.0)) / denom

        return scores


class BM25Retriever:
    """Exact BM25Okapi retriever with optional secondary accent-folded lexical channel."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer_name: str = "canonical",
        accent_alias_weight: float = 0.0,
        include_title: bool = True,
        retriever_id: Optional[str] = None,
        index_fingerprint: str = "",
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.tokenizer_name = tokenizer_name
        self.accent_alias_weight = float(accent_alias_weight)
        self.include_title = bool(include_title)
        self.retriever_id = retriever_id or f"bm25_{tokenizer_name}"
        self.index_fingerprint = index_fingerprint
        self._tokenizer = resolve_tokenizer(tokenizer_name)

        self.chunks: List[Chunk] = list(chunks)
        self._chunk_id_to_idx: Dict[str, int] = {c.chunk_id: i for i, c in enumerate(self.chunks)}

        def _doc_repr(c: Chunk) -> str:
            if self.include_title and c.title:
                return f"{c.title}\n{c.text}"
            return c.text

        chunk_ids = [c.chunk_id for c in self.chunks]
        primary_tokens = [self._tokenizer(_doc_repr(c)) for c in self.chunks]
        self._primary = _BM25Channel(chunk_ids, primary_tokens, k1=self.k1, b=self.b)

        self._accent: Optional[_BM25Channel] = None
        if self.accent_alias_weight > 0.0:
            accent_tokens = [tokenize_vietnamese_accent_folded(_doc_repr(c)) for c in self.chunks]
            self._accent = _BM25Channel(chunk_ids, accent_tokens, k1=self.k1, b=self.b)

    def search_text(
        self,
        query: str,
        *,
        k: int = 20,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        if not self.chunks:
            return RetrievalResult(
                status=RetrievalStatus.EMPTY,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code="empty_corpus",
            )

        allowed_indices: Optional[set[int]] = None
        if allowed_chunk_ids is not None:
            allowed_indices = {
                self._chunk_id_to_idx[cid]
                for cid in allowed_chunk_ids
                if cid in self._chunk_id_to_idx
            }
            if not allowed_indices:
                return RetrievalResult(
                    status=RetrievalStatus.EMPTY,
                    candidates=[],
                    retriever_id=self.retriever_id,
                    index_fingerprint=self.index_fingerprint,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    reason_code="no_eligible_chunks",
                )

        q_tokens = self._tokenizer(query)
        primary_scores = self._primary.score_query_tokens(q_tokens, allowed_indices)

        combined: Dict[int, float] = dict(primary_scores)
        if self._accent is not None and self.accent_alias_weight > 0.0:
            accent_q_tokens = tokenize_vietnamese_accent_folded(query)
            accent_scores = self._accent.score_query_tokens(accent_q_tokens, allowed_indices)
            for doc_idx, sc in accent_scores.items():
                combined[doc_idx] = combined.get(doc_idx, 0.0) + self.accent_alias_weight * sc

        scored = [
            (doc_idx, score)
            for doc_idx, score in combined.items()
            if score > 0.0 and math.isfinite(score)
        ]
        # Deterministic tie-break: (-score, chunk_id asc)
        scored.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        top_items = scored[: max(1, int(k))]

        candidates = [
            Candidate(
                chunk_id=self.chunks[doc_idx].chunk_id,
                doc_id=self.chunks[doc_idx].doc_id,
                version_id=self.chunks[doc_idx].version_id,
                retriever=self.retriever_id,
                rank=rank_idx,
                raw_score=float(score),
                score_type="bm25",
                provenance={
                    "tokenizer": self.tokenizer_name,
                    "accent_alias_weight": self.accent_alias_weight,
                },
            )
            for rank_idx, (doc_idx, score) in enumerate(top_items, start=1)
        ]

        elapsed = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            status=RetrievalStatus.OK if candidates else RetrievalStatus.EMPTY,
            candidates=candidates,
            retriever_id=self.retriever_id,
            index_fingerprint=self.index_fingerprint,
            elapsed_ms=elapsed,
            reason_code=None if candidates else "no_lexical_match",
        )

    def search(
        self,
        plan: QueryPlan,
        *,
        k: int = 20,
        budget: Optional[RequestBudget] = None,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> RetrievalResult:
        if budget is not None:
            budget.check_active()
        query = plan.standalone_query or plan.normalized_text
        return self.search_text(query, k=k, allowed_chunk_ids=allowed_chunk_ids)
