"""Sublinear char+word TF-IDF cosine retriever (offline CPU lexical/subword baseline)."""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.budgets import RequestBudget
from app.core.contracts import (
    Candidate,
    Chunk,
    QueryPlan,
    RetrievalResult,
    RetrievalStatus,
    normalize_nfc,
)
from app.rag.retrievers.tokenizer import strip_vietnamese_accents


class TfidfSubwordRetriever:
    """Combines word (1-2 gram) and accent-folded char_wb (3-5 gram) sublinear TF-IDF cosine."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        include_title: bool = True,
        retriever_id: str = "tfidf_word_char",
        index_fingerprint: str = "",
    ) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.include_title = include_title
        self.retriever_id = retriever_id
        self.index_fingerprint = index_fingerprint
        self._chunk_id_to_idx: Dict[str, int] = {c.chunk_id: i for i, c in enumerate(self.chunks)}

        texts = [
            normalize_nfc(f"{c.title}\n{c.text}" if (include_title and c.title) else c.text).lower()
            for c in self.chunks
        ]
        folded_texts = [strip_vietnamese_accents(t) for t in texts]

        if texts:
            self._word_vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
                norm="l2",
            )
            self._char_vec = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                norm="l2",
            )
            w_mat = self._word_vec.fit_transform(texts)
            c_mat = self._char_vec.fit_transform(folded_texts)
            # Combine with equal L2 scaling -> cosine in [0, 1]
            self._matrix = hstack([w_mat * (0.5 ** 0.5), c_mat * (0.5 ** 0.5)]).tocsr()
        else:
            self._word_vec = None
            self._char_vec = None
            self._matrix = None

    def search_text(
        self,
        query: str,
        *,
        k: int = 20,
        allowed_chunk_ids: Optional[set[str]] = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        if not self.chunks or self._matrix is None:
            return RetrievalResult(
                status=RetrievalStatus.EMPTY,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code="empty_corpus",
            )

        q_nfc = normalize_nfc(query).lower().strip()
        if not q_nfc:
            return RetrievalResult(
                status=RetrievalStatus.EMPTY,
                candidates=[],
                retriever_id=self.retriever_id,
                index_fingerprint=self.index_fingerprint,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                reason_code="empty_query",
            )

        q_w = self._word_vec.transform([q_nfc])
        q_c = self._char_vec.transform([strip_vietnamese_accents(q_nfc)])
        q_mat = hstack([q_w * (0.5 ** 0.5), q_c * (0.5 ** 0.5)]).tocsr()
        scores = np.asarray((self._matrix @ q_mat.T).toarray()).ravel()

        pairs = []
        for idx, sc in enumerate(scores):
            cid = self.chunks[idx].chunk_id
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            fsc = float(sc)
            if fsc > 1e-9 and np.isfinite(fsc):
                pairs.append((idx, fsc))

        pairs.sort(key=lambda item: (-item[1], self.chunks[item[0]].chunk_id))
        top_items = pairs[: max(1, int(k))]

        candidates = [
            Candidate(
                chunk_id=self.chunks[idx].chunk_id,
                doc_id=self.chunks[idx].doc_id,
                version_id=self.chunks[idx].version_id,
                retriever=self.retriever_id,
                rank=rank_idx,
                raw_score=score,
                score_type="tfidf_cosine",
                provenance={"channels": ["word_1_2", "char_wb_3_5_folded"]},
            )
            for rank_idx, (idx, score) in enumerate(top_items, start=1)
        ]

        return RetrievalResult(
            status=RetrievalStatus.OK if candidates else RetrievalStatus.EMPTY,
            candidates=candidates,
            retriever_id=self.retriever_id,
            index_fingerprint=self.index_fingerprint,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            reason_code=None if candidates else "no_tfidf_match",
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
