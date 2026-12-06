import json
from pathlib import Path
from typing import Optional

import faiss
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.data.load_corpus import load_corpus_map
from src.retrieval.bm25 import BM25Retriever


def reciprocal_rank_fusion(
    *ranked_lists: list[dict],
    k: int = 60,
    top_n: Optional[int] = None,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            doc_id = item["doc_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    if top_n is not None:
        ranked = ranked[:top_n]
    return [{"doc_id": doc_id, "score": score} for doc_id, score in ranked]


class NeuralRetriever:
    """Multi-stage retriever: FAISS HNSW (+ optional BM25 RRF fusion) + optional cross-encoder re-ranking."""

    def __init__(
        self,
        index_path: str | Path,
        doc_ids_path: str | Path,
        corpus_path: str | Path,
        bi_encoder_path: str | Path,
        cross_encoder_name: Optional[str] = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enable_hybrid: bool = True,
        rrf_k: int = 60,
    ):
        self.index = faiss.read_index(str(index_path))
        with open(doc_ids_path, "r", encoding="utf-8") as f:
            self.doc_ids = json.load(f)
        self.corpus = load_corpus_map(str(corpus_path))
        self.bi_encoder = SentenceTransformer(str(bi_encoder_path))
        self.cross_encoder = CrossEncoder(cross_encoder_name) if cross_encoder_name else None
        self.rrf_k = rrf_k
        self.bm25 = (
            BM25Retriever([{"doc_id": doc_id, "text": text} for doc_id, text in self.corpus.items()])
            if enable_hybrid
            else None
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_rerank: bool = True,
        use_hybrid: bool = True,
        candidate_k: int = 20,
    ) -> list[dict]:
        """Retrieve top-k documents for a query, filtering invalid FAISS -1 indices."""
        if self.index.ntotal == 0 or top_k <= 0:
            return []

        need_pool = (use_rerank and self.cross_encoder is not None) or (use_hybrid and self.bm25 is not None)
        fetch_k = max(top_k, candidate_k) if need_pool else top_k
        fetch_k = min(fetch_k, self.index.ntotal)

        q_emb = self.bi_encoder.encode([query], convert_to_numpy=True)
        scores, indices = self.index.search(q_emb, fetch_k)

        dense_candidates = [
            {"doc_id": self.doc_ids[idx], "score": float(score)}
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]

        if use_hybrid and self.bm25 is not None:
            bm25_candidates = self.bm25.search(query, top_k=fetch_k)
            fused = reciprocal_rank_fusion(
                bm25_candidates,
                dense_candidates,
                k=self.rrf_k,
                top_n=fetch_k,
            )
            candidates = [(item["doc_id"], item["score"]) for item in fused]
        else:
            candidates = [(item["doc_id"], item["score"]) for item in dense_candidates]

        if not candidates:
            return []

        if use_rerank and self.cross_encoder is not None:
            pairs = [(query, self.corpus[doc_id]) for doc_id, _ in candidates]
            rerank_scores = self.cross_encoder.predict(pairs, batch_size=len(pairs))
            candidates = sorted(
                ((doc_id, float(score)) for (doc_id, _), score in zip(candidates, rerank_scores)),
                key=lambda x: x[1],
                reverse=True,
            )

        results = []
        for rank, (doc_id, score) in enumerate(candidates[:top_k], start=1):
            results.append({
                "rank": rank,
                "doc_id": doc_id,
                "text": self.corpus[doc_id],
                "score": score,
            })
        return results
