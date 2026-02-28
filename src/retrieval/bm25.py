from rank_bm25 import BM25Okapi
from src.retrieval.tokenization import tokenize

class BM25Retriever:
    def __init__(self, documents):
        self.documents = documents
        self.corpus_tokens = [
            tokenize(doc["text"]) for doc in documents
        ]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = 10):
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []
        for idx in ranked_indices:
            results.append({
                "doc_id": self.documents[idx]["doc_id"],
                "text": self.documents[idx]["text"],
                "score": scores[idx]
            })

        return results
