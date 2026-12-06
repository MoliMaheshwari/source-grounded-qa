from pathlib import Path
import json
import time
import numpy as np
import faiss
from tqdm import tqdm

from sentence_transformers import SentenceTransformer, CrossEncoder
from src.data.load_corpus import load_corpus_map
from src.evaluation.metrics import recall_at_k, mean_reciprocal_rank

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
QUERY_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
INDEX_DIR = PROJECT_ROOT / "indexes"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"


def main():
    print("Loading corpus and FAISS index...")
    corpus = load_corpus_map(str(CORPUS_PATH))
    index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))

    with open(INDEX_DIR / "doc_ids.json", "r") as f:
        doc_ids = json.load(f)

    print("Loading models...")
    bi_encoder = SentenceTransformer(str(MODEL_PATH))
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    recalls = {1: [], 5: [], 10: []}
    mrrs = []
    latencies = []

    print("Evaluating re-ranked retrieval...")
    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            record = json.loads(line)
            query = record["query"]
            relevant_id = record["relevant_doc_id"]

            # Step 1: FAISS retrieval
            query_emb = bi_encoder.encode([query], convert_to_numpy=True)
            start = time.time()
            _, indices = index.search(query_emb, 20)

            candidate_doc_ids = [
                doc_ids[i] for i in indices[0] if i != -1
            ]

            # Step 2: Cross-encoder re-ranking
            pairs = [(query, corpus[doc_id]) for doc_id in candidate_doc_ids]
            scores = cross_encoder.predict(pairs)

            ranked = sorted(
                zip(candidate_doc_ids, scores),
                key=lambda x: x[1],
                reverse=True
            )

            latencies.append(time.time() - start)

            results = [
                {"doc_id": doc_id}
                for doc_id, _ in ranked[:10]
            ]

            for k in recalls:
                recalls[k].append(
                    recall_at_k(results, relevant_id, k)
                )

            mrrs.append(
                mean_reciprocal_rank(results, relevant_id)
            )

    print("\nRe-Ranked Retrieval Results")
    for k in recalls:
        print(f"Recall@{k}: {sum(recalls[k]) / len(recalls[k]):.4f}")
    print(f"MRR: {sum(mrrs) / len(mrrs):.4f}")
    print(f"Avg Latency (Retrieval + Re-rank): {np.mean(latencies) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
