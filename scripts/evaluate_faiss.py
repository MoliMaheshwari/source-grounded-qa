from pathlib import Path
import json
import time
import numpy as np
import faiss
from tqdm import tqdm

from sentence_transformers import SentenceTransformer
from src.evaluation.metrics import recall_at_k, mean_reciprocal_rank

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERY_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
INDEX_DIR = PROJECT_ROOT / "indexes"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"


def main():
    print("Loading FAISS index...")
    index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))

    with open(INDEX_DIR / "doc_ids.json", "r") as f:
        doc_ids = json.load(f)

    print("Loading model...")
    model = SentenceTransformer(str(MODEL_PATH))

    recalls = {1: [], 5: [], 10: []}
    mrrs = []
    latencies = []

    print("Evaluating FAISS retrieval...")
    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            record = json.loads(line)
            query = record["query"]
            relevant_id = record["relevant_doc_id"]

            query_embedding = model.encode([query], convert_to_numpy=True)

            start = time.time()
            scores, indices = index.search(query_embedding, 10)
            latencies.append(time.time() - start)

            results = [
                {"doc_id": doc_ids[i]}
                for i in indices[0] if i != -1
            ]

            for k in recalls:
                recalls[k].append(
                    recall_at_k(results, relevant_id, k)
                )

            mrrs.append(
                mean_reciprocal_rank(results, relevant_id)
            )

    print("\nFAISS Retrieval Results")
    for k in recalls:
        print(f"Recall@{k}: {sum(recalls[k]) / len(recalls[k]):.4f}")
    print(f"MRR: {sum(mrrs) / len(mrrs):.4f}")
    print(f"Avg Latency: {np.mean(latencies) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
