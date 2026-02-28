from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

from src.data.load_corpus import load_corpus
from src.evaluation.metrics import recall_at_k, mean_reciprocal_rank
from src.models.dual_encoder import DualEncoder

from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
QUERY_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"

def main():
    print("Loading corpus...")
    documents = load_corpus(str(CORPUS_PATH))

    print("Loading model...")
    model = DualEncoder()
    model.model = SentenceTransformer(str(MODEL_PATH))

    print("Encoding documents...")
    doc_texts = [d["text"] for d in documents]
    doc_ids = [d["doc_id"] for d in documents]
    doc_embeddings = model.encode(doc_texts)

    recalls = {1: [], 5: [], 10: []}
    mrrs = []

    print("Evaluating queries...")
    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            record = json.loads(line)
            query = record["query"]
            relevant_id = record["relevant_doc_id"]

            q_emb = model.encode([query])[0]
            scores = np.dot(
                doc_embeddings.cpu().numpy(),
                q_emb.cpu().numpy()
            )

            ranked_indices = np.argsort(scores)[::-1][:10]
            results = [{"doc_id": doc_ids[i]} for i in ranked_indices]

            for k in recalls:
                recalls[k].append(
                    recall_at_k(results, relevant_id, k)
                )
            mrrs.append(
                mean_reciprocal_rank(results, relevant_id)
            )

    print("\nNeural Retrieval Results")
    for k in recalls:
        print(f"Recall@{k}: {sum(recalls[k]) / len(recalls[k]):.4f}")
    print(f"MRR: {sum(mrrs) / len(mrrs):.4f}")

if __name__ == "__main__":
    main()
