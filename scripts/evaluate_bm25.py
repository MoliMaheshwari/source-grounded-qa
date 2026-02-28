import json
from tqdm import tqdm

from src.data.load_corpus import load_corpus
from src.retrieval.bm25 import BM25Retriever
from src.evaluation.metrics import recall_at_k, mean_reciprocal_rank

CORPUS_PATH = "data/processed/documents.jsonl"
QUERY_PATH = "data/processed/queries.jsonl"
HARD_NEGATIVE_PATH = "data/processed/hard_negatives.jsonl"

def main():
    documents = load_corpus(CORPUS_PATH)
    retriever = BM25Retriever(documents)

    recalls = {1: [], 5: [], 10: []}
    mrrs = []
    hard_negatives = []

    with open(QUERY_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f):
            record = json.loads(line)
            query = record["query"]
            relevant_id = record["relevant_doc_id"]

            results = retriever.search(query, top_k=10)

            # Collect hard negatives:
            # Top BM25 results that are NOT the correct document
            for r in results[1:5]:
                if r["doc_id"] != relevant_id:
                    hard_negatives.append({
                        "query": query,
                        "positive_doc_id": relevant_id,
                        "negative_doc_id": r["doc_id"]
                    })


            for k in recalls:
                recalls[k].append(
                    recall_at_k(results, relevant_id, k)
                )
            mrrs.append(
                mean_reciprocal_rank(results, relevant_id)
            )

    print("BM25 Evaluation Results")
    for k in recalls:
        print(f"Recall@{k}: {sum(recalls[k]) / len(recalls[k]):.4f}")
    print(f"MRR: {sum(mrrs) / len(mrrs):.4f}")

        # Save hard negatives to disk
    with open(HARD_NEGATIVE_PATH, "w", encoding="utf-8") as f:
        for item in hard_negatives:
            f.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    main()
