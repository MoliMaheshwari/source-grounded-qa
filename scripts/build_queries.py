import random
from src.data.load_corpus import load_corpus
import json


CORPUS_PATH = "data/processed/documents.jsonl"
OUTPUT_PATH = "data/processed/queries.jsonl"
NUM_QUERIES = 500

def main():
    documents = load_corpus(CORPUS_PATH)
    sampled_docs = random.sample(documents, NUM_QUERIES)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for doc in sampled_docs:
            sentences = doc["text"].split(".")
            if len(sentences) < 2:
                continue

            query = sentences[0].strip()
            record = {
                "query": query,
                "relevant_doc_id": doc["doc_id"]
            }
            f.write(json.dumps(record) + "\n")

if __name__ == "__main__":
    main()
