from pathlib import Path
import json
import time
import numpy as np
import faiss

from src.data.load_corpus import load_corpus
from src.models.dual_encoder import DualEncoder

from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data/processed/documents.jsonl"
INDEX_PATH = PROJECT_ROOT / "indexes"
INDEX_PATH.mkdir(exist_ok=True)

def main():
    print("Loading corpus...")
    documents = load_corpus(str(CORPUS_PATH))
    texts = [d["text"] for d in documents]
    doc_ids = [d["doc_id"] for d in documents]

    print("Loading model...")
    model = DualEncoder()
    model.model = SentenceTransformer("models/dual_encoder")


    print("Encoding documents...")
    embeddings = model.encode(texts).cpu().numpy()
    dim = embeddings.shape[1]

    print("Building FAISS HNSW index...")
    index = faiss.IndexHNSWFlat(dim, 32)
    index.hnsw.efConstruction = 200

    start = time.time()
    index.add(embeddings)
    print(f"Index built in {time.time() - start:.2f}s")

    print("Saving index...")
    faiss.write_index(index, str(INDEX_PATH / "hnsw.index"))

    with open(INDEX_PATH / "doc_ids.json", "w") as f:
        json.dump(doc_ids, f)

    print("FAISS index saved successfully.")

if __name__ == "__main__":
    main()
