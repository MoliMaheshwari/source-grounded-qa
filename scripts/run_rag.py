from pathlib import Path
import json
import subprocess

import faiss
from sentence_transformers import SentenceTransformer

from src.rag.prompt import RAG_PROMPT

from src.rag.langchain_rag import build_langchain_rag


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "indexes"
CORPUS_PATH = PROJECT_ROOT / "data/processed/documents.jsonl"
MODEL_PATH = PROJECT_ROOT / "models/dual_encoder"

USE_LANGCHAIN = True  # set False to use manual RAG



def load_corpus():
    docs = {}
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            docs[record["doc_id"]] = record["text"]
    return docs


def query_ollama(prompt: str):
    process = subprocess.Popen(
        ["ollama", "run", "llama3"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )
    output, _ = process.communicate(prompt)
    return output.strip()



def main():
    print("Loading components...")
    index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))

    with open(INDEX_DIR / "doc_ids.json") as f:
        doc_ids = json.load(f)

    corpus = load_corpus()
    encoder = SentenceTransformer(str(MODEL_PATH))

    while True:
        question = input("\nAsk a question (or type 'exit'): ")
        if question.lower() == "exit":
            break

        q_emb = encoder.encode([question], convert_to_numpy=True)
        _, indices = index.search(q_emb, 5)

        context_chunks = []
        for rank, idx in enumerate(indices[0], start=1):
            doc_id = doc_ids[idx]
            context_chunks.append(
                f"[Document {rank}]\n{corpus[doc_id]}"
            )

        context = "\n\n".join(context_chunks)

        prompt = RAG_PROMPT.format(
            context=context,
            question=question
        )

        if USE_LANGCHAIN:
            rag_chain = build_langchain_rag()
            answer = rag_chain.invoke({
                "context": context,
                "question": question
            })
        else:
            answer = query_ollama(prompt)


        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
