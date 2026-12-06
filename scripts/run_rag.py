from pathlib import Path

from src.rag.langchain_rag import build_langchain_rag
from src.rag.ollama import query_ollama
from src.rag.prompt import RAG_PROMPT, format_context
from src.retrieval.neural_retriever import NeuralRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "indexes"
CORPUS_PATH = PROJECT_ROOT / "data/processed/documents.jsonl"
MODEL_PATH = PROJECT_ROOT / "models/dual_encoder"

USE_LANGCHAIN = True  # set False to use manual RAG
USE_HYBRID = True
USE_RERANK = True


def main():
    print("Loading components...")
    retriever = NeuralRetriever(
        index_path=INDEX_DIR / "hnsw.index",
        doc_ids_path=INDEX_DIR / "doc_ids.json",
        corpus_path=CORPUS_PATH,
        bi_encoder_path=MODEL_PATH,
        enable_hybrid=USE_HYBRID,
    )
    rag_chain = build_langchain_rag() if USE_LANGCHAIN else None

    while True:
        question = input("\nAsk a question (or type 'exit'): ")
        if question.lower() == "exit":
            break

        results = retriever.retrieve(
            question,
            top_k=5,
            use_rerank=USE_RERANK,
            use_hybrid=USE_HYBRID,
            candidate_k=20,
        )
        context = format_context(results)

        try:
            if USE_LANGCHAIN:
                answer = rag_chain.invoke({
                    "context": context,
                    "question": question,
                })
            else:
                prompt = RAG_PROMPT.format(
                    context=context,
                    question=question,
                )
                answer = query_ollama(prompt)
        except Exception as exc:
            print(f"\nError generating answer: {exc}")
            continue

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
