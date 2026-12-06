from pathlib import Path

import streamlit as st

from src.rag.langchain_rag import build_langchain_rag
from src.rag.ollama import query_ollama
from src.rag.prompt import RAG_PROMPT, format_context
from src.retrieval.neural_retriever import NeuralRetriever

PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_ROOT / "indexes"
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"

st.set_page_config(
    page_title="Source-Grounded Question Answering",
    page_icon="🔎",
    layout="centered",
)


@st.cache_resource
def load_pipeline():
    retriever = NeuralRetriever(
        index_path=INDEX_DIR / "hnsw.index",
        doc_ids_path=INDEX_DIR / "doc_ids.json",
        corpus_path=CORPUS_PATH,
        bi_encoder_path=MODEL_PATH,
    )
    rag_chain = build_langchain_rag()
    return retriever, rag_chain


st.title("🔎 Source-Grounded Question Answering")

st.markdown(
    """
An end-to-end **Retrieval-Augmented Generation (RAG)** system that combines  
neural retrieval, FAISS HNSW indexing, cross-encoder re-ranking, and **grounded answer generation**.

- Answers are generated **only from retrieved sources**
- The system **refuses** to answer when information is missing
- Fully local, free, and reproducible
"""
)

retriever, rag_chain = load_pipeline()

st.markdown("## 🌍 Ask Questions Over Wikipedia Corpus")

rag_mode = st.radio(
    "RAG Orchestration Mode",
    options=["LangChain", "Custom (Manual)"],
    index=0,
    help="Both modes use the same retriever and Ollama LLM. LangChain is used only for orchestration.",
)
use_hybrid = st.checkbox(
    "Enable Hybrid Retrieval (BM25 + FAISS RRF)",
    value=True,
    help="Fuses lexical BM25 and dense FAISS candidates via Reciprocal Rank Fusion.",
)
use_rerank = st.checkbox(
    "Enable Cross-Encoder Re-ranking (top-20 → top-5)",
    value=True,
    help="Re-ranks top-20 retrieved candidates with cross-encoder/ms-marco-MiniLM-L-6-v2.",
)

query = st.text_input("Enter your question:")

if query:
    with st.spinner("Retrieving documents and generating answer..."):
        results = retriever.retrieve(
            query,
            top_k=5,
            use_rerank=use_rerank,
            use_hybrid=use_hybrid,
            candidate_k=20,
        )
        context = format_context(results)

        try:
            if rag_mode == "Custom (Manual)":
                prompt = RAG_PROMPT.format(context=context, question=query)
                answer = query_ollama(prompt)
            else:
                answer = rag_chain.invoke({"context": context, "question": query})
        except Exception as exc:
            st.error(f"Failed to generate answer: {exc}")
            answer = None

    if answer is not None:
        st.subheader("Answer")
        st.write(answer)

    with st.expander("📚 Retrieved Context"):
        for r in results:
            st.markdown(f"**Document {r['rank']}** (doc_id={r['doc_id']}, score={r['score']:.4f})")
            st.write(r["text"])
