# Source-Grounded Question Answering System (Neural Search + RAG)

An end-to-end Retrieval-Augmented Generation (RAG) system that retrieves relevant documents using classical and neural search, and generates answers strictly grounded in retrieved evidence.

---

## 🚀 Overview

This project explores how modern AI systems combine:

- **Lexical retrieval (BM25)**
- **Neural dense retrieval (Dual Encoder)**
- **FAISS indexing (HNSW)**
- **Cross-encoder re-ranking**
- **Grounded generation using LLMs**

The system enforces strict grounding constraints to reduce hallucinations.

---

## 🧠 Architecture

User Query  
→ Retrieval (BM25 / Dense)  
→ FAISS Index Search  
→ Cross-Encoder Re-ranking  
→ Context Assembly  
→ LLM (Ollama)  
→ Grounded Answer  

---

## 📊 Evaluation

Neural Retrieval Performance:

- Recall@1 ≈ 0.99  
- Recall@5 ≈ 1.00  
- MRR ≈ 0.998  

Evaluated on a 10k+ document corpus.

---

## 🛠 Tech Stack

- Python
- PyTorch
- Sentence-Transformers
- FAISS (HNSW)
- LangChain
- Ollama (LLM backend)
- Streamlit (UI)

---

