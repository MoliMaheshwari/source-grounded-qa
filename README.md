# Source-Grounded Question Answering System (Neural Search + RAG)

An end-to-end Retrieval-Augmented Generation (RAG) system over a 20,000-paragraph Wikipedia corpus combining **Hybrid Retrieval (BM25 + Fine-Tuned Dual Encoder FAISS HNSW via RRF)**, **Cross-Encoder Re-ranking**, and **strict source-grounded prompting** served via **FastAPI**, **Streamlit**, and CLI.

---

## Architecture

```text
User Query
  → Hybrid Candidate Retrieval (BM25 + FAISS HNSW fused via RRF → top-20)
  → Cross-Encoder Re-ranking (ms-marco-MiniLM-L-6-v2 → top-5)
  → Context Assembly ([Document 1]..[Document 5])
  → Strict Grounded Prompt (LangChain or manual CLI)
  → Local LLM (Ollama) → Grounded Answer / Refusal + Citations
```

---

## Quickstart

### 1. Environment & Dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Local LLM Setup (Ollama)
Install [Ollama](https://ollama.com/) and pull the default model (`llama3.2:3b`, or override via `OLLAMA_MODEL` e.g. `llama3` or `qwen2.5:3b`):
```bash
ollama pull llama3.2:3b
```

### 3. Run the API, UI, or CLI
**FastAPI Service:**
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```
- `GET /health` — service & index status
- `POST /ask` — JSON body `{"question": "...", "top_k": 5, "use_hybrid": true, "use_rerank": true}`

**Docker:**
```bash
docker build -t source-grounded-qa .
docker run -p 8000:8000 -e OLLAMA_MODEL=llama3.2:3b source-grounded-qa
```

**Streamlit UI:**
```bash
streamlit run app.py
```

**Interactive CLI:**
```bash
python -m scripts.run_rag
```

---

## Data, Training & Evaluation Scripts

All scripts run from the repository root as Python modules:

```bash
# Build 20,000-paragraph Wikipedia corpus & mine BM25 hard negatives
python -m scripts.build_corpus
python -m scripts.build_queries
python -m scripts.evaluate_bm25

# Fine-tune dual encoder & build FAISS HNSW index
python -m scripts.train_dual_encoder
python -m scripts.build_faiss_index

# Build held-out non-verbatim eval set (60 answerable + 30 unanswerable)
python -m scripts.build_eval_queries --num-answerable 60

# Benchmark all retrieval stages
python -m scripts.evaluate_retrieval --skip-zeroshot

# Benchmark end-to-end RAG grounding, citations, and refusal accuracy
python -m scripts.evaluate_rag --backend ollama --model llama3.2:3b --max-answerable 30 --max-unanswerable 30
```

## Evaluation Highlights

- **Hybrid RRF + Cross-Encoder** (held-out, n=60): **0.8500 Recall@1**, **0.9500 Recall@5**, **0.9833 Recall@10**, **0.8982 MRR** (vs. `0.5833` Recall@1 for FAISS HNSW alone).
- **End-to-End Grounding (`llama3.2:3b`, n=30+30)**: **0.9333 Context Recall@5**, **1.0000 Refusal Accuracy** (0/30 hallucinations on unanswerables), **0.5667 Valid Citation Rate** (16/19 non-refused answers cited valid documents).

See [evaluation.md](evaluation.md) for full held-out retrieval and RAG grounding benchmarks.

---

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Tech Stack

- Python, PyTorch, Sentence-Transformers (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`)
- FAISS (`IndexHNSWFlat`), `rank-bm25`
- FastAPI, Uvicorn, Docker, Streamlit
- LangChain, Ollama
