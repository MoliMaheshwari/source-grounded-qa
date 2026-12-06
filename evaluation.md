# Evaluation

## Methodology & Data Split

- **Corpus**: 20,000 Wikipedia paragraphs (`data/processed/documents.jsonl`).
- **Held-Out Eval Set** (`data/eval/eval_queries.jsonl`):
  - **60 answerable queries** generated from held-out paragraphs using `google/flan-t5-base` (verified **0 overlap** with `positive_doc_id` / `negative_doc_id` in `hard_negatives.jsonl` or `queries.jsonl`, and filtered to exclude verbatim document substrings).
  - **30 unanswerable queries** (out-of-corpus / fictional facts) to test refusal behavior.

---

## 1. Retrieval Benchmark (Held-Out, n=60 Answerable Queries)

Reproduced with:
```bash
python -m scripts.evaluate_retrieval --skip-zeroshot
```

| Stage | Recall@1 | Recall@5 | Recall@10 | MRR | Avg Latency (CPU) |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.7333 | 0.8833 | 0.9333 | 0.7998 | 69.30 ms |
| Dual Encoder (FAISS HNSW) | 0.5833 | 0.7333 | 0.8000 | 0.6434 | **0.09 ms** |
| Hybrid (BM25 + FAISS RRF) | 0.7000 | 0.9333 | 0.9833 | 0.7953 | 69.42 ms |
| FAISS + Cross-Encoder Re-rank | 0.7167 | 0.8167 | 0.8167 | 0.7539 | 525.09 ms |
| **Hybrid RRF + Cross-Encoder Re-rank** | **0.8500** | **0.9500** | **0.9833** | **0.8982** | 685.78 ms |

### Key Takeaways
- **Hybrid + Re-ranking Wins Across Every Accuracy Metric**: Fusing BM25 + FAISS via RRF before cross-encoder re-ranking lifts Recall@1 from **0.5833 → 0.8500** (+26.7 pts over FAISS alone, +13.3 pts over FAISS+Cross-Encoder) and Recall@5 from **0.7333 → 0.9500**.
- **Speed vs. Recall**: FAISS HNSW alone searches 20k vectors in sub-millisecond latency (**0.09 ms** search time), while adding BM25 RRF + Cross-Encoder trades ~686 ms on CPU for major precision gains.
- **Zero-Shot Baseline**: Run `python -m scripts.evaluate_retrieval` (without `--skip-zeroshot`, recommended on GPU) to include brute-force `sentence-transformers/all-MiniLM-L6-v2` alongside the fine-tuned dual encoder.

---

## 2. End-to-End Grounding & Refusal Evaluation

Pipeline: `Hybrid (BM25 + FAISS RRF) top-20 → Cross-Encoder top-5 → Prompt → Generator`

| Metric | `llama3.2:3b` (Ollama, Hybrid + Re-rank, n=30+30) | `flan-t5-base` (Offline FAISS + Re-rank, n=20+20) |
| --- | --- | --- |
| Context Recall@5 (Answerable) | **0.9333** (28/30) | 0.8500 (17/20) |
| Answerable Non-Refusal Rate | 0.6333 (19/30) | **0.9500** (19/20) |
| Valid Citation Rate (`Document N`) | **0.5667** (17/30; 16/19 non-refused) | 0.0000 (0/20) |
| Unanswerable Refusal Accuracy | **1.0000** (30/30) | 0.5500 (11/20) |
| Avg Generation Latency | 12504.3 ms | 2637.7 ms |

### Grounding Observations
- **Zero Hallucinations on Unanswerables (`llama3.2:3b`)**: `llama3.2:3b` achieved **1.0000 Refusal Accuracy** (30/30 unanswerable questions refused), compared to `0.5500` for `flan-t5-base`.
- **Citation Compliance**: Of the 19 non-refused answerable questions `llama3.2:3b` answered, **16/19 (84.2%)** cited valid document numbers (`0.5667` overall across all 30 queries, including 1 partial answer that also included a refusal), whereas `flan-t5-base` produced `0.0000`.
- **Precision vs. Recall Trade-off**: Under the strict `"Do NOT make assumptions"` prompt, `llama3.2:3b` was conservative on 9 underspecified answerable questions (refusing rather than guessing) and correctly refused on the 2 queries missed by retrieval (`Context Recall@5 = 0.9333`).

Reproduced with:
```bash
python -m scripts.evaluate_rag --backend ollama --model llama3.2:3b --max-answerable 30 --max-unanswerable 30 --output data/eval/rag_eval_ollama.json
```
*(Offline baseline: `python -m scripts.evaluate_rag --backend flan-t5 --max-answerable 20 --max-unanswerable 20 --output data/eval/rag_eval_flan_t5.json`)*
