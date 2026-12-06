import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm

from src.data.load_corpus import load_corpus
from src.evaluation.metrics import mean_reciprocal_rank, recall_at_k
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.neural_retriever import reciprocal_rank_fusion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
EVAL_QUERY_PATH = PROJECT_ROOT / "data" / "eval" / "eval_queries.jsonl"
INDEX_DIR = PROJECT_ROOT / "indexes"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"


def load_answerable_queries(path: Path) -> list[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("answerable", True) and rec.get("relevant_doc_id") is not None:
                queries.append(rec)
    return queries


def compute_metrics(all_results: list[list[dict]], relevant_ids: list[int], latencies: list[float]) -> dict:
    recalls = {1: [], 5: [], 10: []}
    mrrs = []
    for results, rel_id in zip(all_results, relevant_ids):
        for k in recalls:
            recalls[k].append(recall_at_k(results, rel_id, k))
        mrrs.append(mean_reciprocal_rank(results, rel_id))
    return {
        "r1": sum(recalls[1]) / len(recalls[1]),
        "r5": sum(recalls[5]) / len(recalls[5]),
        "r10": sum(recalls[10]) / len(recalls[10]),
        "mrr": sum(mrrs) / len(mrrs),
        "latency_ms": float(np.mean(latencies) * 1000),
    }


def rerank_pool(
    cross_encoder: CrossEncoder,
    query_texts: list[str],
    candidate_lists: list[list[dict]],
    base_latencies: list[float],
    corpus_map: dict,
    desc: str,
) -> tuple[list[list[dict]], list[float]]:
    rerank_results = []
    rerank_latencies = []
    for q, candidates, base_lat in tqdm(
        zip(query_texts, candidate_lists, base_latencies),
        total=len(query_texts),
        desc=desc,
    ):
        cand_ids = [c["doc_id"] for c in candidates]
        pairs = [(q, corpus_map[doc_id]) for doc_id in cand_ids]
        t0 = time.time()
        scores = cross_encoder.predict(pairs, batch_size=20)
        ranked = sorted(zip(cand_ids, scores), key=lambda x: x[1], reverse=True)
        rerank_latencies.append(base_lat + (time.time() - t0))
        rerank_results.append([{"doc_id": doc_id} for doc_id, _ in ranked[:10]])
    return rerank_results, rerank_latencies


def main():
    parser = argparse.ArgumentParser(description="Benchmark all retrieval stages on held-out eval queries.")
    parser.add_argument("--query-path", type=Path, default=EVAL_QUERY_PATH)
    parser.add_argument("--skip-zeroshot", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    queries = load_answerable_queries(args.query_path)
    relevant_ids = [q["relevant_doc_id"] for q in queries]
    query_texts = [q["query"] for q in queries]
    print(f"Loaded {len(queries)} answerable eval queries from {args.query_path}")

    documents = load_corpus(str(CORPUS_PATH))
    corpus_map = {d["doc_id"]: d["text"] for d in documents}
    doc_texts = [d["text"] for d in documents]
    corpus_doc_ids = [d["doc_id"] for d in documents]

    rows = []

    # 1. BM25
    print("\n[1/5] Evaluating BM25...")
    bm25 = BM25Retriever(documents)
    bm25_top20 = []
    bm25_latencies = []
    for q in tqdm(query_texts, desc="BM25"):
        t0 = time.time()
        res = bm25.search(q, top_k=20)
        bm25_latencies.append(time.time() - t0)
        bm25_top20.append(res)
    rows.append(("BM25", compute_metrics([r[:10] for r in bm25_top20], relevant_ids, bm25_latencies)))

    # 2. Zero-shot baseline (all-MiniLM-L6-v2)
    if not args.skip_zeroshot:
        print("\n[2/5] Evaluating Zero-Shot all-MiniLM-L6-v2...")
        zs_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        zs_doc_embs = zs_model.encode(doc_texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
        zs_q_embs = zs_model.encode(query_texts, batch_size=32, convert_to_numpy=True, normalize_embeddings=True)
        zs_results = []
        zs_latencies = []
        for q_emb in zs_q_embs:
            t0 = time.time()
            scores = np.dot(zs_doc_embs, q_emb)
            top_idx = np.argpartition(scores, -10)[-10:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            zs_latencies.append(time.time() - t0)
            zs_results.append([{"doc_id": corpus_doc_ids[i]} for i in top_idx])
        rows.append(("Zero-Shot all-MiniLM-L6-v2", compute_metrics(zs_results, relevant_ids, zs_latencies)))

    # 3. Fine-tuned Dual Encoder + FAISS HNSW
    print("\n[3/5] Evaluating Fine-Tuned Dual Encoder (FAISS HNSW)...")
    index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))
    with open(INDEX_DIR / "doc_ids.json", "r", encoding="utf-8") as f:
        index_doc_ids = json.load(f)
    bi_encoder = SentenceTransformer(str(MODEL_PATH))

    ft_top20 = []
    ft_latencies = []
    for q in tqdm(query_texts, desc="FAISS HNSW"):
        q_emb = bi_encoder.encode([q], convert_to_numpy=True)
        t0 = time.time()
        _, indices = index.search(q_emb, 20)
        ft_latencies.append(time.time() - t0)
        ft_top20.append([{"doc_id": index_doc_ids[i]} for i in indices[0] if i != -1])
    rows.append(("Dual Encoder (FAISS HNSW)", compute_metrics([r[:10] for r in ft_top20], relevant_ids, ft_latencies)))

    # 4. Hybrid RRF (BM25 + FAISS)
    print("\n[4/6] Evaluating Hybrid (BM25 + FAISS RRF)...")
    hybrid_top20 = []
    hybrid_latencies = []
    for b_res, f_res, b_lat, f_lat in zip(bm25_top20, ft_top20, bm25_latencies, ft_latencies):
        t0 = time.time()
        fused = reciprocal_rank_fusion(b_res, f_res, top_n=20)
        hybrid_latencies.append(b_lat + f_lat + (time.time() - t0))
        hybrid_top20.append(fused)
    rows.append(("Hybrid (BM25 + FAISS RRF)", compute_metrics([r[:10] for r in hybrid_top20], relevant_ids, hybrid_latencies)))

    # 5 & 6. Cross-Encoder Re-ranking over FAISS and Hybrid RRF
    if not args.skip_rerank:
        print("\n[5/6] Evaluating FAISS + Cross-Encoder Re-rank...")
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        faiss_rerank_res, faiss_rerank_lat = rerank_pool(
            cross_encoder, query_texts, ft_top20, ft_latencies, corpus_map, "Cross-Encoder (FAISS)"
        )
        rows.append(("FAISS + Cross-Encoder Re-rank", compute_metrics(faiss_rerank_res, relevant_ids, faiss_rerank_lat)))

        print("\n[6/6] Evaluating Hybrid (BM25 + FAISS RRF) + Cross-Encoder Re-rank...")
        hybrid_rerank_res, hybrid_rerank_lat = rerank_pool(
            cross_encoder, query_texts, hybrid_top20, hybrid_latencies, corpus_map, "Cross-Encoder (Hybrid)"
        )
        rows.append(("Hybrid RRF + Cross-Encoder Re-rank", compute_metrics(hybrid_rerank_res, relevant_ids, hybrid_rerank_lat)))

    print("\n### Held-Out Retrieval Evaluation Results\n")
    print("| Stage | Recall@1 | Recall@5 | Recall@10 | MRR | Avg Latency |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name, m in rows:
        print(
            f"| {name} | {m['r1']:.4f} | {m['r5']:.4f} | {m['r10']:.4f} | {m['mrr']:.4f} | {m['latency_ms']:.2f} ms |"
        )


if __name__ == "__main__":
    main()
