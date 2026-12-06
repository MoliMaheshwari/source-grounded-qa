import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.rag.langchain_rag import build_langchain_rag
from src.rag.prompt import RAG_PROMPT, format_context
from src.retrieval.neural_retriever import NeuralRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
EVAL_QUERY_PATH = PROJECT_ROOT / "data" / "eval" / "eval_queries.jsonl"
INDEX_DIR = PROJECT_ROOT / "indexes"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"

REFUSAL_PATTERNS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information",
    "cannot answer",
    "can't answer",
    "not contained in the context",
    "no information",
    "not mentioned in the context",
)


def is_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(p in lowered for p in REFUSAL_PATTERNS)


def has_valid_citation(answer: str, num_docs: int) -> bool:
    matches = re.findall(r"(?:\[)?Document\s+(\d+)(?:\])?", answer, flags=re.IGNORECASE)
    if not matches:
        return False
    cited_nums = [int(m) for m in matches]
    return all(1 <= n <= num_docs for n in cited_nums)


def build_flan_t5_generator():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def generate(context: str, question: str) -> str:
        # Keep instructions + question intact within seq2seq budget by trimming context blocks
        trimmed_blocks = [
            " ".join(block.split()[:90]) for block in context.split("\n\n")
        ]
        trimmed_context = "\n\n".join(trimmed_blocks)
        prompt = RAG_PROMPT.format(context=trimmed_context, question=question)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
        outputs = model.generate(**inputs, max_new_tokens=96)
        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    return generate


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG grounding, citations, and refusal accuracy.")
    parser.add_argument("--query-path", type=Path, default=EVAL_QUERY_PATH)
    parser.add_argument("--backend", choices=["ollama", "flan-t5"], default="ollama")
    parser.add_argument("--model", type=str, default=None, help="Ollama model name (defaults to OLLAMA_MODEL env var or llama3).")
    parser.add_argument("--max-answerable", type=int, default=30)
    parser.add_argument("--max-unanswerable", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    retriever = NeuralRetriever(
        index_path=INDEX_DIR / "hnsw.index",
        doc_ids_path=INDEX_DIR / "doc_ids.json",
        corpus_path=CORPUS_PATH,
        bi_encoder_path=MODEL_PATH,
        cross_encoder_name=None if args.no_rerank else "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enable_hybrid=not args.no_hybrid,
    )

    if args.backend == "ollama":
        from src.rag.langchain_llm import get_llm
        from src.rag.langchain_prompt import RAG_PROMPT as LC_PROMPT

        llm = get_llm(model=args.model)
        rag_chain = LC_PROMPT | llm
        generate = lambda ctx, q: rag_chain.invoke({"context": ctx, "question": q})
    else:
        generate = build_flan_t5_generator()

    all_records = [json.loads(line) for line in open(args.query_path, "r", encoding="utf-8")]
    ans_records = [r for r in all_records if r.get("answerable", True)][: args.max_answerable]
    unans_records = [r for r in all_records if not r.get("answerable", True)][: args.max_unanswerable]
    eval_records = ans_records + unans_records

    ans_hits = []
    ans_non_refusal = []
    ans_citations = []
    unans_refusals = []
    gen_latencies = []
    sample_logs = []

    for rec in tqdm(eval_records, desc=f"Evaluating RAG ({args.backend})"):
        query = rec["query"]
        results = retriever.retrieve(
            query,
            top_k=args.top_k,
            use_rerank=not args.no_rerank,
            use_hybrid=not args.no_hybrid,
            candidate_k=20,
        )
        top_doc_ids = [r["doc_id"] for r in results]
        context = format_context(results)

        t0 = time.time()
        answer = generate(context, query)
        gen_latencies.append(time.time() - t0)

        refused = is_refusal(answer)
        cited = has_valid_citation(answer, len(top_doc_ids))

        if rec["answerable"]:
            hit = rec["relevant_doc_id"] in top_doc_ids
            ans_hits.append(int(hit))
            ans_non_refusal.append(int(not refused))
            ans_citations.append(int(cited))
        else:
            unans_refusals.append(int(refused))

        sample_logs.append({
            "query_id": rec.get("query_id"),
            "query": query,
            "answerable": rec["answerable"],
            "relevant_doc_id": rec.get("relevant_doc_id"),
            "retrieved_doc_ids": top_doc_ids,
            "refused": refused,
            "valid_citation": cited,
            "answer": answer,
        })

    metrics = {
        "backend": args.backend,
        "model": args.model if args.backend == "ollama" else "google/flan-t5-base",
        "hybrid": not args.no_hybrid,
        "reranked": not args.no_rerank,
        "num_answerable": len(ans_records),
        "num_unanswerable": len(unans_records),
        "context_recall_at_k": float(np.mean(ans_hits)) if ans_hits else 0.0,
        "answerable_response_rate": float(np.mean(ans_non_refusal)) if ans_non_refusal else 0.0,
        "valid_citation_rate": float(np.mean(ans_citations)) if ans_citations else 0.0,
        "unanswerable_refusal_accuracy": float(np.mean(unans_refusals)) if unans_refusals else 0.0,
        "avg_generation_latency_ms": float(np.mean(gen_latencies) * 1000) if gen_latencies else 0.0,
    }

    print("\n### End-to-End RAG Grounding & Refusal Results\n")
    print(f"- Backend: `{metrics['backend']}` (Hybrid: `{metrics['hybrid']}`, Re-ranking: `{metrics['reranked']}`)")
    print(f"- Context Recall@{args.top_k} (Answerable, n={metrics['num_answerable']}): {metrics['context_recall_at_k']:.4f}")
    print(f"- Answerable Non-Refusal Rate: {metrics['answerable_response_rate']:.4f}")
    print(f"- Valid Citation Rate: {metrics['valid_citation_rate']:.4f}")
    print(f"- Refusal Accuracy (Unanswerable, n={metrics['num_unanswerable']}): {metrics['unanswerable_refusal_accuracy']:.4f}")
    print(f"- Avg Generation Latency: {metrics['avg_generation_latency_ms']:.1f} ms")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "samples": sample_logs}, f, indent=2)


if __name__ == "__main__":
    main()
