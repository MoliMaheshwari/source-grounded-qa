import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag.langchain_rag import build_langchain_rag
from src.rag.prompt import format_context
from src.retrieval.neural_retriever import NeuralRetriever

PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_ROOT / "indexes"
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer from the corpus.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of context documents to use.")
    use_hybrid: bool = Field(default=True, description="Enable BM25 + FAISS Reciprocal Rank Fusion.")
    use_rerank: bool = Field(default=True, description="Enable Cross-Encoder re-ranking.")


class SourceDoc(BaseModel):
    rank: int
    doc_id: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]
    latency_ms: float
    model: str


@lru_cache(maxsize=1)
def get_resources():
    retriever = NeuralRetriever(
        index_path=INDEX_DIR / "hnsw.index",
        doc_ids_path=INDEX_DIR / "doc_ids.json",
        corpus_path=CORPUS_PATH,
        bi_encoder_path=MODEL_PATH,
        enable_hybrid=True,
    )
    rag_chain = build_langchain_rag()
    return retriever, rag_chain


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_resources()
    yield


app = FastAPI(
    title="Source-Grounded QA API",
    description="Hybrid BM25 + FAISS retrieval, Cross-Encoder re-ranking, and grounded generation.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    retriever, _ = get_resources()
    return {
        "status": "ok",
        "index_size": retriever.index.ntotal,
        "model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    t0 = time.perf_counter()
    retriever, rag_chain = get_resources()

    results = retriever.retrieve(
        payload.question,
        top_k=payload.top_k,
        use_rerank=payload.use_rerank,
        use_hybrid=payload.use_hybrid,
        candidate_k=20,
    )
    context = format_context(results)

    try:
        answer = rag_chain.invoke({"context": context, "question": payload.question})
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LLM backend failed: {exc}",
        ) from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return AskResponse(
        answer=answer,
        sources=[SourceDoc(**r) for r in results],
        latency_ms=round(latency_ms, 2),
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    )
