import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from langchain_core.runnables import RunnableLambda

from scripts.evaluate_rag import has_valid_citation, is_refusal
from src.data.preprocess import clean_text, is_valid_paragraph
from src.evaluation.metrics import mean_reciprocal_rank, recall_at_k
from src.rag import langchain_rag
from src.rag.prompt import format_context
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.neural_retriever import NeuralRetriever, reciprocal_rank_fusion
from src.retrieval.tokenization import tokenize

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class _FakeIndex:
    def __init__(self, ntotal, indices, scores):
        self.ntotal = ntotal
        self._indices = np.array([indices], dtype=np.int64)
        self._scores = np.array([scores], dtype=np.float32)

    def search(self, query_emb, k):
        return self._scores[:, :k], self._indices[:, :k]


class _FakeBiEncoder:
    def encode(self, texts, convert_to_numpy=True):
        return np.ones((len(texts), 4), dtype=np.float32)


class _FakeCrossEncoder:
    def predict(self, pairs, batch_size=20):
        return np.array([10.0 if "Turing" in doc else 1.0 for _, doc in pairs])


class CoreTests(unittest.TestCase):
    def test_metrics(self):
        results = [{"doc_id": 10}, {"doc_id": 20}, {"doc_id": 30}]
        self.assertEqual(recall_at_k(results, 20, 1), 0)
        self.assertEqual(recall_at_k(results, 20, 2), 1)
        self.assertAlmostEqual(mean_reciprocal_rank(results, 20), 0.5)
        self.assertAlmostEqual(mean_reciprocal_rank(results, 99), 0.0)

    def test_tokenize_and_bm25(self):
        self.assertEqual(tokenize("Hello, World! 2026."), ["hello", "world", "2026"])
        docs = [
            {"doc_id": 0, "text": "Alan Turing pioneered theoretical computer science."},
            {"doc_id": 1, "text": "Photosynthesis converts sunlight into chemical energy."},
        ]
        retriever = BM25Retriever(docs)
        res = retriever.search("Alan Turing computer", top_k=2)
        self.assertEqual(res[0]["doc_id"], 0)

    def test_preprocess(self):
        self.assertEqual(clean_text("  hello   world\n "), "hello world")
        short = "Too short."
        long_valid = " ".join(["word"] * 25)
        self.assertFalse(is_valid_paragraph(short))
        self.assertTrue(is_valid_paragraph(long_valid))

    def test_format_context_and_langchain_rag(self):
        ctx = format_context([
            {"rank": 1, "doc_id": 5, "text": "Doc five text.", "score": 0.9},
            {"rank": 2, "doc_id": 9, "text": "Doc nine text.", "score": 0.8},
        ])
        self.assertIn("[Document 1]\nDoc five text.", ctx)
        self.assertIn("[Document 2]\nDoc nine text.", ctx)

        with patch.object(langchain_rag, "get_llm", return_value=RunnableLambda(lambda p: p.text)):
            chain = langchain_rag.build_langchain_rag()
            rendered = chain.invoke({"context": ctx, "question": "What is doc 5?"})

        ctx_section = rendered.split("Context:")[1].split("Question:")[0]
        q_section = rendered.split("Question:")[1].split("Answer:")[0]
        self.assertIn("Doc five text.", ctx_section)
        self.assertNotIn("What is doc 5?", ctx_section)
        self.assertIn("What is doc 5?", q_section)

    def test_refusal_and_citation_checks(self):
        self.assertTrue(is_refusal("I don't have enough information to answer this question."))
        self.assertFalse(is_refusal("Alan Turing was a mathematician [Document 1]."))
        self.assertTrue(has_valid_citation("According to [Document 2], ...", num_docs=5))
        self.assertFalse(has_valid_citation("According to [Document 8], ...", num_docs=5))
        self.assertFalse(has_valid_citation("No citations here.", num_docs=5))

    def test_reciprocal_rank_fusion(self):
        bm25 = [{"doc_id": 1}, {"doc_id": 2}]
        dense = [{"doc_id": 2}, {"doc_id": 3}]
        fused = reciprocal_rank_fusion(bm25, dense, k=60, top_n=3)
        self.assertEqual(fused[0]["doc_id"], 2)

    def test_neural_retriever_hybrid_and_rerank(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            doc_ids_path = tmp / "doc_ids.json"
            corpus_path = tmp / "documents.jsonl"
            doc_ids_path.write_text(json.dumps([100, 101, 102, 103]), encoding="utf-8")
            corpus_path.write_text(
                "\n".join([
                    json.dumps({"doc_id": 100, "text": "Unrelated passage about oceans and marine life."}),
                    json.dumps({"doc_id": 101, "text": "Alan Turing worked at Bletchley Park."}),
                    json.dumps({"doc_id": 102, "text": "Botany studies plants, fungi, and algae."}),
                    json.dumps({"doc_id": 103, "text": "Astronomy investigates stars and galaxies."}),
                ]),
                encoding="utf-8",
            )

            # Dense puts doc 100 above 101; BM25 puts doc 101 at rank 1 (100 at rank 2, tied scores after)
            fake_index = _FakeIndex(ntotal=4, indices=[0, 1, 2, -1], scores=[0.9, 0.5, 0.2, -1.0])
            with (
                patch("src.retrieval.neural_retriever.faiss.read_index", return_value=fake_index),
                patch("src.retrieval.neural_retriever.SentenceTransformer", return_value=_FakeBiEncoder()),
                patch("src.retrieval.neural_retriever.CrossEncoder", return_value=_FakeCrossEncoder()),
            ):
                retriever = NeuralRetriever(
                    index_path=tmp / "hnsw.index",
                    doc_ids_path=doc_ids_path,
                    corpus_path=corpus_path,
                    bi_encoder_path=tmp / "dual_encoder",
                    enable_hybrid=True,
                )
                dense_only = retriever.retrieve("Who was Alan Turing?", top_k=4, use_rerank=False, use_hybrid=False)
                self.assertEqual([r["doc_id"] for r in dense_only], [100, 101, 102])

                hybrid_only = retriever.retrieve("Alan Turing", top_k=3, use_rerank=False, use_hybrid=True)
                # Doc 101 is rank 1 in BM25 + rank 2 in dense -> ties with 100 on RRF; verify 101 is surfaced in top-2
                self.assertIn(101, [r["doc_id"] for r in hybrid_only[:2]])

                with_rerank = retriever.retrieve("Who was Alan Turing?", top_k=2, use_rerank=True, use_hybrid=True)
                self.assertEqual(with_rerank[0]["doc_id"], 101)
                self.assertEqual(with_rerank[0]["rank"], 1)

    @unittest.skipUnless(HAS_FASTAPI, "fastapi is not installed")
    def test_api_endpoints(self):
        from fastapi.testclient import TestClient
        import api

        class _StubRetriever:
            index = type("Idx", (), {"ntotal": 20000})()

            def retrieve(self, query, top_k=5, use_rerank=True, use_hybrid=True, candidate_k=20):
                return [
                    {"rank": 1, "doc_id": 42, "score": 0.95, "text": "Alan Turing was a mathematician."}
                ]

        class _StubChain:
            def invoke(self, inputs):
                return "Alan Turing was a mathematician [Document 1]."

        with patch.object(api, "get_resources", return_value=(_StubRetriever(), _StubChain())):
            client = TestClient(api.app)
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json()["index_size"], 20000)

            ask_resp = client.post("/ask", json={"question": "Who was Alan Turing?"})
            self.assertEqual(ask_resp.status_code, 200)
            body = ask_resp.json()
            self.assertIn("[Document 1]", body["answer"])
            self.assertEqual(len(body["sources"]), 1)
            self.assertEqual(body["sources"][0]["doc_id"], 42)

        class _FailingChain:
            def invoke(self, inputs):
                raise RuntimeError("Ollama offline")

        with patch.object(api, "get_resources", return_value=(_StubRetriever(), _FailingChain())):
            client = TestClient(api.app)
            err_resp = client.post("/ask", json={"question": "Who was Alan Turing?"})
            self.assertEqual(err_resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()
