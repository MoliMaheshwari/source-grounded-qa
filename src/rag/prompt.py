RAG_PROMPT = """
You are a question-answering system.

Answer the question using ONLY the information provided in the context below.
If the answer is not contained in the context, say:
"I don't have enough information to answer this question."

Rules:
- Do NOT use outside knowledge
- Do NOT make assumptions
- Cite the document numbers you used
- Keep the answer concise and factual

Context:
{context}

Question:
{question}

Answer:
"""


def format_context(results: list[dict]) -> str:
    """Format retrieved document dicts into numbered [Document N] context blocks."""
    return "\n\n".join(
        f"[Document {r['rank']}]\n{r['text']}" for r in results
    )
