import json
import subprocess
from pathlib import Path

import streamlit as st
import faiss
from sentence_transformers import SentenceTransformer

from src.rag.prompt import RAG_PROMPT
from src.rag.langchain_rag import build_langchain_rag




if "user_index" not in st.session_state:
    st.session_state.user_index = None

if "user_chunks" not in st.session_state:
    st.session_state.user_chunks = None


PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_DIR = PROJECT_ROOT / "indexes"
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
MODEL_PATH = PROJECT_ROOT / "models" / "dual_encoder"



@st.cache_resource
def load_encoder_and_rag():
    encoder = SentenceTransformer(str(MODEL_PATH))
    rag_chain = build_langchain_rag()
    return encoder, rag_chain


@st.cache_resource
def load_wiki_resources():
    index = faiss.read_index(str(INDEX_DIR / "hnsw.index"))

    with open(INDEX_DIR / "doc_ids.json", "r") as f:
        doc_ids = json.load(f)

    corpus = {}
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            corpus[record["doc_id"]] = record["text"]

    return index, doc_ids, corpus



def query_ollama(prompt: str):
    process = subprocess.Popen(
        ["ollama", "run", "llama3"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )
    output, _ = process.communicate(prompt)
    return output.strip()



def read_uploaded_file(uploaded_file):
    if uploaded_file.type == "application/pdf":
        from pypdf import PdfReader
        reader = PdfReader(uploaded_file)
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    else:
        return uploaded_file.read().decode("utf-8", errors="ignore")



def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap

    return chunks



st.set_page_config(
    page_title="Source-Grounded Question Answering",
    page_icon="🔎",
    layout="centered"
)

st.title("🔎 Source-Grounded Question Answering")

st.markdown(
    """
An end-to-end **Retrieval-Augmented Generation (RAG)** system that combines  
neural retrieval, FAISS indexing, and **grounded answer generation**.

- Answers are generated **only from retrieved sources**
- The system **refuses** to answer when information is missing
- Fully local, free, and reproducible
"""
)

encoder, rag_chain = load_encoder_and_rag()


st.markdown("## 🌍 Ask Questions Over Wikipedia Corpus")

rag_mode = st.radio(
    "RAG Orchestration Mode",
    options=["LangChain", "Custom (Manual)"],
    index=0,
    help="Both modes use the same retriever and Ollama LLM. LangChain is used only for orchestration."
)

query = st.text_input("Enter your question:")

if query:
    with st.spinner("Retrieving documents and generating answer..."):
        index, doc_ids, corpus = load_wiki_resources()

        q_emb = encoder.encode([query], convert_to_numpy=True)
        _, indices = index.search(q_emb, 5)

        context_blocks = []
        for rank, idx in enumerate(indices[0], start=1):
            doc_id = doc_ids[idx]
            context_blocks.append(
                f"[Document {rank}]\n{corpus[doc_id]}"
            )

        context = "\n\n".join(context_blocks)

        if rag_mode == "Custom (Manual)":
            prompt = RAG_PROMPT.format(
                context=context,
                question=query
            )
            answer = query_ollama(prompt)
        else:
            answer = rag_chain.invoke({
                "context": context,
                "question": query
            })

    st.subheader("Answer")
    st.write(answer)

    with st.expander("📚 Retrieved Context"):
        for i, block in enumerate(context_blocks, start=1):
            st.markdown(f"**Document {i}**")
            st.write(block.replace(f"[Document {i}]", "").strip())


# ============================================================
# USER-UPLOADED RAG (OPTIONAL DEMO MODE)
# ============================================================
# st.markdown("## 📄 Optional Demo: Ask Questions Over Your Own Document")

# st.caption(
#     "This mode builds a temporary FAISS index over your uploaded document. "
#     "It is intended for demonstration only and is not part of the evaluated system."
# )

# uploaded_file = st.file_uploader(
#     "Upload a text or PDF file",
#     type=["txt", "md", "pdf"]
# )

# # ----------------------------
# # Build index ONCE per upload
# # ----------------------------
# if uploaded_file and st.session_state.user_index is None:
#     raw_text = read_uploaded_file(uploaded_file)

#     if not raw_text.strip():
#         st.error("Could not extract text from the uploaded document.")
#     else:
#         chunks = chunk_text(raw_text)

#         if len(chunks) == 0:
#             st.error("Document is too short to index.")
#         else:
#             st.session_state.user_chunks = chunks

#             embeddings = encoder.encode(chunks, convert_to_numpy=True)
#             faiss.normalize_L2(embeddings)

#             dim = embeddings.shape[1]
#             index = faiss.IndexFlatIP(dim)
#             index.add(embeddings)

#             st.session_state.user_index = index

#             st.success(f"Indexed {len(chunks)} chunks from uploaded document.")

# # ----------------------------
# # Ask question
# # ----------------------------
# if st.session_state.user_index is not None:
#     user_query = st.text_input("Ask a question about the uploaded document:")

#     if user_query:
#         with st.spinner("Generating answer from uploaded document..."):
#             q_emb = encoder.encode([user_query], convert_to_numpy=True)
#             faiss.normalize_L2(q_emb)

#             _, indices = st.session_state.user_index.search(q_emb, 5)

#             context_chunks = [
#                 f"[Chunk {i+1}]\n{st.session_state.user_chunks[idx]}"
#                 for i, idx in enumerate(indices[0])
#             ]

#             context = "\n\n".join(context_chunks)

#             answer = rag_chain.invoke({
#                 "context": context,
#                 "question": user_query
#             })

#         st.subheader("Answer (from uploaded document)")
#         st.write(answer)
