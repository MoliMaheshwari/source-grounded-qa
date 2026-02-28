from langchain_core.runnables import RunnablePassthrough
from src.rag.langchain_prompt import RAG_PROMPT
from src.rag.langchain_llm import get_llm

def build_langchain_rag():
    llm = get_llm()

    chain = (
        {
            "context": RunnablePassthrough(),
            "question": RunnablePassthrough()
        }
        | RAG_PROMPT
        | llm
    )

    return chain
