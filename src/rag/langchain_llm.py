import os
from typing import Optional

from langchain_ollama import OllamaLLM


def get_llm(model: Optional[str] = None):
    model_name = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    return OllamaLLM(
        model=model_name,
        temperature=0.0,
    )
