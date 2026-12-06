import os
import subprocess
from typing import Optional


def query_ollama(prompt: str, model: Optional[str] = None) -> str:
    """Invoke a local Ollama model via CLI and return its text output."""
    model_name = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    try:
        result = subprocess.run(
            ["ollama", "run", model_name],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Ollama CLI was not found on PATH. Install Ollama or ensure it is running."
        ) from exc

    if result.returncode != 0:
        err = (result.stderr or "").strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"Ollama invocation failed: {err}")

    return result.stdout.strip()
