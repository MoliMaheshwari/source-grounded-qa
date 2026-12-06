import json

def load_corpus(path: str):
    """
    Loads documents from a JSONL corpus.
    Returns:
        documents: list of dicts with keys ['doc_id', 'text']
    """
    documents = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            documents.append(json.loads(line))
    return documents


def load_corpus_map(path: str) -> dict:
    """
    Loads documents from a JSONL corpus into a {doc_id: text} mapping.
    """
    return {doc["doc_id"]: doc["text"] for doc in load_corpus(path)}
