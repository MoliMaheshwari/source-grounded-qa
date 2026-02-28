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
