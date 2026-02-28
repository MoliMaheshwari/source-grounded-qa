import re

def tokenize(text: str):
    """
    Simple whitespace + punctuation tokenizer.
    BM25 does NOT need fancy tokenization.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()
