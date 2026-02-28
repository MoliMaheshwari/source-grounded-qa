import re

MIN_LENGTH = 100  

def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def is_valid_paragraph(text: str) -> bool:
    if len(text) < MIN_LENGTH:
        return False
    if text.count(" ") < 20:
        return False
    return True
