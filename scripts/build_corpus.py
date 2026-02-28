import json
from tqdm import tqdm
from src.data.load_wikipedia import load_wikipedia
from src.data.preprocess import clean_text, is_valid_paragraph

OUTPUT_PATH = "data/processed/documents.jsonl"
MAX_DOCS = 20000

def main():
    dataset = load_wikipedia()
    count = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in tqdm(dataset):
            paragraphs = item["text"].split("\n")
            for para in paragraphs:
                para = clean_text(para)
                if not is_valid_paragraph(para):
                    continue

                doc = {
                    "doc_id": count,
                    "text": para
                }
                f.write(json.dumps(doc) + "\n")
                count += 1

                if count >= MAX_DOCS:
                    return

if __name__ == "__main__":
    main()
