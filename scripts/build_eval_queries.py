import argparse
import json
import random
from pathlib import Path

from src.data.load_corpus import load_corpus

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
HARD_NEG_PATH = PROJECT_ROOT / "data" / "processed" / "hard_negatives.jsonl"
TRAIN_QUERY_PATH = PROJECT_ROOT / "data" / "processed" / "queries.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "eval" / "eval_queries.jsonl"

UNANSWERABLE_QUERIES = [
    "What is the official currency of the Martian Federation?",
    "In what year did the Lunar Parliament pass the Low-Gravity Commerce Act?",
    "Who won the 2094 Nobel Prize in Quantum Gastronomy?",
    "What is the maximum speed limit on the Trans-Atlantic Hyperloop opened in 2041?",
    "Which programming language was created by Zephyrus Vance at CERN in 2038?",
    "What is the capital city of the fictional nation of Valdoria?",
    "How many moons orbit the exoplanet Kepler-9999z?",
    "Who served as the first Prime Minister of Antarctica?",
    "What is the boiling point of liquid unobtanium at sea level?",
    "Which treaty ended the First Orbital Solar War?",
    "What is the atomic number of the synthetic element Neptunium-Alpha-9?",
    "Who composed the symphony Echoes of Europa for the 2050 Olympics?",
    "What is the population of New Atlantis in the Mariana Trench?",
    "Which airline operates the daily supersonic shuttle between Tokyo and Mars Base One?",
    "In what city is the headquarters of the Global Teleportation Authority located?",
    "Who invented the handheld cold-fusion espresso machine in 2034?",
    "What is the official language of the Underwater Republic of Lemuria?",
    "How tall is the Skyscraper of Babylon completed in 2045?",
    "Which university awarded the first doctorate in Telepathic Linguistics?",
    "What is the primary export of the Asteroid Belt Mining Guild?",
    "Who authored the 2048 constitutional amendment on android voting rights?",
    "What is the standard voltage of household plasma outlets in New Geneva?",
    "Which museum houses the original blueprint of the Warp Drive Prototype Mk-IV?",
    "How many teams compete in the Interplanetary Zero-G Cricket League?",
    "What is the average annual rainfall in the Sahara Glass Dome?",
    "Who directed the 2039 documentary Inside the Core of Jupiter?",
    "Which enzyme is responsible for photosynthesis in silicon-based Martian moss?",
    "What is the minimum age to pilot a commercial fusion airship in Canada?",
    "In what year did the Pacific Floating City declare independence?",
    "What is the mascot of the University of Titan on Saturn's largest moon?",
]


def load_excluded_doc_ids() -> set:
    excluded = set()
    if HARD_NEG_PATH.exists():
        with open(HARD_NEG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                excluded.add(rec["positive_doc_id"])
                excluded.add(rec["negative_doc_id"])
    if TRAIN_QUERY_PATH.exists():
        with open(TRAIN_QUERY_PATH, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                excluded.add(rec["relevant_doc_id"])
    return excluded


def generate_questions_flan_t5(texts: list[str], batch_size: int = 8) -> list[str]:
    from tqdm import tqdm
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    prompts = [
        f"Write a specific factual question that can be answered by this paragraph: {t}"
        for t in texts
    ]

    questions = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating questions"):
        batch = prompts[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        outputs = model.generate(**inputs, max_new_tokens=36)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        questions.extend(q.strip() for q in decoded)
    return questions


def is_clean_question(question: str, doc_text: str) -> bool:
    if not question.endswith("?") or len(question.split()) < 5:
        return False
    # Reject trivial verbatim copies of the document
    if question.rstrip("?").lower() in doc_text.lower():
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Build a held-out, non-verbatim evaluation set disjoint from training data."
    )
    parser.add_argument("--num-answerable", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    documents = load_corpus(str(CORPUS_PATH))
    excluded_ids = load_excluded_doc_ids()

    candidates = [
        d for d in documents
        if d["doc_id"] not in excluded_ids and len(d["text"]) >= 250
    ]

    rng = random.Random(args.seed)
    # Oversample slightly to allow filtering out low-quality generations
    sample_size = min(len(candidates), int(args.num_answerable * 1.5) + 10)
    sampled = rng.sample(candidates, sample_size)

    print(f"Generating questions for {len(sampled)} held-out paragraphs...")
    questions = generate_questions_flan_t5([d["text"] for d in sampled])

    records = []
    seen_questions = set()
    for doc, q in zip(sampled, questions):
        if len(records) >= args.num_answerable:
            break
        q_norm = q.lower()
        if q_norm in seen_questions or not is_clean_question(q, doc["text"]):
            continue
        seen_questions.add(q_norm)
        records.append({
            "query_id": f"ans_{len(records)}",
            "query": q,
            "relevant_doc_id": doc["doc_id"],
            "answerable": True,
        })

    for idx, q in enumerate(UNANSWERABLE_QUERIES):
        records.append({
            "query_id": f"unans_{idx}",
            "query": q,
            "relevant_doc_id": None,
            "answerable": False,
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    ans_count = sum(1 for r in records if r["answerable"])
    unans_count = sum(1 for r in records if not r["answerable"])
    print(f"Saved {ans_count} answerable and {unans_count} unanswerable queries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
