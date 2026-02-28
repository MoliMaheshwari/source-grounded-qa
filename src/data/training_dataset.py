import json
import random
from torch.utils.data import Dataset

class ContrastiveRetrievalDataset(Dataset):
    def __init__(self, hard_negative_path, corpus_path):
        self.samples = []
        self.doc_lookup = {}

        # Load corpus for doc_id → text mapping
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                self.doc_lookup[record["doc_id"]] = record["text"]

        # Load hard negatives
        with open(hard_negative_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                self.samples.append(record)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        query = item["query"]
        positive_text = self.doc_lookup[item["positive_doc_id"]]
        negative_text = self.doc_lookup[item["negative_doc_id"]]

        return {
            "query": query,
            "positive": positive_text,
            "negative": negative_text
        }
