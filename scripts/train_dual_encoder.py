from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.training_dataset import ContrastiveRetrievalDataset
from src.models.dual_encoder import DualEncoder
from src.models.loss import contrastive_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
HARD_NEG_PATH = PROJECT_ROOT / "data" / "processed" / "hard_negatives.jsonl"
MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "dual_encoder"

BATCH_SIZE = 16
EPOCHS = 2
LR = 2e-5

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = ContrastiveRetrievalDataset(
        str(HARD_NEG_PATH),
        str(CORPUS_PATH)
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = DualEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            queries = batch["query"]
            positives = batch["positive"]
            negatives = batch["negative"]

            q_emb = model(queries)
            p_emb = model(positives)
            n_emb = model(negatives)

            loss = contrastive_loss(q_emb, p_emb, n_emb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")

    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.model.save(str(MODEL_SAVE_PATH))

if __name__ == "__main__":
    main()
