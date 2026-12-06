import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

class DualEncoder(nn.Module):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        super().__init__()
        self.model = SentenceTransformer(model_name)

    def forward(self, texts):
        """
        Forward pass used during training.
        Keeps gradient flow.
        """
        features = self.model.tokenize(texts)
        features = {k: v.to(self.model.device) for k, v in features.items()}
        outputs = self.model(features)
        embeddings = outputs["sentence_embedding"]
        embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings

    def encode(self, texts):
        """
        Inference-only helper (no gradients).
        """
        return self.model.encode(
            texts,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
