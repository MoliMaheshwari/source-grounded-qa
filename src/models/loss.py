import torch
import torch.nn.functional as F

def contrastive_loss(query_emb, pos_emb, neg_emb, temperature=0.05):
    """
    InfoNCE-style contrastive loss.
    """
    pos_sim = torch.sum(query_emb * pos_emb, dim=1)
    neg_sim = torch.sum(query_emb * neg_emb, dim=1)

    logits = torch.stack([pos_sim, neg_sim], dim=1) / temperature
    labels = torch.zeros(len(query_emb), dtype=torch.long, device=query_emb.device)

    return F.cross_entropy(logits, labels)
