import torch
import torch.nn as nn
import torch.nn.functional as F


class SASRecRealLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        query_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor,
        **batch
    ):
        pos_logits = (query_embeddings * positive_embeddings).sum(dim=-1)
        neg_logits = (query_embeddings * negative_embeddings).sum(dim=-1)

        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))

        return {"loss": (pos_loss + neg_loss) * 0.5}
