import torch

from src.metrics.base_metric import BaseMetric


class HitRateAtK(BaseMetric):
    def __init__(self, k: int, name: str = None, *args, **kwargs):
        super().__init__(name=name or f"hitrate@{k}", *args, **kwargs)
        self.k = k

    def __call__(self, all_scores: torch.Tensor, positive_scores: torch.Tensor, **kwargs):
        pos = positive_scores.unsqueeze(-1)
        cnt = (all_scores > pos).sum(dim=1)
        hits = (cnt < self.k).float()
        return hits.mean().item()


class DCGAtK(BaseMetric):
    def __init__(self, k: int, name: str = None, *args, **kwargs):
        super().__init__(name=name or f"dcg@{k}", *args, **kwargs)
        self.k = k

    def __call__(self, all_scores: torch.Tensor, positive_scores: torch.Tensor, **kwargs):
        pos = positive_scores.unsqueeze(-1)
        cnt = (all_scores > pos).sum(dim=1)
        dcg = torch.zeros_like(cnt, dtype=torch.float32)
        hits = cnt < self.k
        ranks = cnt[hits]
        dcg[hits] = 1.0 / torch.log2(ranks.float() + 2.0)
        return dcg.mean().item()
