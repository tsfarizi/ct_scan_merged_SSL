from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.dataset import MultiViewTupleDataset, tuple_collate
from ..models.merger import MergedResNet
from ..utils import autocast


def _to_device(batch: torch.Tensor, device: str) -> torch.Tensor:
    return batch.to(device, non_blocking=True)


@torch.no_grad()
def _embed_tuples(model: MergedResNet, loader: DataLoader, device: str) -> torch.Tensor:
    out = []
    model.eval()
    for batch in loader:
        views = _to_device(batch, device)
        with autocast(enabled=torch.cuda.is_available()):
            feats = model(views.reshape(-1, *views.shape[2:]))
        feats = feats.reshape(views.size(0), views.size(1), -1)
        out.append(feats.float().cpu())
    return torch.cat(out, dim=0)


def compute_fitness(
    model: MergedResNet,
    dataset: MultiViewTupleDataset,
    device: str,
    n_tuples: int = 8,
    batch_size: int = 4,
) -> float:
    n = min(n_tuples, len(dataset))
    sub = torch.utils.data.Subset(dataset, list(range(n)))
    loader = DataLoader(
        sub, batch_size=min(batch_size, n), shuffle=False,
        num_workers=0, collate_fn=tuple_collate,
    )
    feats = _embed_tuples(model, loader, device)
    feats = feats.to(device, non_blocking=True)

    view_mean = feats.mean(dim=1, keepdim=True)
    view_var = ((feats - view_mean) ** 2).sum(dim=-1).mean()
    term_align = -float(view_var.item())

    z = F.normalize(feats, dim=-1)
    zm = F.normalize(view_mean, dim=-1)
    cos = (z * zm).sum(dim=-1).mean()
    term_cos = float(cos.item())

    N, V, D = feats.shape
    flat = feats.reshape(N * V, D)
    flat_n = F.normalize(flat, dim=-1)
    sim = flat_n @ flat_n.t()
    pos_mask = torch.zeros(N * V, N * V, dtype=torch.bool, device=device)
    for n_idx in range(N):
        idxs = torch.arange(n_idx * V, n_idx * V + V, device=device)
        for i in idxs:
            for j in idxs:
                if i != j:
                    pos_mask[i, j] = True
    pos_mask.fill_diagonal_(False)
    pos_sim = sim[pos_mask].mean()
    neg_mask = torch.ones(N * V, N * V, dtype=torch.bool, device=device)
    for n_idx in range(N):
        idxs = torch.arange(n_idx * V, n_idx * V + V, device=device)
        neg_mask[idxs[:, None], idxs[None, :]] = False
    neg_sim_mean = sim[neg_mask].mean()
    term_silhouette = float((pos_sim - neg_sim_mean).item())

    del feats, view_mean, z, zm, flat, flat_n, sim, pos_mask, neg_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    a, b, c = 1.0, 1.0, 1.0
    return a * term_align + b * term_cos + c * term_silhouette
