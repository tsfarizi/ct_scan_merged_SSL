"""Fitness function for the evolutionary merger.

We measure how well the merged backbone produces *consistent* embeddings
across the three views of the same anatomical tuple.  Specifically:

    fitness =  a * (- mean_view_variance)
            + b * (mean_cosine_alignment)
            + c * (silhouette_proxy)

All three terms push the model to put the three views of the same
tuple close together in the embedding space.
"""

from __future__ import annotations

from typing import List, Optional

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
    """Run every tuple through the merged model and return (N, V, D) feats."""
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
    """Return a scalar fitness for the current λ setting (higher = better)."""
    # Subset for speed.
    n = min(n_tuples, len(dataset))
    sub = torch.utils.data.Subset(dataset, list(range(n)))
    loader = DataLoader(
        sub, batch_size=min(batch_size, n), shuffle=False,
        num_workers=0, collate_fn=tuple_collate,
    )
    feats = _embed_tuples(model, loader, device)  # (N, V, D) on CPU
    # Push to GPU for the metric computation so the host CPU stays idle.
    feats = feats.to(device, non_blocking=True)

    # Term 1: low view variance (3 views of same tuple should agree)
    view_mean = feats.mean(dim=1, keepdim=True)  # (N, 1, D)
    view_var = ((feats - view_mean) ** 2).sum(dim=-1).mean()  # mean squared L2
    term_align = -float(view_var.item())

    # Term 2: cosine alignment to view mean
    z = F.normalize(feats, dim=-1)
    zm = F.normalize(view_mean, dim=-1)
    cos = (z * zm).sum(dim=-1).mean()  # in [-1, 1]
    term_cos = float(cos.item())

    # Term 3: silhouette proxy: 3 views of the same tuple close, different tuples far
    N, V, D = feats.shape
    flat = feats.reshape(N * V, D)
    flat_n = F.normalize(flat, dim=-1)
    sim = flat_n @ flat_n.t()  # (NV, NV)
    # positives: same tuple (different view)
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

    # Free GPU memory immediately so the next generation's evaluation
    # doesn't fragment the allocator.
    del feats, view_mean, z, zm, flat, flat_n, sim, pos_mask, neg_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Weighted sum (all terms already scaled to similar magnitude)
    a, b, c = 1.0, 1.0, 1.0
    return a * term_align + b * term_cos + c * term_silhouette
