from __future__ import annotations

from itertools import combinations

import torch
import torch.nn.functional as F


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.t() / tau
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))
    targets = torch.cat(
        [torch.arange(B, 2 * B, device=z.device), torch.arange(0, B, device=z.device)]
    )
    return F.cross_entropy(sim, targets)


def multi_view_nt_xent(
    proj_per_view: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    B, V, D = proj_per_view.shape
    losses = []
    for i, j in combinations(range(V), 2):
        losses.append(nt_xent(proj_per_view[:, i], proj_per_view[:, j], tau=tau))
    return torch.stack(losses).mean()


def nt_xent_fused(
    fused_proj: torch.Tensor,
    per_view_proj: torch.Tensor,
    tau: float = 0.1,
) -> torch.Tensor:
    B, V, D = per_view_proj.shape
    losses = [nt_xent(fused_proj, per_view_proj[:, v], tau=tau) for v in range(V)]
    return torch.stack(losses).mean()
