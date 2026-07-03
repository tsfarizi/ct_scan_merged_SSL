"""Generic supervised/contrastive pretraining loop with:

  * Gradient accumulation (effective batch ≥ 64 even on 8GB VRAM)
  * LinearWarmup + CosineAnnealing LR schedule
  * AMP fp16
  * Live progress callback for Marimo / tqdm

Designed for Phase 1 — pretraining a single expert (RadImageNet or
DINOv1 initialised) on a single-view SimCLR-style task.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from ..data.expert_dataset import ExpertSimCLRDataset, expert_collate
from ..utils import autocast, free_cache


# --------------------------------------------------------------------- #
# Config                                                                 #
# --------------------------------------------------------------------- #


@dataclass
class PretrainConfig:
    epochs: int = 20
    batch_size: int = 4
    accumulate_steps: int = 8
    """Number of micro-batches per optimizer.step().  Effective batch =
    batch_size * accumulate_steps."""

    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5

    temperature: float = 0.1
    amp: bool = True
    log_every: int = 5


@dataclass
class PretrainResult:
    loss_history: List[float] = field(default_factory=list)
    lr_history: List[float] = field(default_factory=list)
    best_loss: float = float("inf")
    final_state: Optional[dict] = None


# --------------------------------------------------------------------- #
# NT-Xent (already in ct_ssl.loss, but we re-implement a 2-view version
# here to avoid pulling in the cross-view code)                         #
# --------------------------------------------------------------------- #


def _nt_xent_pair(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    """Standard 2-view NT-Xent.  Inputs are (B, D) and already L2-normed."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # (2B, D)
    sim = z @ z.t() / tau  # (2B, 2B)
    mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, float("-inf"))
    targets = torch.cat(
        [torch.arange(B, 2 * B, device=z.device), torch.arange(0, B, device=z.device)]
    )
    return F.cross_entropy(sim, targets)


# --------------------------------------------------------------------- #
# Main loop                                                              #
# --------------------------------------------------------------------- #


def pretrain_expert(
    backbone: nn.Module,
    projection: nn.Module,
    dataset: ExpertSimCLRDataset,
    cfg: PretrainConfig,
    device: str = "cuda",
    progress_cb: Optional[Callable[[dict], None]] = None,
) -> PretrainResult:
    """Pretrain ``backbone + projection`` on a single-view SimCLR task.

    Returns a :class:`PretrainResult` with the loss / lr history and the
    best state_dict (lowest loss).
    """
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=expert_collate,
        drop_last=True,
    )
    iters_per_epoch = max(1, len(loader) // cfg.accumulate_steps)
    total_iters = max(1, iters_per_epoch * cfg.epochs)
    warmup_iters = max(1, iters_per_epoch * cfg.warmup_epochs)

    params = list(backbone.parameters()) + list(projection.parameters())
    optim = AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    sched_warm = LinearLR(optim, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
    sched_cos = CosineAnnealingLR(
        optim, T_max=max(1, total_iters - warmup_iters), eta_min=cfg.lr * 1e-2
    )
    scheduler = SequentialLR(optim, [sched_warm, sched_cos], milestones=[warmup_iters])

    backbone.train()
    projection.train()
    result = PretrainResult()
    best_state = None

    micro_step = 0
    optim.zero_grad()
    for ep in range(cfg.epochs):
        ep_loss = 0.0
        ep_n = 0
        for batch in loader:
            # batch: (B, 2, 3, H, W)
            B = batch.size(0)
            x = batch.to(device, non_blocking=True)
            v1 = x[:, 0]
            v2 = x[:, 1]
            with autocast(enabled=cfg.amp and torch.cuda.is_available()):
                f1 = backbone(v1)
                f2 = backbone(v2)
                z1 = projection(f1)
                z2 = projection(f2)
                loss = _nt_xent_pair(z1, z2, tau=cfg.temperature) / cfg.accumulate_steps
            loss.backward()
            ep_loss += float(loss.item()) * cfg.accumulate_steps
            ep_n += 1
            micro_step += 1

            if micro_step % cfg.accumulate_steps == 0:
                # Gradient clip — extra safety on small batches.
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optim.step()
                scheduler.step()
                optim.zero_grad()

        avg = ep_loss / max(1, ep_n)
        result.loss_history.append(avg)
        result.lr_history.append(optim.param_groups[0]["lr"])
        if avg < result.best_loss:
            result.best_loss = avg
            best_state = {
                "backbone": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                "projection": {k: v.detach().cpu().clone() for k, v in projection.state_dict().items()},
            }
        free_cache()
        # Drop any CPU-side garbage left behind by the data-loader +
        # augmentation pipeline.  The default CPU allocator otherwise
        # fragments and OOMs around epoch 40 with a "DefaultCPUAllocator"
        # crash, even though VRAM is mostly idle.
        gc.collect()

        log = {"epoch": ep + 1, "loss": avg, "lr": optim.param_groups[0]["lr"]}
        if progress_cb is not None:
            try:
                progress_cb(log)
            except Exception:
                pass
        if (ep + 1) % cfg.log_every == 0 or ep == cfg.epochs - 1:
            print(f"  [pretrain] epoch {ep+1:>3}/{cfg.epochs}  loss={avg:.4f}  lr={log['lr']:.2e}")

    result.final_state = best_state
    return result
