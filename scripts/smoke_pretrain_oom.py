"""Regression test: 45 epochs of Phase-1 axial pretraining must not OOM.

Mirrors the production settings used in the notebook for the axial
expert (smallest data slice, 380 slices) but with enough epochs to
exercise the same code path that crashed at epoch 40 in the user's
session.  Uses the same RadiologyAugConfig + SimCLRProjection +
AdamW + LinearWarmup+CosineAnnealing + GradAccum pipeline.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch

from ct_ssl.config import CFG
from ct_ssl.data import (
    ExpertSimCLRDataset,
    RadiologyAugConfig,
    list_pngs_in_dirs,
)
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    ResNet50Features,
    SimCLRProjection,
    load_radimagenet_resnet50,
)
from ct_ssl.runtime import force_cuda, gpu_diag
from ct_ssl.training import PretrainConfig, pretrain_expert


def main() -> int:
    device = force_cuda(0)
    print("device:", device, "diag:", gpu_diag())

    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    subs = [
        "data/Axial/Aksial Bawah Kepala",
        "data/Axial/Aksial Atas Kepala",
        "data/Axial/Aksial Wajah",
        "data/Axial/Aksial Tengah Kepala",
    ]
    paths = list_pngs_in_dirs(CFG.data_root, subs)
    print(f"axial slices: {len(paths)}")
    aug = RadiologyAugConfig()
    ds = ExpertSimCLRDataset(
        paths, ct, aug, cache_size=64,
        use_disk_cache=True, disk_cache_dir=CFG.cache_dir / "expert_axial",
    )

    tpl, sd = load_radimagenet_resnet50(CFG.radimagenet_path, device=device)
    bb = ResNet50Features().to(device)
    bb.backbone.load_state_dict(sd, strict=False)
    bb = bb.to(device)
    proj = SimCLRProjection(in_dim=2048, hidden_dim=2048, out_dim=128).to(device)

    cfg_t = PretrainConfig(
        epochs=45,           # > 40, matches the user's failure point
        batch_size=4,
        accumulate_steps=8,  # effective batch 32
        lr=3e-4,
        warmup_epochs=5,
        log_every=5,
    )
    print(f"config: {cfg_t}")
    t0 = time.time()
    res = pretrain_expert(bb, proj, ds, cfg_t, device=device)
    elapsed = time.time() - t0
    print()
    print(f"=== completed 45 epochs in {elapsed:.1f}s ===")
    print(f"best_loss = {res.best_loss:.4f}")
    print(f"final loss = {res.loss_history[-1]:.4f}")
    print(f"loss curve (every 5th): "
          f"{[round(res.loss_history[i], 4) for i in range(0, len(res.loss_history), 5)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
