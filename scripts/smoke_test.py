"""Smoke test: GA evolution then a 1-batch SSL training step."""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch

from ct_ssl.config import CFG
from ct_ssl.data import build_manifest, build_alignment, MultiViewTupleDataset
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    load_radimagenet_resnet50,
    load_dinov1_resnet50,
    build_merge_spec,
    MergedResNet,
    MultiViewSSLModule,
)
from ct_ssl.evolutionary import evolve
from ct_ssl.loss import multi_view_nt_xent, nt_xent_fused
from ct_ssl.runtime import force_cuda, gpu_diag, assert_cuda_or_die
from ct_ssl.utils import autocast


def main() -> int:
    device = force_cuda(device_index=0)
    assert_cuda_or_die()
    print("device:", device, "diag:", gpu_diag())

    # Data
    m = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
    am = build_alignment(m)
    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    ds = MultiViewTupleDataset(am, ct, cache_size=16, use_disk_cache=False, disk_cache_dir=CFG.cache_dir)
    print(f"Dataset: {len(ds)} tuples, views: {ds.views()}")

    # Models
    mA, sdA = load_radimagenet_resnet50(CFG.radimagenet_path, device=device)
    mB, sdB = load_dinov1_resnet50(CFG.dinov1_path, device=device)
    spec = build_merge_spec(sdA, sdB)
    print(f"MergeSpec: {spec.n_blocks()} blocks")
    merged = MergedResNet(spec, mA).to(device)

    # GA
    t0 = time.time()
    res = evolve(
        model=merged,
        dataset=ds,
        device=device,
        n_generations=4,
        population=6,
        sigma=0.15,
        elitism=1,
        calibration_tuples=4,
        seed=0,
    )
    print(f"GA done in {time.time() - t0:.1f}s. best_fitness = {res.best_fitness:.4f}")
    for h in res.history:
        print(f"  gen {h['gen']:02d}  best={h['best']:.4f}  mean={h['mean']:.4f}")

    # Save merged weights
    torch.save(merged.state_dict(), CFG.merged_backbone_path)
    print(f"Saved merged backbone to {CFG.merged_backbone_path}")

    # SSL forward
    ssl = MultiViewSSLModule(
        merged,
        views=ds.views(),
        hidden_dim=CFG.ssl_hidden_dim,
        proj_dim=CFG.ssl_proj_dim,
    ).to(device)
    optim = torch.optim.AdamW(
        [p for p in ssl.parameters() if p.requires_grad],
        lr=CFG.ssl_lr,
        weight_decay=CFG.ssl_weight_decay,
    )
    from torch.utils.data import DataLoader
    from ct_ssl.data.dataset import tuple_collate
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0, collate_fn=tuple_collate)
    ssl.train()
    losses = []
    for i, batch in enumerate(loader):
        if i >= 4: break
        x = batch.to(device)
        with autocast(enabled=torch.cuda.is_available()):
            out = ssl(x)
            loss = multi_view_nt_xent(out["proj"], tau=CFG.ssl_temperature)
            loss = loss + 0.5 * nt_xent_fused(out["fused_proj"], out["refined_proj"], tau=CFG.ssl_temperature)
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())
    print(f"SSL losses across 4 mini-batches: {[round(l, 4) for l in losses]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
