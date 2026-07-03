"""End-to-end smoke test for the tri-centric evaluator."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from ct_ssl.config import CFG
from ct_ssl.data import build_manifest, build_alignment, MultiViewTupleDataset
from ct_ssl.data.dataset import tuple_collate
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    load_radimagenet_resnet50,
    load_dinov1_resnet50,
    build_merge_spec,
    MergedResNet,
    MultiViewSSLModule,
)
from ct_ssl.evolutionary import evolve
from ct_ssl.eval import AnomalyScorer, HeatmapProjector, Retriever, classify_tuple, ClassificationConfig
from ct_ssl.runtime import force_cuda, gpu_diag
from ct_ssl.utils import autocast


def main() -> int:
    device = force_cuda(device_index=0)
    print("device:", device, "diag:", gpu_diag())

    m = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
    am = build_alignment(m)
    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    ds = MultiViewTupleDataset(am, ct, cache_size=16, use_disk_cache=False, disk_cache_dir=CFG.cache_dir)

    mA, sdA = load_radimagenet_resnet50(CFG.radimagenet_path, device=device)
    mB, sdB = load_dinov1_resnet50(CFG.dinov1_path, device=device)
    spec = build_merge_spec(sdA, sdB)
    merged = MergedResNet(spec, mA).to(device)

    # Quick GA
    res = evolve(
        model=merged, dataset=ds, device=device,
        n_generations=2, population=4, sigma=0.15,
        elitism=1, calibration_tuples=4, seed=0,
    )
    print(f"GA best_fitness = {res.best_fitness:.4f}")

    # SSL: 5 epochs of full training
    ssl = MultiViewSSLModule(
        merged, views=ds.views(),
        hidden_dim=CFG.ssl_hidden_dim, proj_dim=CFG.ssl_proj_dim,
    ).to(device)
    optim = torch.optim.AdamW(
        [p for p in ssl.parameters() if p.requires_grad],
        lr=CFG.ssl_lr, weight_decay=CFG.ssl_weight_decay,
    )
    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0, collate_fn=tuple_collate)
    ssl.train()
    for epoch in range(5):
        epoch_loss = 0.0
        n = 0
        for batch in loader:
            x = batch.to(device)
            with autocast(enabled=torch.cuda.is_available()):
                from ct_ssl.loss import multi_view_nt_xent, nt_xent_fused
                out = ssl(x)
                loss = multi_view_nt_xent(out["proj"], tau=CFG.ssl_temperature)
                loss = loss + 0.5 * nt_xent_fused(out["fused_proj"], out["refined_proj"], tau=CFG.ssl_temperature)
            optim.zero_grad()
            loss.backward()
            optim.step()
            epoch_loss += float(loss.item())
            n += 1
        print(f"  epoch {epoch+1}/5  loss = {epoch_loss/max(1,n):.4f}")

    # Build training embeddings for the evaluator
    ssl.eval()
    train_feats = []
    for i in range(len(ds)):
        with torch.no_grad():
            x = ds[i].views.unsqueeze(0).to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
            train_feats.append(out["fused_feats"].cpu())
    train_feats = torch.cat(train_feats, dim=0)
    print(f"train_feats: {train_feats.shape}")

    # Anomaly
    scorer = AnomalyScorer()
    scorer.fit(train_feats)
    print(f"Anomaly index for tuple 0: {scorer.anomaly_index(train_feats[:1]).round(4)}")
    print(f"Anomaly index for tuple 5: {scorer.anomaly_index(train_feats[5:6]).round(4)}")
    print(f"Anomaly index for tuple 30: {scorer.anomaly_index(train_feats[30:31]).round(4)}")

    # Heatmap
    with torch.no_grad():
        x = ds[0].views.to(device)  # (3, 3, 224, 224)
        penult = merged.forward_penultimate(x)  # (3, D, 7, 7)
        per_patch = penult[0].permute(1, 2, 0).cpu()  # (7, 7, D)
    heat = HeatmapProjector(scorer, grid=7)
    hm = heat.to_pixel(per_patch, target_hw=(224, 224))
    print(f"heatmap: {hm.shape}  min={hm.min():.3f}  max={hm.max():.3f}")

    # Retrieval
    retriever = Retriever(dim=train_feats.size(-1))
    retriever.fit(train_feats)
    scores, idx = retriever.top_k(train_feats[10:11], k=4)
    print(f"Top-4 retrieval scores for tuple 10: {scores.round(4)}")
    print(f"Top-4 indices: {idx}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
