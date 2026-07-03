"""End-to-end smoke test for the zero-shot classifier on real brain-CT data."""

from __future__ import annotations

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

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
from ct_ssl.eval import (
    AnomalyScorer,
    HeatmapProjector,
    Retriever,
    classify_tuple,
)
from ct_ssl.loss import multi_view_nt_xent, nt_xent_fused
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

    # Quick GA (2 generations, 4 pop for speed)
    evolve(
        model=merged, dataset=ds, device=device,
        n_generations=2, population=4, sigma=0.15,
        elitism=1, calibration_tuples=4, seed=0,
    )

    # Quick SSL: 3 epochs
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
    for epoch in range(3):
        for batch in loader:
            x = batch.to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
                loss = multi_view_nt_xent(out["proj"], tau=CFG.ssl_temperature)
                loss = loss + 0.5 * nt_xent_fused(out["fused_proj"], out["refined_proj"], tau=CFG.ssl_temperature)
            optim.zero_grad()
            loss.backward()
            optim.step()

    # Build baseline
    ssl.eval()
    train_feats = []
    for i in range(len(ds)):
        with torch.no_grad():
            x = ds[i].views.unsqueeze(0).to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
            train_feats.append(out["fused_feats"].cpu())
    train_feats_t = torch.cat(train_feats, dim=0)

    scorer = AnomalyScorer()
    scorer.fit(train_feats_t)
    retriever = Retriever(dim=train_feats_t.size(-1))
    retriever.fit(train_feats_t)

    # Heatmap projector
    heat = HeatmapProjector(scorer, grid=7)

    # Classify all 90 tuples
    label_counter: Counter = Counter()
    results = []
    for i in range(len(ds)):
        views = ds[i].views  # (3, 3, 224, 224)
        with torch.no_grad():
            x = views.unsqueeze(0).to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
            fused = out["fused_feats"].cpu()
        ai = float(scorer.anomaly_index(fused)[0])
        penult = merged.forward_penultimate(views.to(device))
        per_patch = penult[0].permute(1, 2, 0).cpu()
        hm = heat.to_pixel(per_patch, target_hw=(224, 224))
        cls = classify_tuple(views, ai, hm)
        label_counter[cls.label] += 1
        results.append((i, ai, cls))

    print()
    print("=" * 60)
    print("Zero-shot classification across the 90-tuple cohort")
    print("=" * 60)
    for label, n in sorted(label_counter.items(), key=lambda x: -x[1]):
        print(f"  {label:<14} {n:>4}  ({100*n/len(ds):.1f}%)")
    print()
    print("First 10 detailed results:")
    print(f"  {'idx':>4}  {'AI':>6}  {'label':<14}  {'conf':>5}  {'M_ROI':>6}  {'M_Base':>6}  {'delta':>7}")
    for i, ai, cls in results[:10]:
        m_roi = f"{cls.roi_intensity:.3f}" if cls.roi_intensity is not None else "  -  "
        m_base = f"{cls.base_intensity:.3f}" if cls.base_intensity is not None else "  -  "
        delta = f"{cls.delta:+.3f}" if cls.delta is not None else "  -  "
        print(f"  {i:>4}  {ai:>6.3f}  {cls.label:<14}  {cls.confidence:>5.2f}  {m_roi:>6}  {m_base:>6}  {delta:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
