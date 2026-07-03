"""End-to-end smoke test: pretrain 4 experts → GA merge → classifier on real data."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from ct_ssl.config import CFG
from ct_ssl.data import (
    build_manifest,
    build_alignment,
    MultiViewTupleDataset,
    ExpertSimCLRDataset,
    list_pngs_in_dirs,
    RadiologyAugConfig,
)
from ct_ssl.data.transforms import CTConfig
from ct_ssl.data.dataset import tuple_collate
from ct_ssl.models import (
    ResNet50Features,
    SimCLRProjection,
    build_grouped_merge_spec,
    GroupedMergedResNet,
    MultiViewSSLModule,
    load_radimagenet_resnet50,
    load_dinov1_resnet50,
)
from ct_ssl.evolutionary import evolve_grouped
from ct_ssl.eval import AnomalyScorer, HeatmapProjector, Retriever, classify_tuple
from ct_ssl.loss import multi_view_nt_xent, nt_xent_fused
from ct_ssl.runtime import force_cuda, gpu_diag
from ct_ssl.training import pretrain_expert, PretrainConfig
from ct_ssl.utils import autocast


def main() -> int:
    device = force_cuda(0)
    print("device:", device, "diag:", gpu_diag())

    # --- Datasets ----------------------------------------------------
    m = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
    am = build_alignment(m)
    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    aug = RadiologyAugConfig()
    dataset = MultiViewTupleDataset(am, ct, cache_size=8, use_disk_cache=False, disk_cache_dir=CFG.cache_dir)

    # --- Phase 1: pretrain each expert (short epochs for speed) ------
    subs = {
        "axial": [
            "data/Axial/Aksial Bawah Kepala",
            "data/Axial/Aksial Atas Kepala",
            "data/Axial/Aksial Wajah",
            "data/Axial/Aksial Tengah Kepala",
        ],
        "sagittal": ["data/Sagittal/Sagittal Kepala"],
        "coronal":  ["data/Coronal/Coronal Wajah"],
    }
    experts: dict[str, dict] = {}
    for view, sub in subs.items():
        out = CFG.checkpoint_dir / {
            "axial":    "Axial_Expert.pth",
            "sagittal": "Sagittal_Expert.pth",
            "coronal":  "Coronal_Expert.pth",
        }[view]
        if out.exists():
            print(f"[skip] {out.name}")
            sd = torch.load(out, map_location="cpu", weights_only=False)
        else:
            print(f"\n--- Pretraining {view} expert ---")
            paths = list_pngs_in_dirs(CFG.data_root, sub)
            ds_e = ExpertSimCLRDataset(
                paths, ct, aug, cache_size=32,
                use_disk_cache=True, disk_cache_dir=CFG.cache_dir / f"expert_{view}",
            )
            tpl, sd = load_radimagenet_resnet50(CFG.radimagenet_path, device=device)
            bb = ResNet50Features().to(device)
            bb.backbone.load_state_dict(sd, strict=False)
            bb = bb.to(device)
            proj = SimCLRProjection(in_dim=2048, hidden_dim=2048, out_dim=128).to(device)
            cfg_t = PretrainConfig(
                epochs=10,
                batch_size=4,
                accumulate_steps=8,
                lr=3e-4, warmup_epochs=3,
            )
            res = pretrain_expert(bb, proj, ds_e, cfg_t, device=device)
            sd = res.final_state["backbone"]
            torch.save(sd, out)
            del bb, proj, res, tpl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        experts[view] = sd

    # --- Phase 2: grouped GA merger --------------------------------
    # Use axial × coronal (both RadImageNet-init, more compatible) for
    # the most stable GA convergence.  Other valid pairs are commented
    # in the notebook's Group 3 dropdown.
    print("\n--- Phase 2: grouped GA merger (axial × coronal) ---")
    sd_a = {k: v.to(device) for k, v in experts["axial"].items()}
    sd_b = {k: v.to(device) for k, v in experts["coronal"].items()}
    tpl = ResNet50Features().to(device)
    tpl.backbone.load_state_dict(sd_a, strict=False)
    spec = build_grouped_merge_spec(sd_a, sd_b)
    merged = GroupedMergedResNet(spec, tpl).to(device)
    print(f"merged {len(spec.key_to_group)} params into {spec.n_groups} groups")

    res = evolve_grouped(
        model=merged, dataset=dataset, device=device,
        n_generations=4, population=6, sigma=0.15,
        calibration_tuples=16, seed=0,
    )
    print(f"GA best_fitness = {res.best_fitness:.4f}")
    print(f"best lambda = {dict(zip(res.group_ids, [round(x,3) for x in res.best_lambda]))}")
    print("mean-fitness trend:", [round(h['mean'], 3) for h in res.history])

    # --- Phase 3: small SSL finetune (optional) --------------------
    ssl = MultiViewSSLModule(
        merged, views=dataset.views(),
        hidden_dim=CFG.ssl_hidden_dim, proj_dim=CFG.ssl_proj_dim,
    ).to(device)
    optim = torch.optim.AdamW(
        [p for p in ssl.parameters() if p.requires_grad],
        lr=CFG.ssl_lr, weight_decay=CFG.ssl_weight_decay,
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0, collate_fn=tuple_collate)
    ssl.train()
    losses = []
    for ep in range(5):
        ep_loss = 0.0; n = 0
        for batch in loader:
            x = batch.to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
                loss = multi_view_nt_xent(out["proj"], tau=CFG.ssl_temperature)
                loss = loss + 0.5 * nt_xent_fused(out["fused_proj"], out["refined_proj"], tau=CFG.ssl_temperature)
            optim.zero_grad(); loss.backward(); optim.step()
            ep_loss += float(loss.item()); n += 1
        losses.append(ep_loss / max(1, n))
    print("SSL loss curve:", [round(l, 3) for l in losses])

    # --- Phase 4: tri-centric evaluator + zero-shot classifier -----
    ssl.eval()
    train_feats = []
    for i in range(len(dataset)):
        with torch.no_grad():
            x = dataset[i].views.unsqueeze(0).to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
            train_feats.append(out["fused_feats"].cpu())
    train_feats_t = torch.cat(train_feats, 0)

    scorer = AnomalyScorer()
    scorer.fit(train_feats_t)
    retriever = Retriever(dim=train_feats_t.size(-1))
    retriever.fit(train_feats_t)
    heat = HeatmapProjector(scorer, grid=7)

    label_counter: Counter = Counter()
    for i in range(len(dataset)):
        views = dataset[i].views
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

    print()
    print("=" * 60)
    print("CLASSIFIER DISTRIBUTION (n=90)")
    print("=" * 60)
    for label, n in sorted(label_counter.items(), key=lambda x: -x[1]):
        print(f"  {label:<14} {n:>4}  ({100*n/len(dataset):.1f}%)")

    # Acceptance: variance in top-K neighbour scores
    sample_scores = []
    for i in range(0, len(dataset), 10):
        with torch.no_grad():
            x = dataset[i].views.unsqueeze(0).to(device)
            with autocast(enabled=torch.cuda.is_available()):
                out = ssl(x)
            q = out["fused_feats"].cpu()
        scores, _ = retriever.top_k(q, k=4)
        sample_scores.extend(scores.flatten().tolist())
    print()
    print(f"top-4 neighbour score std = {np.std(sample_scores):.4f}  (acceptance: > 0.05)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
