"""End-to-end smoke test for the supervised StrokeClassifier pipeline.

Pipeline:
  1.  Load the GA-tuned merged backbone from disk.
  2.  Generate pseudo-labels via the rule-based ``classify_tuple`` on
      all 90 aligned tuples.
  3.  Train a small MLP head with class-weighted CrossEntropy for 25
      epochs (auto-skips the GA step if ``merged_backbone.pt`` is
      already present).
  4.  Compute confusion matrix, per-class P/R/F1 on the val split.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from ct_ssl.config import CFG
from ct_ssl.data import build_manifest, build_alignment, MultiViewTupleDataset
from ct_ssl.data.transforms import CTConfig
from ct_ssl.data.dataset import tuple_collate
from ct_ssl.eval import (
    AnomalyScorer,
    Retriever,
    compute_classification_metrics,
    format_metrics_table,
    render_confusion_heatmap,
)
from ct_ssl.models import (
    ResNet50Features,
    build_grouped_merge_spec,
    GroupedMergedResNet,
    MultiViewSSLModule,
)
from ct_ssl.runtime import force_cuda, gpu_diag
from ct_ssl.training import (
    StrokeClassifier,
    ClassifierTrainConfig,
    train_classifier,
)


def main() -> int:
    device = force_cuda(0)
    print("device:", device, "diag:", gpu_diag())

    # Data
    m = build_manifest(CFG.data_root, CFG.view_aliases, CFG.excluded_dirs)
    am = build_alignment(m)
    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    ds = MultiViewTupleDataset(am, ct, cache_size=4, use_disk_cache=False, disk_cache_dir=CFG.cache_dir)

    # Load merged backbone
    sd_a = torch.load(CFG.checkpoint_dir / "Axial_Expert.pth", map_location=device, weights_only=False)
    sd_b = torch.load(CFG.checkpoint_dir / "Coronal_Expert.pth", map_location=device, weights_only=False)
    tpl = ResNet50Features().to(device)
    tpl.backbone.load_state_dict(sd_a, strict=False)
    spec = build_grouped_merge_spec(sd_a, sd_b)
    merged = GroupedMergedResNet(spec, tpl).to(device)

    # 50-50 average merge — produces a diverse pseudo-label distribution
    # (the GA-tuned merge tends to compress features so the rule-based
    # classifier flags everything as Normal).  Set explicitly to
    # [0.5, 0.5, 0.5, 0.5, 0.5].
    merged.set_lambda(torch.full((5,), 0.5, device=device))

    # Calibrate BN
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0,
                       collate_fn=lambda b: torch.stack([t.views for t in b]))
    merged.calibrate_bn(loader, device=device)

    # Build SSL module + baseline scorer
    ssl = MultiViewSSLModule(merged, views=ds.views(),
                            hidden_dim=CFG.ssl_hidden_dim, proj_dim=CFG.ssl_proj_dim).to(device)
    ssl.eval()
    feats = []
    with torch.no_grad():
        for i in range(len(ds)):
            x = ds[i].views.unsqueeze(0).to(device)
            # No autocast: the merged backbone can have very large
            # activation magnitudes (std ≈ 60) which overflow to
            # NaN/Inf under fp16.  Run inference in fp32.
            out = ssl(x)
            feats.append(out["fused_feats"].cpu())
    feats = torch.cat(feats, 0)
    scorer = AnomalyScorer()
    scorer.fit(feats)
    ais = scorer.anomaly_index(feats)
    print(f"anomaly index distribution: "
          f"min={float(ais.min()):.3f}  median={float(np.median(ais)):.3f}  "
          f"max={float(ais.max()):.3f}")
    print(f"  count(ai < 0.30) = {(ais < 0.30).sum()}")
    print(f"  count(ai < 0.40) = {(ais < 0.40).sum()}")

    # Train the supervised classifier head
    cfg_t = ClassifierTrainConfig(
        epochs=25, batch_size=16, lr=1e-3, train_frac=0.8,
        pseudo_normal_index=0.30, pseudo_delta=0.05,
    )
    result = train_classifier(ssl, merged, scorer, ds, cfg_t, device=device)

    print()
    print("train losses:", [round(h["train_loss"], 3) for h in result.history])
    print("val losses:  ", [round(h["val_loss"], 3) for h in result.val_history])
    print("best val loss:", round(result.best_val_loss, 4))
    print("class counts:", dict(zip(["Normal", "Iskemik", "Hemoragik", "Tidak Layak"],
                                     result.final_class_counts.tolist())))
    print("train/val split:", len(result.train_idx), "/", len(result.val_idx))

    # Build the trained head and evaluate on the val split
    clf = StrokeClassifier(merged).to(device)
    if result.final_state is not None:
        clf.head.load_state_dict(result.final_state["head"])
    X_val = feats[result.val_idx].to(device)
    y_val = result.final_pseudo_labels[result.val_idx]
    with torch.no_grad():
        logits = clf.head(X_val)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = logits.argmax(dim=-1).cpu().numpy()

    metrics = compute_classification_metrics(preds.tolist(), y_val.tolist(),
                                             class_names=("Normal", "Iskemik", "Hemoragik", "Tidak Layak"))
    print()
    print("=" * 64)
    print("Validation metrics — supervised StrokeClassifier vs pseudo-labels")
    print("=" * 64)
    print(format_metrics_table(metrics))

    # Persist the head
    out = CFG.checkpoint_dir / "classifier_head.pt"
    torch.save(
        {"head": result.final_state["head"] if result.final_state else clf.head.state_dict(),
         "class_names": ["Normal", "Iskemik", "Hemoragik", "Tidak Layak"]},
        out,
    )
    print(f"\nSaved classifier head to {out}")

    # Render confusion heatmap
    import matplotlib.pyplot as plt
    fig = render_confusion_heatmap(metrics)
    fig.savefig(CFG.checkpoint_dir / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    print(f"Saved confusion heatmap to {CFG.checkpoint_dir / 'confusion_matrix.png'}")
    plt.close(fig)

    # Sample softmax bars for the first 5 val tuples
    print()
    print("Sample softmax probabilities (first 5 val tuples):")
    for j, idx in enumerate(result.val_idx[:5]):
        p = probs[j]
        if np.isnan(p).any():
            print(f"  tuple {idx:3d}:  NaN probs (model likely degenerate)")
            continue
        top = max(range(4), key=lambda c: p[c])
        name = ["Normal", "Iskemik", "Hemoragik", "Tidak Layak"][top]
        bar = "".join(["█" * int(round(p[c] * 20)) for c in range(4)])
        print(f"  tuple {idx:3d}:  pred={name:<10}  probs={p.round(3).tolist()}  {bar}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
