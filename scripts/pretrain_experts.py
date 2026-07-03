"""Phase 1 — pretrain the four decoupled experts on their own view folders.

Outputs in ``checkpoints/``:
  * Axial_Expert.pth       — RadImageNet init,  Axial slices
  * Sagittal_Expert.pth    — RadImageNet init,  Sagittal slices
  * Coronal_Expert.pth     — RadImageNet init,  Coronal slices
  * Geometry_3D_Expert.pth — DINOv1 init,       Rendering 3D slices

Usage:
  uv run python scripts/pretrain_experts.py --epochs 20
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch

from ct_ssl.config import CFG
from ct_ssl.data import ExpertSimCLRDataset, list_pngs_in_dirs
from ct_ssl.data.transforms import CTConfig
from ct_ssl.models import (
    ResNet50Features,
    SimCLRProjection,
    load_dinov1_resnet50,
    load_radimagenet_resnet50,
)
from ct_ssl.runtime import force_cuda, gpu_diag
from ct_ssl.training import PretrainConfig, pretrain_expert


# Folder-to-view mapping under the unified ``data/`` tree.
# All three experts are RadImageNet-initialised for domain-specific
# sensitivity to radiologic texture; the geometry expert was removed.
FOLDER_MAP: dict[str, tuple[str, str]] = {
    "axial": ("radimagenet", [
        "data/Axial/Aksial Bawah Kepala",
        "data/Axial/Aksial Atas Kepala",
        "data/Axial/Aksial Wajah",
        "data/Axial/Aksial Tengah Kepala",
    ]),
    "sagittal": ("radimagenet", [
        "data/Sagittal/Sagittal Kepala",
    ]),
    "coronal": ("radimagenet", [
        "data/Coronal/Coronal Wajah",
    ]),
}


def _build_dataset(view_label: str, subdirs: list[str], ct: CTConfig) -> ExpertSimCLRDataset:
    paths = list_pngs_in_dirs(CFG.data_root, subdirs)
    print(f"  [{view_label}] {len(paths)} slices across {len(subdirs)} folders")
    return ExpertSimCLRDataset(
        paths,
        ct,
        cache_size=64,
        use_disk_cache=True,
        disk_cache_dir=CFG.cache_dir / f"expert_{view_label}",
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--views", nargs="+", default=["axial", "sagittal", "coronal"])
    args = p.parse_args()

    device = force_cuda(0)
    print("device:", device, "diag:", gpu_diag())

    ct = CTConfig(
        image_size=CFG.image_size,
        window_center=CFG.ct_window_center,
        window_width=CFG.ct_window_width,
    )
    cfg_t = PretrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulate_steps=args.accumulate,
        lr=args.lr,
        warmup_epochs=min(5, max(1, args.epochs // 3)),
    )
    print(f"pretrain config: {cfg_t}")

    for view in args.views:
        init_name, subdirs = FOLDER_MAP[view]
        out_path = CFG.checkpoint_dir / (
            "Axial_Expert.pth" if view == "axial" else
            "Sagittal_Expert.pth" if view == "sagittal" else
            "Coronal_Expert.pth"
        )

        if out_path.exists():
            print(f"[skip] {out_path.name} already exists")
            continue

        print(f"\n=== Pretraining {view} expert (init={init_name}) ===")

        # Initialise backbone
        if init_name == "radimagenet":
            tpl, sd = load_radimagenet_resnet50(CFG.radimagenet_path, device=device)
        else:
            tpl, sd = load_dinov1_resnet50(CFG.dinov1_path, device=device)
        backbone = ResNet50Features().to(device)
        # Initialise from a *fresh* ResNet50 container so we don't mutate the
        # template the loaders returned (which are reused across experts).
        backbone.backbone.load_state_dict(sd, strict=False)
        backbone = backbone.to(device)

        proj = SimCLRProjection(in_dim=2048, hidden_dim=2048, out_dim=128).to(device)

        # Build dataset
        ds = _build_dataset(view, subdirs, ct)
        cfg_t_v = cfg_t

        t0 = time.time()
        result = pretrain_expert(backbone, proj, ds, cfg_t_v, device=device)
        elapsed = time.time() - t0

        # Save only the backbone (projection head is discarded after pretraining)
        torch.save(result.final_state["backbone"], out_path)
        print(
            f"  [done] saved {out_path.name}  "
            f"best_loss={result.best_loss:.4f}  "
            f"elapsed={elapsed:.1f}s"
        )

        # Free GPU memory before the next expert
        del backbone, proj, result, tpl, sd, ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nAll experts saved under", CFG.checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
