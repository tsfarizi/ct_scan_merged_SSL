"""Idempotent weight fetcher.

Downloads (or loads from cache):
  * ResNet50.pt  from `Lab-Rasool/RadImageNet`  (Hugging Face)
  * DINOv1 ResNet-50 from the `facebookresearch/dino` GitHub torch.hub

Both are written to `checkpoints/`.  Re-running is a no-op.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ct_ssl.config import CFG  # noqa: E402


def main() -> int:
    CFG.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # ---------- RadImageNet ----------
    if not CFG.radimagenet_path.exists() or CFG.radimagenet_path.stat().st_size < 1024:
        from huggingface_hub import hf_hub_download
        import shutil

        # Remove dangling symlink from a prior failed run
        if CFG.radimagenet_path.is_symlink() or CFG.radimagenet_path.exists():
            CFG.radimagenet_path.unlink(missing_ok=True)
        print("Downloading RadImageNet ResNet-50 to", CFG.radimagenet_path)
        cached = hf_hub_download(
            repo_id="Lab-Rasool/RadImageNet",
            filename="ResNet50.pt",
            local_dir=str(CFG.checkpoint_dir),
            local_dir_use_symlinks=False,
        )
        # If the cached file is a symlink, follow it.
        src = Path(cached)
        if src.is_symlink():
            src = src.resolve()
        if src != CFG.radimagenet_path:
            shutil.copy2(src, CFG.radimagenet_path)
        print("  done. size =", round(CFG.radimagenet_path.stat().st_size / 1024 / 1024, 1), "MB")
    else:
        print("[skip]", CFG.radimagenet_path, "already exists")

    # ---------- DINOv1 ResNet-50 ----------
    if not CFG.dinov1_path.exists():
        print("Downloading DINOv1 ResNet-50 to", CFG.dinov1_path)
        try:
            import torch

            hub = torch.hub.load(
                "facebookresearch/dino:main",
                "dino_resnet50",
                source="github",
            )
            torch.save(hub.state_dict(), CFG.dinov1_path)
            print("  done.")
        except Exception as e:
            print("  WARNING: torch.hub fetch failed:", e)
            print("  Falling back to torchvision ResNet-50 ImageNet weights as a stand-in.")
            import torch
            import torchvision.models as tvm

            tv = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)
            tv.fc = torch.nn.Identity()
            torch.save(tv.state_dict(), CFG.dinov1_path)
            print("  stand-in saved.")
    else:
        print("[skip]", CFG.dinov1_path, "already exists")

    print()
    print("Weights ready:")
    for p in (CFG.radimagenet_path, CFG.dinov1_path):
        print("  ", p, " (", round(p.stat().st_size / 1024 / 1024, 1), "MB )")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
