"""Load RadImageNet ResNet-50 and DINOv1 ResNet-50 as feature extractors.

The output is a 2048-dim embedding at the global average pool layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tvm
from huggingface_hub import hf_hub_download


# --------------------------------------------------------------------- #
# ResNet-50 feature wrapper                                              #
# --------------------------------------------------------------------- #


class ResNet50Features(nn.Module):
    """ResNet-50 with `fc` replaced by Identity, returning 2048-d features."""

    def __init__(self) -> None:
        super().__init__()
        # Use ImageNet-pretrained ResNet-50 as the *container*; we then
        # overwrite every parameter with the source weights.
        backbone = tvm.resnet50(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.feature_dim = 2048
        self.penultimate_dim = 2048
        self.penultimate_grid = 7  # for 224×224 input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
        """Return the (B, 2048, 7, 7) feature map before global pool."""
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        return self.backbone.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):  # type: ignore[override]
        return self.backbone.load_state_dict(*args, **kwargs)


# --------------------------------------------------------------------- #
# RadImageNet                                                            #
# --------------------------------------------------------------------- #


def _maybe_strip_module_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """RadImageNet's checkpoint wraps the conv1→fc chain under `module.` or
    `backbone.<idx>.<inner>` — we strip the wrapper AND remap the sequential
    indices to torchvision's named children."""
    # Mapping for RadImageNet's sequential indices → torchvision names.
    seq_idx_to_name = {
        "0": "conv1",
        "1": "bn1",
        "4": "layer1",
        "5": "layer2",
        "6": "layer3",
        "7": "layer4",
        "8": "avgpool",
        "9": "fc",
    }
    out = {}
    for k, v in sd.items():
        for prefix in ("module.", "model."):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
            # First segment: either a seq index ("0", "4", ...) or a name.
            parts = k.split(".", 1)
            head, rest = parts[0], parts[1] if len(parts) > 1 else ""
            if head in seq_idx_to_name:
                k = ".".join([seq_idx_to_name[head], rest]) if rest else seq_idx_to_name[head]
        out[k] = v
    return out


def _to_state_dict(blob) -> Dict[str, torch.Tensor]:
    """Accept either a state_dict or a full module."""
    if isinstance(blob, dict):
        return _maybe_strip_module_prefix(blob)
    if isinstance(blob, nn.Module):
        sd = blob.state_dict()
        return _maybe_strip_module_prefix(sd)
    raise TypeError(f"Unexpected checkpoint type: {type(blob)}")


def load_radimagenet_resnet50(
    local_path: Optional[Path] = None,
    device: str = "cpu",
) -> Tuple[ResNet50Features, Dict[str, torch.Tensor]]:
    """Download (if needed) and load the RadImageNet ResNet-50 weights.

    Returns (feature_extractor, state_dict) — the state dict has its
    `fc.*` keys stripped because our wrapper has no `fc`.
    """
    if local_path is None or not local_path.exists():
        local_path = Path(
            hf_hub_download(
                repo_id="Lab-Rasool/RadImageNet",
                filename="ResNet50.pt",
            )
        )
    blob = torch.load(local_path, map_location=device, weights_only=False)
    sd = _to_state_dict(blob)
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}  # drop fc
    model = ResNet50Features()
    # Load into the inner backbone (prefix is the inner module, not the wrapper).
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    if missing:
        print(f"[radimagenet] {len(missing)} missing keys (e.g. {missing[:2]})")
    if unexpected:
        print(f"[radimagenet] {len(unexpected)} unexpected keys (e.g. {unexpected[:2]})")
    return model.to(device).eval(), sd


# --------------------------------------------------------------------- #
# DINOv1 ResNet-50                                                       #
# --------------------------------------------------------------------- #


def load_dinov1_resnet50(
    local_path: Optional[Path] = None,
    device: str = "cpu",
) -> Tuple[ResNet50Features, Dict[str, torch.Tensor]]:
    """Load the official DINOv1 ResNet-50 (facebookresearch/dino:main).

    The DINOv1 hub model has a `head` MLP we discard; everything else
    matches torchvision ResNet-50 keys.
    """
    if local_path is not None and local_path.exists():
        blob = torch.load(local_path, map_location=device, weights_only=False)
        if isinstance(blob, nn.Module):
            sd = blob.state_dict()
        else:
            sd = blob
    else:
        try:
            hub = torch.hub.load(
                "facebookresearch/dino:main",
                "dino_resnet50",
                source="github",
            )
            sd = hub.state_dict()
        except Exception as e:
            raise RuntimeError(
                f"Failed to load DINOv1 ResNet-50 from torch.hub ({e}). "
                "Pass a pre-downloaded state-dict via local_path."
            ) from e
    sd = _to_state_dict(sd)
    sd = {k: v for k, v in sd.items() if not (k.startswith("head.") or k.startswith("fc."))}
    model = ResNet50Features()
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    if missing:
        print(f"[dinov1] {len(missing)} missing keys (e.g. {missing[:2]})")
    if unexpected:
        print(f"[dinov1] {len(unexpected)} unexpected keys (e.g. {unexpected[:2]})")
    return model.to(device).eval(), sd
