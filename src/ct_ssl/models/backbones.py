from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tvm
from huggingface_hub import hf_hub_download


class ResNet50Features(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        backbone = tvm.resnet50(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.feature_dim = 2048
        self.penultimate_dim = 2048
        self.penultimate_grid = 7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_penultimate(self, x: torch.Tensor) -> torch.Tensor:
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

    def state_dict(self, *args, **kwargs):
        return self.backbone.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.backbone.load_state_dict(*args, **kwargs)


def _maybe_strip_module_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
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
            parts = k.split(".", 1)
            head, rest = parts[0], parts[1] if len(parts) > 1 else ""
            if head in seq_idx_to_name:
                k = ".".join([seq_idx_to_name[head], rest]) if rest else seq_idx_to_name[head]
        out[k] = v
    return out


def _to_state_dict(blob) -> Dict[str, torch.Tensor]:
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
    if local_path is None or not local_path.exists():
        local_path = Path(
            hf_hub_download(
                repo_id="Lab-Rasool/RadImageNet",
                filename="ResNet50.pt",
            )
        )
    blob = torch.load(local_path, map_location=device, weights_only=False)
    sd = _to_state_dict(blob)
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    model = ResNet50Features()
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    if missing:
        print(f"[radimagenet] {len(missing)} missing keys (e.g. {missing[:2]})")
    if unexpected:
        print(f"[radimagenet] {len(unexpected)} unexpected keys (e.g. {unexpected[:2]})")
    return model.to(device).eval(), sd


def load_dinov1_resnet50(
    local_path: Optional[Path] = None,
    device: str = "cpu",
) -> Tuple[ResNet50Features, Dict[str, torch.Tensor]]:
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
