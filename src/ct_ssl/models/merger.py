"""Layer-wise linear model merger.

Given two state_dicts (A = RadImageNet, B = DINOv1), build a ResNet-50
whose parameters are interpolated per-block:

    theta_merged(layer_l) = (1 - lambda_l) * theta_A(layer_l) + lambda_l * theta_B(layer_l)

`lambda_l` is one scalar per ResNet block (conv1, bn1, layer1.X.conv1,
layer1.X.bn1, ..., fc).  This is what the GA optimises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .backbones import ResNet50Features

# Regex to extract the "block id" from a parameter name.
# Examples:
#   backbone.conv1.weight            -> "conv1"
#   backbone.bn1.weight              -> "bn1"
#   backbone.layer1.0.conv1.weight   -> "layer1.0.conv1"
#   backbone.layer1.0.bn1.weight     -> "layer1.0.bn1"
#   backbone.layer4.2.conv3.weight   -> "layer4.2.conv3"
#   backbone.fc.weight               -> "fc"
_BLOCK_RE = re.compile(
    r"^(?:backbone\.)?((?:conv1|bn1|fc)(?:\..*)?|layer[1-4](?:\.\d+){1,2}(?:\..*)?)\.(weight|bias|num_batches_tracked|.*)$"
)


def block_id_for_key(key: str) -> str:
    m = _BLOCK_RE.match(key)
    if m is None:
        return "__other__"
    return m.group(1)


@dataclass
class MergeSpec:
    block_ids: List[str]
    key_to_block: Dict[str, str]
    key_to_which: Dict[str, str]  # 'A', 'B', or 'both'
    sd_a: Dict[str, torch.Tensor]
    sd_b: Dict[str, torch.Tensor]

    def n_blocks(self) -> int:
        return len(self.block_ids)


def build_merge_spec(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
) -> MergeSpec:
    """Inspect both state-dicts and group keys by ResNet block."""
    block_set: List[str] = []
    key_to_block: Dict[str, str] = {}
    key_to_which: Dict[str, str] = {}

    keys = sorted(set(sd_a.keys()) | set(sd_b.keys()))
    for k in keys:
        in_a = k in sd_a
        in_b = k in sd_b
        if in_a and in_b:
            key_to_which[k] = "both"
            bid = block_id_for_key(k)
        elif in_a:
            key_to_which[k] = "A"
            bid = block_id_for_key(k)
        else:
            key_to_which[k] = "B"
            bid = block_id_for_key(k)
        if bid not in block_set:
            block_set.append(bid)
        key_to_block[k] = bid

    # Push '__other__' to the end so lambda ordering is stable.
    block_set.sort(key=lambda x: (x == "__other__", x))

    return MergeSpec(
        block_ids=block_set,
        key_to_block=key_to_block,
        key_to_which=key_to_which,
        sd_a=sd_a,
        sd_b=sd_b,
    )


# --------------------------------------------------------------------- #
# Merged ResNet-50                                                       #
# --------------------------------------------------------------------- #


class MergedResNet(nn.Module):
    """A ResNet-50 whose parameters are a per-block convex combination of A and B.

    The combination coefficients are stored as a single parameter
    `self.lambdas` of shape (n_blocks,).  Calling `set_lambda(vec)` writes
    the values in place; no parameter copy is needed.
    """

    def __init__(self, spec: MergeSpec, template: ResNet50Features) -> None:
        super().__init__()
        self.spec = spec
        self.backbone = template.backbone  # share the parameter container
        # We freeze the underlying parameters and store lambdas instead.
        for p in self.backbone.parameters():
            p.requires_grad = False
        # Allocate the λ vector on the same device the template is on so it
        # never silently lands on the host CPU.
        lambda_device = next(template.backbone.parameters()).device
        self.lambdas = nn.Parameter(
            torch.full((spec.n_blocks(),), 0.5, dtype=torch.float32, device=lambda_device),
            requires_grad=False,
        )
        # Materialise once
        self._materialise()

    # ------------------------------------------------------------------ #
    @property
    def n_blocks(self) -> int:
        return self.spec.n_blocks()

    @property
    def block_ids(self) -> List[str]:
        return list(self.spec.block_ids)

    def set_lambda(self, vec: torch.Tensor) -> None:
        """In-place update of the λ vector + the merged parameters."""
        assert vec.shape == (self.n_blocks,), (
            f"λ vector must be shape ({self.n_blocks},); got {tuple(vec.shape)}"
        )
        with torch.no_grad():
            self.lambdas.copy_(vec.to(self.lambdas.dtype))
        self._materialise()

    def get_lambda_dict(self) -> Dict[str, float]:
        return {bid: float(self.lambdas[i].item()) for i, bid in enumerate(self.block_ids)}

    # ------------------------------------------------------------------ #
    def _materialise(self) -> None:
        with torch.no_grad():
            for k, p in self.backbone.named_parameters():
                bid = self.spec.key_to_block.get(k, "__other__")
                idx = self.spec.block_ids.index(bid) if bid in self.spec.block_ids else -1
                lam = float(self.lambdas[idx].item()) if idx >= 0 else 0.0
                a = self.spec.sd_a.get(k, None)
                b = self.spec.sd_b.get(k, None)
                if a is not None and b is not None:
                    new = (1.0 - lam) * a.to(p.dtype) + lam * b.to(p.dtype)
                elif a is not None:
                    new = a.to(p.dtype)
                elif b is not None:
                    new = b.to(p.dtype)
                else:
                    continue
                p.copy_(new)
            # Also interpolate BN running stats (buffers), if present in both.
            for k, buf in self.backbone.named_buffers():
                bid = self.spec.key_to_block.get(k, "__other__")
                idx = self.spec.block_ids.index(bid) if bid in self.spec.block_ids else -1
                lam = float(self.lambdas[idx].item()) if idx >= 0 else 0.0
                a = self.spec.sd_a.get(k, None)
                b = self.spec.sd_b.get(k, None)
                if a is None or b is None:
                    continue
                if buf.dtype.is_floating_point:
                    new = (1.0 - lam) * a.to(buf.dtype) + lam * b.to(buf.dtype)
                else:
                    # integer buffers (num_batches_tracked): keep the larger
                    new = torch.maximum(a, b).to(buf.dtype)
                buf.copy_(new)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def calibrate_bn(self, calibration_loader, device: str = "cuda", momentum: float = 1.0) -> None:
        """Re-fit BatchNorm running stats with one pass over `calibration_loader`.

        Plain weight interpolation of two independently-trained ResNets
        typically collapses activations because the BN running statistics
        are mismatched.  This pass recomputes them.
        """
        was_training = self.training
        # Set BN layers to train mode; freeze everything else
        for m in self.backbone.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.train()
                m.reset_running_stats()
                m.momentum = momentum
            else:
                m.eval()
        for batch in calibration_loader:
            x = batch.to(device, non_blocking=True)
            B, V, C, H, W = x.shape
            flat = x.reshape(B * V, C, H, W)
            _ = self.backbone(flat)
        # Restore mode
        if not was_training:
            for m in self.backbone.modules():
                m.eval()

    # ------------------------------------------------------------------ #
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

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        return self.backbone.state_dict(*args, **kwargs)
