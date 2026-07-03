"""Group-aware evolutionary model merger.

Refactor of :mod:`ct_ssl.models.merger` to collapse the 106-block
parameter space down to a small number of **functional ResNet groups**
(stem + stage1..4), drastically reducing the GA search space.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .backbones import ResNet50Features


# --------------------------------------------------------------------- #
# Group definitions                                                      #
# --------------------------------------------------------------------- #


# Each parameter name is mapped to one of these groups.
GROUPS: Tuple[str, ...] = ("stem", "stage1", "stage2", "stage3", "stage4")
"""Five functional ResNet-50 groups:
- ``stem``  : conv1 + bn1
- ``stage1``: layer1 (3 bottleneck blocks)
- ``stage2``: layer2 (4 bottleneck blocks)
- ``stage3``: layer3 (6 bottleneck blocks)
- ``stage4``: layer4 (3 bottleneck blocks)
"""

_GROUP_PATTERNS: Sequence[Tuple[str, re.Pattern]] = (
    ("stem", re.compile(r"^(?:backbone\.)?(conv1|bn1)(?:\..*)?$")),
    ("stage1", re.compile(r"^(?:backbone\.)?layer1\..*$")),
    ("stage2", re.compile(r"^(?:backbone\.)?layer2\..*$")),
    ("stage3", re.compile(r"^(?:backbone\.)?layer3\..*$")),
    ("stage4", re.compile(r"^(?:backbone\.)?layer4\..*$")),
)


def group_of_key(key: str) -> Optional[str]:
    """Return the group name for a parameter key, or None if unmapped."""
    for name, pat in _GROUP_PATTERNS:
        if pat.match(key):
            return name
    return None


# --------------------------------------------------------------------- #
# GroupedMergeSpec                                                       #
# --------------------------------------------------------------------- #


@dataclass
class GroupedMergeSpec:
    groups: Tuple[str, ...]
    """Group names in canonical order (matches :data:`GROUPS`)."""

    key_to_group: Dict[str, str]
    """Parameter key → group name."""

    key_to_which: Dict[str, str]
    """Parameter key → 'A' / 'B' / 'both'."""

    sd_a: Dict[str, torch.Tensor]
    sd_b: Dict[str, torch.Tensor]

    @property
    def n_groups(self) -> int:
        return len(self.groups)


def build_grouped_merge_spec(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
) -> GroupedMergeSpec:
    """Inspect both state-dicts and group keys by ResNet functional group."""
    key_to_group: Dict[str, str] = {}
    key_to_which: Dict[str, str] = {}
    for k in sorted(set(sd_a.keys()) | set(sd_b.keys())):
        in_a = k in sd_a
        in_b = k in sd_b
        key_to_which[k] = "both" if (in_a and in_b) else ("A" if in_a else "B")
        g = group_of_key(k)
        if g is not None:
            key_to_group[k] = g
    return GroupedMergeSpec(
        groups=GROUPS,
        key_to_group=key_to_group,
        key_to_which=key_to_which,
        sd_a=sd_a,
        sd_b=sd_b,
    )


# --------------------------------------------------------------------- #
# MergedResNet (grouped)                                                 #
# --------------------------------------------------------------------- #


class GroupedMergedResNet(nn.Module):
    """ResNet-50 whose parameters are a per-group convex combination of A and B.

    The combination coefficients are stored as a single parameter
    ``self.lambdas`` of shape ``(n_groups,)``.  Calling
    :meth:`set_lambda` materialises the merged backbone in-place.
    """

    def __init__(self, spec: GroupedMergeSpec, template: ResNet50Features) -> None:
        super().__init__()
        self.spec = spec
        self.backbone = template.backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Allocate λ on the same device as the template.
        lambda_device = next(template.backbone.parameters()).device
        self.lambdas = nn.Parameter(
            torch.full((spec.n_groups,), 0.5, dtype=torch.float32, device=lambda_device),
            requires_grad=False,
        )
        # Materialise once with the default λ=0.5
        self._materialise()
        # Refit BN once so initial activations are sane.
        self._bn_calibrated = False

    # ------------------------------------------------------------------ #
    @property
    def n_groups(self) -> int:
        return self.spec.n_groups

    @property
    def group_ids(self) -> List[str]:
        return list(self.spec.groups)

    def set_lambda(self, vec: torch.Tensor) -> None:
        assert vec.shape == (self.n_groups,), (
            f"λ vector must be shape ({self.n_groups},); got {tuple(vec.shape)}"
        )
        with torch.no_grad():
            self.lambdas.copy_(vec.to(self.lambdas.dtype))
        self._materialise()

    def get_lambda_dict(self) -> Dict[str, float]:
        return {g: float(self.lambdas[i].item()) for i, g in enumerate(self.group_ids)}

    # ------------------------------------------------------------------ #
    def _materialise(self) -> None:
        with torch.no_grad():
            for k, p in self.backbone.named_parameters():
                g = self.spec.key_to_group.get(k)
                if g is None:
                    continue
                idx = self.spec.groups.index(g)
                lam = float(self.lambdas[idx].item())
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
            # Also interpolate BN running buffers, per-group.
            for k, buf in self.backbone.named_buffers():
                g = self.spec.key_to_group.get(k)
                if g is None:
                    continue
                idx = self.spec.groups.index(g)
                lam = float(self.lambdas[idx].item())
                a = self.spec.sd_a.get(k, None)
                b = self.spec.sd_b.get(k, None)
                if a is None or b is None:
                    continue
                if buf.dtype.is_floating_point:
                    new = (1.0 - lam) * a.to(buf.dtype) + lam * b.to(buf.dtype)
                else:
                    new = torch.maximum(a, b).to(buf.dtype)
                buf.copy_(new)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def calibrate_bn(
        self, calibration_loader, device: str = "cuda", momentum: float = 1.0
    ) -> None:
        """Re-fit BatchNorm running stats with one pass over ``calibration_loader``."""
        was_training = self.training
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
        if not was_training:
            for m in self.backbone.modules():
                m.eval()
        self._bn_calibrated = True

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
