"""Group-aware evolutionary model merger — 3-way chromosome fusion.

Refactor of :mod:`ct_ssl.models.merger` to collapse the 106-block
parameter space down to a small number of **functional ResNet groups**
(stem + stage1..4), drastically reducing the GA search space.

Extended to natively support a **3-way chromosome fusion** (Axial ×
Coronal × Sagittal) so that all three domain-specific expert weights
contribute to the merged backbone, eliminating latent-space distortion
in the downstream :class:`MultiViewSSLModule`.

Each ResNet functional group now carries **two** independent mixing
coefficients (λ_B, λ_C) that control the convex blend:

    θ_merged(g) = (1 − λ_B − λ_C) · θ_A  +  λ_B · θ_B  +  λ_C · θ_C

where A = axial, B = coronal, C = sagittal by convention.  The genome
is therefore 10-dimensional (2 per group × 5 groups).

Backward compatibility:
    The legacy 2-way API (``build_grouped_merge_spec`` with two state-dicts,
    ``GroupedMergedResNet`` with a 5-dim λ) is preserved via an adapter
    that embeds the old 5-dim vector into the new 10-dim space with
    λ_C = 0.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
    ("stem", re.compile(r"^(?:backbone\.)?(?:conv1|bn1)(?:\..*)?$")),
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
# GroupedMergeSpec (3-way)                                               #
# --------------------------------------------------------------------- #


@dataclass
class GroupedMergeSpec:
    """Specification for a 3-way grouped merge.

    Attributes
    ----------
    groups : tuple of str
        Canonical group names (matches :data:`GROUPS`).
    key_to_group : dict
        Parameter key → group name.
    key_to_which : dict
        Parameter key → set of available experts (frozenset of {'A','B','C'}).
    sd_a, sd_b, sd_c : dict
        State-dicts for experts A (axial), B (coronal), C (sagittal).
    n_experts : int
        Number of active experts (2 or 3).
    """

    groups: Tuple[str, ...]
    key_to_group: Dict[str, str]
    key_to_which: Dict[str, frozenset]
    sd_a: Dict[str, torch.Tensor]
    sd_b: Dict[str, torch.Tensor]
    sd_c: Optional[Dict[str, torch.Tensor]] = None
    n_experts: int = 3

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def genome_dim(self) -> int:
        """Total λ dimensionality: (n_experts - 1) per group."""
        return self.n_groups * (self.n_experts - 1)


def build_grouped_merge_spec(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
    sd_c: Optional[Dict[str, torch.Tensor]] = None,
) -> GroupedMergeSpec:
    """Inspect state-dicts and group keys by ResNet functional group.

    Parameters
    ----------
    sd_a : dict
        Axial expert state-dict (always required).
    sd_b : dict
        Coronal expert state-dict (always required).
    sd_c : dict, optional
        Sagittal expert state-dict.  If *None*, falls back to 2-way mode.

    Returns
    -------
    GroupedMergeSpec
    """
    n_experts = 3 if sd_c is not None else 2

    all_keys: set = set(sd_a.keys()) | set(sd_b.keys())
    if sd_c is not None:
        all_keys |= set(sd_c.keys())

    key_to_group: Dict[str, str] = {}
    key_to_which: Dict[str, frozenset] = {}

    for k in sorted(all_keys):
        in_a = k in sd_a
        in_b = k in sd_b
        in_c = (k in sd_c) if sd_c is not None else False

        present = set()
        if in_a:
            present.add("A")
        if in_b:
            present.add("B")
        if in_c:
            present.add("C")
        key_to_which[k] = frozenset(present)

        g = group_of_key(k)
        if g is not None:
            key_to_group[k] = g

    return GroupedMergeSpec(
        groups=GROUPS,
        key_to_group=key_to_group,
        key_to_which=key_to_which,
        sd_a=sd_a,
        sd_b=sd_b,
        sd_c=sd_c,
        n_experts=n_experts,
    )


# --------------------------------------------------------------------- #
# GroupedMergedResNet (3-way)                                            #
# --------------------------------------------------------------------- #


class GroupedMergedResNet(nn.Module):
    """ResNet-50 whose parameters are a per-group convex combination of
    up to 3 expert checkpoints (A=axial, B=coronal, C=sagittal).

    The combination coefficients are stored as a single parameter
    ``self.lambdas`` of shape ``(genome_dim,)``.  For a 3-way merge the
    genome is 10-dimensional (2 per group × 5 groups):

        [λ_B_stem, λ_C_stem, λ_B_stage1, λ_C_stage1, ...]

    For a 2-way merge (legacy) the genome is 5-dimensional:

        [λ_stem, λ_stage1, ...]

    Calling :meth:`set_lambda` materialises the merged backbone in-place.
    """

    def __init__(self, spec: GroupedMergeSpec, template: ResNet50Features) -> None:
        super().__init__()
        self.spec = spec
        self.backbone = template.backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Allocate λ on the same device as the template.
        lambda_device = next(template.backbone.parameters()).device
        n_lam = spec.genome_dim
        self.lambdas = nn.Parameter(
            torch.full((n_lam,), 1.0 / spec.n_experts, dtype=torch.float32, device=lambda_device),
            requires_grad=False,
        )
        # Materialise once with the default λ
        self._materialise()
        self._bn_calibrated = False

    # ------------------------------------------------------------------ #
    @property
    def n_groups(self) -> int:
        return self.spec.n_groups

    @property
    def group_ids(self) -> List[str]:
        return list(self.spec.groups)

    @property
    def genome_dim(self) -> int:
        return self.spec.genome_dim

    @property
    def n_experts(self) -> int:
        return self.spec.n_experts

    def set_lambda(self, vec: torch.Tensor) -> None:
        """Set the λ vector and materialise the merged backbone.

        Accepts either the full genome-dim vector (10 for 3-way, 5 for 2-way)
        or a legacy 5-dim vector (auto-padded with zeros for 3-way mode).
        """
        expected = self.genome_dim
        if vec.shape[0] == self.n_groups and self.n_experts == 2:
            # Legacy 2-way: 5-dim → 5-dim (no-op)
            pass
        elif vec.shape[0] == self.n_groups and self.n_experts == 3:
            # Legacy 5-dim passed to 3-way model: embed as λ_B=vec, λ_C=0
            legacy = vec.to(self.lambdas.dtype)
            new_vec = torch.zeros(self.genome_dim, device=self.lambdas.device, dtype=self.lambdas.dtype)
            for i in range(self.n_groups):
                new_vec[2 * i] = legacy[i]       # λ_B
                new_vec[2 * i + 1] = 0.0         # λ_C
            vec = new_vec
        assert vec.shape == (expected,), (
            f"λ vector must be shape ({expected},); got {tuple(vec.shape)}"
        )
        with torch.no_grad():
            self.lambdas.copy_(vec.to(self.lambdas.dtype))
        self._materialise()

    def get_lambda_dict(self) -> Dict[str, dict]:
        """Return per-group λ values as a nested dict.

        For 3-way: ``{"stem": {"B": 0.3, "C": 0.2}, ...}``
        For 2-way: ``{"stem": 0.5, ...}``
        """
        out: Dict[str, dict] = {}
        if self.n_experts == 3:
            for i, g in enumerate(self.group_ids):
                out[g] = {
                    "B": float(self.lambdas[2 * i].item()),
                    "C": float(self.lambdas[2 * i + 1].item()),
                }
        else:
            for i, g in enumerate(self.group_ids):
                out[g] = float(self.lambdas[i].item())
        return out

    # ------------------------------------------------------------------ #
    def _group_weights(self, group_idx: int) -> Tuple[float, float, float]:
        """Return (w_A, w_B, w_C) for a given group index."""
        if self.n_experts == 3:
            lam_b = float(self.lambdas[2 * group_idx].item())
            lam_c = float(self.lambdas[2 * group_idx + 1].item())
            # Clamp to valid simplex
            lam_b = max(0.0, min(lam_b, 1.0))
            lam_c = max(0.0, min(lam_c, 1.0 - lam_b))
            lam_a = 1.0 - lam_b - lam_c
            return lam_a, lam_b, lam_c
        else:
            lam = float(self.lambdas[group_idx].item())
            lam = max(0.0, min(lam, 1.0))
            return (1.0 - lam), lam, 0.0

    def _materialise(self) -> None:
        with torch.no_grad():
            for k, p in self.backbone.named_parameters():
                g = self.spec.key_to_group.get(k)
                if g is None:
                    continue
                idx = self.spec.groups.index(g)
                w_a, w_b, w_c = self._group_weights(idx)

                a = self.spec.sd_a.get(k)
                b = self.spec.sd_b.get(k)
                c = self.spec.sd_c.get(k) if self.spec.sd_c is not None else None

                new = self._blend(a, b, c, w_a, w_b, w_c, p.dtype)
                if new is not None:
                    p.copy_(new)

            # Also interpolate BN running buffers, per-group.
            for k, buf in self.backbone.named_buffers():
                g = self.spec.key_to_group.get(k)
                if g is None:
                    continue
                idx = self.spec.groups.index(g)
                w_a, w_b, w_c = self._group_weights(idx)

                a = self.spec.sd_a.get(k)
                b = self.spec.sd_b.get(k)
                c = self.spec.sd_c.get(k) if self.spec.sd_c is not None else None

                if buf.dtype.is_floating_point:
                    new = self._blend(a, b, c, w_a, w_b, w_c, buf.dtype)
                else:
                    # integer buffers (num_batches_tracked): keep the max
                    candidates = [t for t in (a, b, c) if t is not None]
                    if candidates:
                        new = torch.maximum(candidates[0], candidates[0]).to(buf.dtype)
                        for t in candidates[1:]:
                            new = torch.maximum(new, t.to(buf.dtype))
                    else:
                        continue
                if new is not None:
                    buf.copy_(new)

    @staticmethod
    def _blend(
        a: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        c: Optional[torch.Tensor],
        w_a: float,
        w_b: float,
        w_c: float,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Vectorised 3-way convex blend with graceful fallback."""
        parts: list = []
        weights: list = []

        if a is not None:
            parts.append(a.to(dtype))
            weights.append(w_a)
        if b is not None:
            parts.append(b.to(dtype))
            weights.append(w_b)
        if c is not None:
            parts.append(c.to(dtype))
            weights.append(w_c)

        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]

        # Stack and weighted-sum in one vectorised op
        stacked = torch.stack(parts, dim=0)  # (n_experts, *shape)
        w = torch.tensor(weights, dtype=dtype, device=stacked.device)
        # Renormalise weights to sum to 1 (handles missing experts)
        w = w / w.sum().clamp(min=1e-8)
        return torch.einsum("n,n...->...", w, stacked)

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
            if x.ndim == 5:
                B, V, C, H, W = x.shape
                flat = x.reshape(B * V, C, H, W)
            else:
                flat = x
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
