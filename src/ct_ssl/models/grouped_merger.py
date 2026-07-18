from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .backbones import ResNet50Features


GROUPS: Tuple[str, ...] = ("stem", "stage1", "stage2", "stage3", "stage4")

_GROUP_PATTERNS: Sequence[Tuple[str, re.Pattern]] = (
    ("stem", re.compile(r"^(?:backbone\.)?(?:conv1|bn1)(?:\..*)?$")),
    ("stage1", re.compile(r"^(?:backbone\.)?layer1\..*$")),
    ("stage2", re.compile(r"^(?:backbone\.)?layer2\..*$")),
    ("stage3", re.compile(r"^(?:backbone\.)?layer3\..*$")),
    ("stage4", re.compile(r"^(?:backbone\.)?layer4\..*$")),
)


def group_of_key(key: str) -> Optional[str]:
    for name, pat in _GROUP_PATTERNS:
        if pat.match(key):
            return name
    return None


@dataclass
class GroupedMergeSpec:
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
        return self.n_groups * (self.n_experts - 1)


def build_grouped_merge_spec(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
    sd_c: Optional[Dict[str, torch.Tensor]] = None,
) -> GroupedMergeSpec:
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


class GroupedMergedResNet(nn.Module):

    def __init__(self, spec: GroupedMergeSpec, template: ResNet50Features) -> None:
        super().__init__()
        self.spec = spec
        self.backbone = template.backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        lambda_device = next(template.backbone.parameters()).device
        n_lam = spec.genome_dim
        self.lambdas = nn.Parameter(
            torch.full((n_lam,), 1.0 / spec.n_experts, dtype=torch.float32, device=lambda_device),
            requires_grad=False,
        )
        self._materialise()
        self._bn_calibrated = False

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
        expected = self.genome_dim
        if vec.shape[0] == self.n_groups and self.n_experts == 2:
            pass
        elif vec.shape[0] == self.n_groups and self.n_experts == 3:
            legacy = vec.to(self.lambdas.dtype)
            new_vec = torch.zeros(self.genome_dim, device=self.lambdas.device, dtype=self.lambdas.dtype)
            for i in range(self.n_groups):
                new_vec[2 * i] = legacy[i]
                new_vec[2 * i + 1] = 0.0
            vec = new_vec
        assert vec.shape == (expected,), (
            f"λ vector must be shape ({expected},); got {tuple(vec.shape)}"
        )
        with torch.no_grad():
            self.lambdas.copy_(vec.to(self.lambdas.dtype))
        self._materialise()

    def get_lambda_dict(self) -> Dict[str, dict]:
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

    def _group_weights(self, group_idx: int) -> Tuple[float, float, float]:
        if self.n_experts == 3:
            lam_b = float(self.lambdas[2 * group_idx].item())
            lam_c = float(self.lambdas[2 * group_idx + 1].item())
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

        stacked = torch.stack(parts, dim=0)
        w = torch.tensor(weights, dtype=dtype, device=stacked.device)
        w = w / w.sum().clamp(min=1e-8)
        return torch.einsum("n,n...->...", w, stacked)

    @torch.no_grad()
    def calibrate_bn(
        self, calibration_loader, device: str = "cuda", momentum: float = 1.0
    ) -> None:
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
