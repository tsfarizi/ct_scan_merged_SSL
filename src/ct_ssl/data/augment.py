from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

import torch
import torchvision.transforms.functional as TF


@dataclass
class RadiologyAugConfig:
    rotate_deg: float = 10.0
    scale_range: Tuple[float, float] = (0.90, 1.10)
    translate_frac: float = 0.05
    hflip_prob: float = 0.5
    gauss_noise_prob: float = 0.30
    gauss_noise_std: float = 0.02
    gauss_blur_prob: float = 0.30
    gauss_blur_sigma_range: Tuple[float, float] = (0.1, 1.2)
    gauss_blur_kernel: int = 5
    intensity_shift_prob: float = 0.30
    intensity_shift_max: float = 0.08


def radiology_augment(t: torch.Tensor, cfg: RadiologyAugConfig | None = None) -> torch.Tensor:
    if cfg is None:
        cfg = RadiologyAugConfig()

    angle = (random.random() - 0.5) * 2.0 * cfg.rotate_deg
    scale = cfg.scale_range[0] + random.random() * (cfg.scale_range[1] - cfg.scale_range[0])
    max_tx = int(cfg.translate_frac * t.shape[-1])
    max_ty = int(cfg.translate_frac * t.shape[-2])
    tx = (random.random() * 2 - 1) * max_tx
    ty = (random.random() * 2 - 1) * max_ty
    t = TF.affine(
        t,
        angle=angle,
        translate=[tx, ty],
        scale=scale,
        shear=[0.0, 0.0],
        interpolation=TF.InterpolationMode.BILINEAR,
    )
    if random.random() < cfg.hflip_prob:
        t = TF.hflip(t)

    if random.random() < cfg.intensity_shift_prob:
        t = t + (random.random() * 2 - 1) * cfg.intensity_shift_max
    if random.random() < cfg.gauss_blur_prob:
        sigma = cfg.gauss_blur_sigma_range[0] + random.random() * (
            cfg.gauss_blur_sigma_range[1] - cfg.gauss_blur_sigma_range[0]
        )
        t = t.to(torch.float32)
        t = TF.gaussian_blur(t, kernel_size=cfg.gauss_blur_kernel, sigma=sigma)
    if random.random() < cfg.gauss_noise_prob:
        t = t + torch.randn_like(t) * cfg.gauss_noise_std

    return t
