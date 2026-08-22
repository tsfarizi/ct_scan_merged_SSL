from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


def ct_window_to_uint8(arr: np.ndarray, center: float, width: float) -> np.ndarray:
    low = center - width / 2.0
    high = center + width / 2.0
    arr = np.clip(arr, low, high)
    arr = (arr - low) / (high - low + 1e-6) * 255.0
    return arr.astype(np.uint8)


def load_png_as_gray(path: str) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode != "L":
            im = im.convert("L")
        return np.array(im, dtype=np.uint8)


@dataclass
class CTConfig:
    image_size: int = 224
    window_center: float = 40.0
    window_width: float = 80.0
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def to_tensor_with_window(arr_u8: np.ndarray, cfg: CTConfig) -> torch.Tensor:
    img = Image.fromarray(arr_u8, mode="L").convert("RGB")
    img = img.resize((cfg.image_size, cfg.image_size), Image.BILINEAR)
    t = TF.to_tensor(img)
    t = TF.normalize(t, mean=list(cfg.mean), std=list(cfg.std))
    return t


def train_augment(t: torch.Tensor) -> torch.Tensor:
    import random as _random
    if _random.random() < 0.5:
        t = TF.hflip(t)
    angle = (_random.random() - 0.5) * 20.0
    t = TF.affine(t, angle=angle, translate=[0, 0], scale=1.0, shear=[0.0])
    return t


def val_augment(t: torch.Tensor) -> torch.Tensor:
    return t


def ct_preprocess(path: str, cfg: CTConfig, augment=None) -> torch.Tensor:
    arr = load_png_as_gray(path)
    t = to_tensor_with_window(arr, cfg)
    if augment is not None:
        t = augment(t)
    return t
