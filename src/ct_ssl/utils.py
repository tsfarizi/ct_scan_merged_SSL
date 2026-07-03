"""Utility helpers: seeding, AMP, memory budget logging."""

from __future__ import annotations

import os
import random
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


@contextmanager
def autocast(enabled: bool = True, dtype: torch.dtype = torch.float16) -> Iterator[torch.amp.autocast]:
    """Thin wrapper around torch.amp.autocast, falling back to no-op on CPU."""
    if not enabled or not torch.cuda.is_available():
        yield torch.amp.autocast("cuda", enabled=False, dtype=dtype)
        return
    with torch.amp.autocast("cuda", enabled=enabled, dtype=dtype):
        yield


def gpu_mem_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1024**2


def gpu_mem_total_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1024**2


def free_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def assert_on_device(t: torch.Tensor, device: str, name: str = "tensor") -> None:
    """Fail fast if a tensor drifted to the wrong device."""
    expected = torch.device(device)
    if t.device != expected:
        raise RuntimeError(
            f"{name} is on {t.device}, expected {expected}.  "
            "A previous op must have leaked a CPU allocation."
        )
