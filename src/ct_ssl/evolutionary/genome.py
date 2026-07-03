"""Genome: a vector of λ values plus mutation/crossover operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch


@dataclass
class Genome:
    vec: np.ndarray  # shape (n_blocks,), values in [0, 1]
    fitness: float = -1.0

    def __post_init__(self) -> None:
        self.vec = np.clip(self.vec.astype(np.float32), 0.0, 1.0)

    @staticmethod
    def random(n_blocks: int, rng: np.random.Generator, lo: float = 0.0, hi: float = 1.0) -> "Genome":
        v = rng.uniform(lo, hi, size=n_blocks).astype(np.float32)
        return Genome(vec=v)

    @staticmethod
    def from_value(n_blocks: int, value: float = 0.5) -> "Genome":
        return Genome(vec=np.full(n_blocks, value, dtype=np.float32))

    def mutate(self, rng: np.random.Generator, sigma: float = 0.15, p: float = 0.2) -> "Genome":
        v = self.vec.copy()
        mask = rng.random(v.shape) < p
        noise = rng.normal(0.0, sigma, size=v.shape).astype(np.float32)
        v = v + mask * noise
        return Genome(vec=np.clip(v, 0.0, 1.0))

    @staticmethod
    def crossover(a: "Genome", b: "Genome", rng: np.random.Generator) -> "Genome":
        # uniform crossover
        mask = rng.random(a.vec.shape) < 0.5
        child = np.where(mask, a.vec, b.vec)
        return Genome(vec=child.astype(np.float32))

    def as_tensor(self, device: str = "cuda") -> torch.Tensor:
        return torch.from_numpy(self.vec.copy()).to(device, non_blocking=True)
