"""Anomaly heatmap: project per-patch deviances back to 2D pixel space."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .anomaly import AnomalyScorer


class HeatmapProjector:
    """Build a (H, W) anomaly heatmap for a 2D slice using patch-level scores."""

    def __init__(self, scorer: AnomalyScorer, grid: int = 7) -> None:
        self.scorer = scorer
        self.grid = grid

    def to_pixel(
        self,
        patch_feats: torch.Tensor,  # (grid, grid, D)
        target_hw: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """Return a (H, W) heatmap in [0, 1]."""
        g, _, D = patch_feats.shape
        flat = patch_feats.reshape(g * g, D)
        scores = self.scorer.raw_score(flat).reshape(g, g)
        # Normalise per-image
        s = scores - scores.min()
        if s.max() > 0:
            s = s / s.max()
        # Bilinear upsample to target on the same device as the input,
        # then move to CPU only for the final numpy() conversion.
        t = torch.from_numpy(s).float()[None, None].to(patch_feats.device, non_blocking=True)
        t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
        return t[0, 0].cpu().numpy()
