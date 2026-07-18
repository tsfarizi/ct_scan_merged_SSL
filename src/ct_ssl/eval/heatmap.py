from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .anomaly import AnomalyScorer


class HeatmapProjector:

    def __init__(self, scorer: AnomalyScorer, grid: int = 7) -> None:
        self.scorer = scorer
        self.grid = grid

    def to_pixel(
        self,
        patch_feats: torch.Tensor,
        target_hw: Tuple[int, int] = (224, 224),
        original_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> np.ndarray:
        g, _, D = patch_feats.shape
        flat = patch_feats.reshape(g * g, D)
        scores = self.scorer.raw_score(flat).reshape(g, g)
        s = scores - scores.min()
        if s.max() > 0:
            s = s / s.max()
        t = torch.from_numpy(s).float()[None, None].to(patch_feats.device, non_blocking=True)
        t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
        heatmap = t[0, 0].cpu().numpy()

        if original_image is not None:
            heatmap = self._apply_background_mask(heatmap, original_image)

        return heatmap

    def _apply_background_mask(
        self,
        heatmap: np.ndarray,
        original_image: Union[np.ndarray, torch.Tensor],
    ) -> np.ndarray:
        if isinstance(original_image, torch.Tensor):
            img = original_image.cpu().numpy()
        else:
            img = original_image

        if img.ndim == 3:
            img = img.mean(axis=-1)

        background_mask = img == 0

        from scipy.ndimage import binary_dilation
        background_mask_dilated = binary_dilation(background_mask, iterations=1)

        foreground_mask = ~background_mask_dilated

        masked_heatmap = heatmap * foreground_mask.astype(heatmap.dtype)

        return masked_heatmap
