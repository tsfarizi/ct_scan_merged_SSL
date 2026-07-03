"""Anomaly heatmap: project per-patch deviances back to 2D pixel space."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .anomaly import AnomalyScorer


class HeatmapProjector:
    """Build a (H, W) anomaly heatmap for a 2D slice using patch-level scores.
    
    Supports optional background masking to zero out anomaly scores in
    black background regions (pixel intensity == 0), preventing false
    positives outside the brain anatomy.
    """

    def __init__(self, scorer: AnomalyScorer, grid: int = 7) -> None:
        self.scorer = scorer
        self.grid = grid

    def to_pixel(
        self,
        patch_feats: torch.Tensor,  # (grid, grid, D)
        target_hw: Tuple[int, int] = (224, 224),
        original_image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> np.ndarray:
        """Return a (H, W) heatmap in [0, 1].
        
        Parameters
        ----------
        patch_feats : torch.Tensor
            Feature tensor of shape (grid, grid, D) from the penultimate layer.
        target_hw : Tuple[int, int]
            Target output dimensions (H, W).
        original_image : np.ndarray or torch.Tensor, optional
            Original image of shape (H, W) or (H, W, C) used to create a
            background mask. Pixels with intensity == 0 are treated as
            background and their heatmap values are zeroed out. If None,
            no masking is applied (backward compatible behavior).
        
        Returns
        -------
        np.ndarray
            Heatmap of shape target_hw with values in [0, 1]. If original_image
            is provided, background regions are masked to 0.
        """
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
        heatmap = t[0, 0].cpu().numpy()
        
        # Apply background masking if original image is provided
        if original_image is not None:
            heatmap = self._apply_background_mask(heatmap, original_image)
        
        return heatmap
    
    def _apply_background_mask(
        self,
        heatmap: np.ndarray,
        original_image: Union[np.ndarray, torch.Tensor],
    ) -> np.ndarray:
        """Zero out heatmap values where the original image has black background.
        
        Implements strict background masking: any pixel with intensity == 0
        (absolute black) is treated as background and zeroed out. A 1-pixel
        safety margin is applied to prevent ROI boundary leakage.
        
        Parameters
        ----------
        heatmap : np.ndarray
            Upsampled heatmap of shape (H, W) with values in [0, 1].
        original_image : np.ndarray or torch.Tensor
            Original image of shape (H, W) or (H, W, C).
        
        Returns
        -------
        np.ndarray
            Masked heatmap with background regions set to 0.
        """
        # Convert to numpy if needed
        if isinstance(original_image, torch.Tensor):
            img = original_image.cpu().numpy()
        else:
            img = original_image
        
        # Handle multi-channel images by taking the mean across channels
        if img.ndim == 3:
            img = img.mean(axis=-1)
        
        # Strict background mask: pixel intensity == 0 (absolute black)
        # Use exact zero comparison for absolute black background detection
        background_mask = img == 0
        
        # Apply 1-pixel safety margin to prevent boundary leakage
        # Dilate the background mask by 1 pixel using morphological operation
        from scipy.ndimage import binary_dilation
        background_mask_dilated = binary_dilation(background_mask, iterations=1)
        
        # Create foreground mask (inverse of dilated background)
        foreground_mask = ~background_mask_dilated
        
        # Apply mask: zero out background regions
        masked_heatmap = heatmap * foreground_mask.astype(heatmap.dtype)
        
        return masked_heatmap
