"""Rule-based zero-shot semantic classifier.

Combines the global anomaly index with a local ROI-vs-base intensity
contrast derived from the anomaly heatmap.  Returns one of four
clinical labels:

    "Normal"     — within the healthy baseline cluster
    "Hemoragik"  — hyperdense ROI (bright region, suggestive of bleed)
    "Iskemik"    — hypodense ROI  (dark region, suggestive of infarct)
    "Tidak Layak"— blank slice or extreme outlier

The thresholds live in :class:`ClassificationConfig` and are calibrated
on the brain-windowed [0, 1] intensity range produced by
``data.transforms.to_tensor_with_window``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------- #
# Configuration                                                          #
# --------------------------------------------------------------------- #


@dataclass
class ClassificationConfig:
    # --- "Tidak Layak" gates (checked first) ---
    blank_variance_threshold: float = 0.003
    """Variance of the de-normalized image below which the slice is
    considered blank or near-uniform."""

    extreme_outlier_index: float = 0.99
    """Anomaly index above which the case is treated as a Mahalanobis
    outlier regardless of the visual content.  Set to the ~top-1% of
    the calibrated baseline distribution."""

    # --- "Normal" gate ---
    normal_index_threshold: float = 0.40
    """Anomaly index below which the case is considered architecturally
    consistent with the healthy baseline."""

    # --- Hemoragik vs Iskemik ROI logic ---
    roi_percentile: float = 85.0
    """Top X% of heatmap values define the high-anomaly ROI."""

    base_percentile: float = 50.0
    """Bottom X% of heatmap values define the low-anomaly baseline."""

    delta_bright: float = 0.10
    """M_ROI − M_Base above this triggers 'Hemoragik'."""

    delta_dark: float = 0.10
    """M_Base − M_ROI above this triggers 'Iskemik' (i.e. delta < −this)."""

    min_roi_pixels: int = 32
    """ROI must contain at least this many pixels (in 224×224 space)
    for a Hemoragik / Iskemik decision.  Smaller ROIs fall through to
    'Normal' to avoid noise-driven false positives."""

    # --- ImageNet stats used to de-normalize the preprocessed tensor ---
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # --- Heatmap upsampling size ---
    target_size: int = 224


# --------------------------------------------------------------------- #
# Public API                                                             #
# --------------------------------------------------------------------- #


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    """Higher is more confident, in [0, 1]."""

    roi_intensity: Optional[float] = None
    base_intensity: Optional[float] = None
    delta: Optional[float] = None

    roi_bbox: Optional[Tuple[int, int, int, int]] = None
    """(x_min, y_min, x_max, y_max) in pixel coords of the axial view, or
    None for 'Tidak Layak'/'Normal'."""

    extra: dict = None
    
    tidak_layak_reasoning: Optional[TidakLayakReasoning] = None
    """Structured reasoning for 'Tidak Layak' classifications."""

    def __repr__(self) -> str:
        return f"ClassificationResult({self.label}, {self.confidence:.3f})"


@dataclass
class TidakLayakReasoning:
    """Structured reasoning for 'Tidak Layak' classification decisions.
    
    Provides explicit, auditable reasoning when a sample is classified
    as 'Tidak Layak' (not suitable for analysis), capturing the specific
    failure mode and diagnostic metrics.
    """
    failure_mode: str
    """Either 'blank_image' or 'extreme_outlier'."""
    
    primary_metric: float
    """The metric that triggered the failure (variance or anomaly_index)."""
    
    threshold: float
    """The threshold that was violated."""
    
    margin: float
    """How far the metric was from the threshold (positive = violated)."""
    
    confidence: float
    """Confidence in the 'Tidak Layak' decision."""
    
    details: Optional[Dict[str, Any]] = None
    """Additional diagnostic information."""
    
    def __repr__(self) -> str:
        return (
            f"TidakLayakReasoning(mode={self.failure_mode}, "
            f"metric={self.primary_metric:.4f}, "
            f"threshold={self.threshold:.4f}, "
            f"margin={self.margin:+.4f})"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert reasoning to dictionary for serialization."""
        return {
            "failure_mode": self.failure_mode,
            "primary_metric": self.primary_metric,
            "threshold": self.threshold,
            "margin": self.margin,
            "confidence": self.confidence,
            "details": self.details,
        }


# ImageNet mean/std buffers, lazy-initialised on first call.
_MEAN_CACHE: Optional[torch.Tensor] = None
_STD_CACHE: Optional[torch.Tensor] = None


def _mean_std(cfg: ClassificationConfig, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    global _MEAN_CACHE, _STD_CACHE
    if _MEAN_CACHE is None or _MEAN_CACHE.device.type != device:
        _MEAN_CACHE = torch.tensor(cfg.imagenet_mean, device=device).view(3, 1, 1)
        _STD_CACHE = torch.tensor(cfg.imagenet_std, device=device).view(3, 1, 1)
    return _MEAN_CACHE, _STD_CACHE


def _denormalize(t: torch.Tensor, cfg: ClassificationConfig) -> torch.Tensor:
    """Convert (3, H, W) ImageNet-normalised tensor to (H, W) grayscale in
    the original [0, 1] brain-windowed intensity range."""
    mean, std = _mean_std(cfg, device=str(t.device))
    orig = t * std + mean  # (3, H, W) in [0, 1]
    orig = orig.clamp(0.0, 1.0).mean(dim=0)  # (H, W)
    return orig


def _upsample_heatmap(
    heatmap: np.ndarray, target_hw: Tuple[int, int]
) -> np.ndarray:
    """Bilinearly upsample a (7, 7) heatmap to (H, W)."""
    if heatmap.shape == target_hw:
        return heatmap
    t = torch.from_numpy(heatmap).float()[None, None]
    t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def _bbox_of_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (x_min, y_min, x_max, y_max) of True pixels."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# --------------------------------------------------------------------- #
# Main entrypoint                                                        #
# --------------------------------------------------------------------- #


def classify_tuple(
    image_tensors: torch.Tensor,
    anomaly_index: float,
    heatmap_grid: np.ndarray,
    cfg: Optional[ClassificationConfig] = None,
) -> ClassificationResult:
    """Zero-shot semantic classification of a single tuple.

    Parameters
    ----------
    image_tensors
        Either ``(V, 3, H, W)`` (the full tuple) or ``(3, H, W)``
        (a single view).  Must be the **preprocessed** tensor that was
        fed to the SSL model (ImageNet-normalised, brain-windowed).
    anomaly_index
        Scalar in [0, 1] from :class:`AnomalyScorer`.
    heatmap_grid
        ``(7, 7)`` patch-level heatmap or already-upsampled
        ``(H, W)`` heatmap in [0, 1].
    cfg
        Optional :class:`ClassificationConfig`.

    Returns
    -------
    :class:`ClassificationResult`
    """
    if cfg is None:
        cfg = ClassificationConfig()

    # --- 1. Pick the axial view (first view of the tuple) -------------
    if image_tensors.ndim == 4:
        img = image_tensors[0]  # (3, H, W)
    elif image_tensors.ndim == 3:
        img = image_tensors
    else:
        raise ValueError(
            f"image_tensors must be (V, 3, H, W) or (3, H, W); got {tuple(image_tensors.shape)}"
        )

    # --- 2. De-normalize to original [0, 1] brain-windowed intensity ---
    orig = _denormalize(img, cfg)  # (H, W), values in [0, 1]
    H, W = orig.shape
    target_hw = (H, W)
    heatmap = _upsample_heatmap(np.asarray(heatmap_grid, dtype=np.float32), target_hw)

    # --- 3. "Tidak Layak" gate: blank image ---------------------------
    variance = float(orig.var().item())
    if variance < cfg.blank_variance_threshold:
        conf = float(np.clip(1.0 - variance / max(cfg.blank_variance_threshold, 1e-6), 0.0, 1.0))
        reasoning = TidakLayakReasoning(
            failure_mode="blank",
            primary_metric=variance,
            threshold=cfg.blank_variance_threshold,
            margin=cfg.blank_variance_threshold - variance,
            confidence=conf,
        )
        return ClassificationResult(
            label="Tidak Layak",
            confidence=conf,
            extra={**reasoning.to_dict()},
            tidak_layak_reasoning=reasoning,
        )

    # --- 4. "Tidak Layak" gate: extreme Mahalanobis outlier ----------
    if anomaly_index > cfg.extreme_outlier_index:
        conf = float(np.clip((anomaly_index - cfg.extreme_outlier_index) / 0.05, 0.5, 0.99))
        reasoning = TidakLayakReasoning(
            failure_mode="outlier",
            primary_metric=anomaly_index,
            threshold=cfg.extreme_outlier_index,
            margin=anomaly_index - cfg.extreme_outlier_index,
            confidence=conf,
        )
        return ClassificationResult(
            label="Tidak Layak",
            confidence=conf,
            extra={**reasoning.to_dict()},
            tidak_layak_reasoning=reasoning,
        )

    # --- 5. "Normal" gate: low anomaly index --------------------------
    if anomaly_index < cfg.normal_index_threshold:
        # Confidence = how far below the threshold
        margin = (cfg.normal_index_threshold - anomaly_index) / cfg.normal_index_threshold
        conf = float(np.clip(0.5 + margin, 0.5, 0.99))
        return ClassificationResult(
            label="Normal",
            confidence=conf,
            roi_intensity=None,
            base_intensity=None,
            delta=None,
            extra={"anomaly_index": anomaly_index},
        )

    # --- 6. Hemoragik vs Iskemik via ROI-vs-base intensity contrast ---
    roi_thr = float(np.percentile(heatmap, cfg.roi_percentile))
    base_thr = float(np.percentile(heatmap, cfg.base_percentile))
    roi_mask = heatmap >= roi_thr
    base_mask = heatmap <= base_thr

    if not roi_mask.any() or not base_mask.any():
        # Heatmap is too flat to discriminate — fall back to "Normal" with
        # a low confidence so the user knows the result is uncertain.
        return ClassificationResult(
            label="Normal",
            confidence=0.4,
            extra={"reason": "flat_heatmap", "anomaly_index": anomaly_index},
        )

    m_roi = float(orig[roi_mask].mean().item())
    m_base = float(orig[base_mask].mean().item())
    delta = m_roi - m_base
    n_roi = int(roi_mask.sum())

    # Guard against tiny ROIs producing spurious Hemoragik/Iskemik labels
    if n_roi < cfg.min_roi_pixels:
        return ClassificationResult(
            label="Normal",
            confidence=0.4,
            roi_intensity=m_roi,
            base_intensity=m_base,
            delta=delta,
            extra={"reason": "roi_too_small", "n_roi_px": n_roi, "anomaly_index": anomaly_index},
        )

    if delta > cfg.delta_bright:
        # Hyperdense (white) — hemorrhagic
        mag = (delta - cfg.delta_bright) / max(cfg.delta_bright, 1e-6)
        conf = float(np.clip(0.6 + 0.4 * mag / (1.0 + mag), 0.6, 0.99))
        return ClassificationResult(
            label="Hemoragik",
            confidence=conf,
            roi_intensity=m_roi,
            base_intensity=m_base,
            delta=delta,
            roi_bbox=_bbox_of_mask(roi_mask),
            extra={"anomaly_index": anomaly_index},
        )

    if -delta > cfg.delta_dark:  # i.e. delta < -cfg.delta_dark
        # Hypodense (dark) — ischemic
        mag = (-delta - cfg.delta_dark) / max(cfg.delta_dark, 1e-6)
        conf = float(np.clip(0.6 + 0.4 * mag / (1.0 + mag), 0.6, 0.99))
        return ClassificationResult(
            label="Iskemik",
            confidence=conf,
            roi_intensity=m_roi,
            base_intensity=m_base,
            delta=delta,
            roi_bbox=_bbox_of_mask(roi_mask),
            extra={"anomaly_index": anomaly_index},
        )

    # Mid-ground: anomalous but not clearly hyper/hypodense
    return ClassificationResult(
        label="Normal",
        confidence=0.5,
        roi_intensity=m_roi,
        base_intensity=m_base,
        delta=delta,
        extra={"reason": "ambiguous_contrast", "anomaly_index": anomaly_index},
    )
