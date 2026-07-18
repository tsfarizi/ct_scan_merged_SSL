from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ClassificationConfig:
    blank_variance_threshold: float = 0.003
    extreme_outlier_index: float = 0.99
    normal_index_threshold: float = 0.40
    roi_percentile: float = 85.0
    base_percentile: float = 50.0
    delta_bright: float = 0.10
    delta_dark: float = 0.10
    min_roi_pixels: int = 32
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    target_size: int = 224


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    roi_intensity: Optional[float] = None
    base_intensity: Optional[float] = None
    delta: Optional[float] = None
    roi_bbox: Optional[Tuple[int, int, int, int]] = None
    extra: dict = None
    tidak_layak_reasoning: Optional[TidakLayakReasoning] = None

    def __repr__(self) -> str:
        return f"ClassificationResult({self.label}, {self.confidence:.3f})"


@dataclass
class TidakLayakReasoning:
    failure_mode: str
    primary_metric: float
    threshold: float
    margin: float
    confidence: float
    details: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        return (
            f"TidakLayakReasoning(mode={self.failure_mode}, "
            f"metric={self.primary_metric:.4f}, "
            f"threshold={self.threshold:.4f}, "
            f"margin={self.margin:+.4f})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "failure_mode": self.failure_mode,
            "primary_metric": self.primary_metric,
            "threshold": self.threshold,
            "margin": self.margin,
            "confidence": self.confidence,
            "details": self.details,
        }


_MEAN_CACHE: Optional[torch.Tensor] = None
_STD_CACHE: Optional[torch.Tensor] = None


def _mean_std(cfg: ClassificationConfig, device: str = "cpu") -> Tuple[torch.Tensor, torch.Tensor]:
    global _MEAN_CACHE, _STD_CACHE
    if _MEAN_CACHE is None or _MEAN_CACHE.device.type != device:
        _MEAN_CACHE = torch.tensor(cfg.imagenet_mean, device=device).view(3, 1, 1)
        _STD_CACHE = torch.tensor(cfg.imagenet_std, device=device).view(3, 1, 1)
    return _MEAN_CACHE, _STD_CACHE


def _denormalize(t: torch.Tensor, cfg: ClassificationConfig) -> torch.Tensor:
    mean, std = _mean_std(cfg, device=str(t.device))
    orig = t * std + mean
    orig = orig.clamp(0.0, 1.0).mean(dim=0)
    return orig


def _upsample_heatmap(
    heatmap: np.ndarray, target_hw: Tuple[int, int]
) -> np.ndarray:
    if heatmap.shape == target_hw:
        return heatmap
    t = torch.from_numpy(heatmap).float()[None, None]
    t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return t[0, 0].numpy()


def _bbox_of_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def classify_tuple(
    image_tensors: torch.Tensor,
    anomaly_index: float,
    heatmap_grid: np.ndarray,
    cfg: Optional[ClassificationConfig] = None,
) -> ClassificationResult:
    if cfg is None:
        cfg = ClassificationConfig()

    if image_tensors.ndim == 4:
        img = image_tensors[0]
    elif image_tensors.ndim == 3:
        img = image_tensors
    else:
        raise ValueError(
            f"image_tensors must be (V, 3, H, W) or (3, H, W); got {tuple(image_tensors.shape)}"
        )

    orig = _denormalize(img, cfg)
    H, W = orig.shape
    target_hw = (H, W)
    heatmap = _upsample_heatmap(np.asarray(heatmap_grid, dtype=np.float32), target_hw)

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

    if anomaly_index < cfg.normal_index_threshold:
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

    roi_thr = float(np.percentile(heatmap, cfg.roi_percentile))
    base_thr = float(np.percentile(heatmap, cfg.base_percentile))
    roi_mask = heatmap >= roi_thr
    base_mask = heatmap <= base_thr

    if not roi_mask.any() or not base_mask.any():
        return ClassificationResult(
            label="Normal",
            confidence=0.4,
            extra={"reason": "flat_heatmap", "anomaly_index": anomaly_index},
        )

    m_roi = float(orig[roi_mask].mean().item())
    m_base = float(orig[base_mask].mean().item())
    delta = m_roi - m_base
    n_roi = int(roi_mask.sum())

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

    if -delta > cfg.delta_dark:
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

    return ClassificationResult(
        label="Normal",
        confidence=0.5,
        roi_intensity=m_roi,
        base_intensity=m_base,
        delta=delta,
        extra={"reason": "ambiguous_contrast", "anomaly_index": anomaly_index},
    )
