"""Continuous Anomaly Index based on Mahalanobis distance to a healthy baseline."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


class AnomalyScorer:
    """Fit a healthy baseline (μ, Σ) on training embeddings and score queries.
    
    Uses robust Ridge-regularized Mahalanobis distance with dynamic sigmoid
    calibration to prevent score saturation on out-of-distribution samples.
    
    Key features:
    - Ridge regularization: Σ_reg = Σ + εI (ε = 1e-6) for numerical stability
    - Dynamic calibration using median and MAD/P95 to prevent saturation
    - Single-view domain adaptation via feature normalization
    - Numerically stable sigmoid implementation
    """

    def __init__(self, eps: float = 1e-6, max_components: Optional[int] = None) -> None:
        """Initialize AnomalyScorer.
        
        Args:
            eps: Ridge regularization factor for covariance matrix. Default 1e-6.
            max_components: Max dimensions for PCA. If None, use min(N-1, D).
        """
        self.eps = eps
        self.max_components = max_components
        self.mu: Optional[torch.Tensor] = None
        self.pca_components: Optional[torch.Tensor] = None
        self.pca_mean: Optional[torch.Tensor] = None
        self.inv_cov: Optional[torch.Tensor] = None
        self.train_scores: Optional[np.ndarray] = None
        self._sigmoid_center: float = 0.0
        self._sigmoid_scale: float = 1.0
        self._feature_norm_mean: Optional[torch.Tensor] = None
        self._feature_norm_std: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ #
    def fit(self, train_feats: torch.Tensor) -> None:
        """Fit the anomaly scorer on training embeddings.
        
        Implements robust Ridge-regularized Mahalanobis distance with dynamic
        sigmoid calibration using empirical robust statistics (median, MAD, P95).
        
        Args:
            train_feats: (N, D) tensor of healthy/training embeddings.
        """
        train_feats = train_feats.float()
        N, D = train_feats.shape
        
        # Step 1: Feature normalization for single-view domain adaptation
        # Store training statistics to normalize single-view inputs
        self._feature_norm_mean = train_feats.mean(dim=0)
        self._feature_norm_std = train_feats.std(dim=0).clamp(min=1e-6)
        
        # Normalize features to zero mean, unit variance
        normalized_feats = (train_feats - self._feature_norm_mean) / self._feature_norm_std
        
        # Step 2: PCA dimensionality reduction for numerical stability
        target_dim = self.max_components if self.max_components else min(N - 1, D, 128)
        
        self.pca_mean = normalized_feats.mean(dim=0)
        centered = normalized_feats - self.pca_mean
        
        # SVD for PCA (numerically stable)
        U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        
        # Keep top components
        self.pca_components = Vh[:target_dim]  # (target_dim, D)
        
        # Project to lower dimensions
        projected = centered @ self.pca_components.T  # (N, target_dim)
        
        # Step 3: Compute covariance in reduced space with Ridge regularization
        self.mu = projected.mean(dim=0)
        centered_proj = projected - self.mu
        cov = (centered_proj.t() @ centered_proj) / max(1, N - 1)
        
        # Ridge regularization: Σ_reg = Σ + εI
        # This ensures numerical stability and prevents singularity
        cov_reg = cov + self.eps * torch.eye(target_dim, device=cov.device, dtype=cov.dtype)
        
        # Use pseudo-inverse for robust inversion (handles near-singular cases)
        self.inv_cov = torch.linalg.pinv(cov_reg, hermitian=True)

        # Step 4: Compute training scores and calibrate sigmoid dynamically
        with torch.no_grad():
            scores = self._mahalanobis(normalized_feats)
        self.train_scores = scores.cpu().numpy()
        
        # Robust sigmoid calibration using median and MAD/P95
        # This prevents saturation by ensuring proper scaling
        median_score = float(np.median(self.train_scores))
        mad_score = float(np.median(np.abs(self.train_scores - median_score)))
        p95_score = float(np.percentile(self.train_scores, 95))
        p99_score = float(np.percentile(self.train_scores, 99))
        
        # Set sigmoid center at median
        self._sigmoid_center = median_score
        
        # Dynamic scale calculation to prevent saturation:
        # Use the larger of MAD-based or percentile-based estimates
        # Multiply by safety factor (2.0) to ensure OOD samples don't saturate
        mad_scale = mad_score * 1.4826 * 2.0  # MAD to std equivalent, with safety margin
        p95_scale = (p95_score - median_score) * 2.0  # Distance to P95, with margin
        p99_scale = (p99_score - median_score) * 1.5  # Distance to P99, with margin
        
        # Use the maximum to ensure sufficient scale for OOD samples
        self._sigmoid_scale = max(mad_scale, p95_scale, p99_scale, 0.1)  # minimum 0.1

    # ------------------------------------------------------------------ #
    def _mahalanobis(self, feats: torch.Tensor) -> torch.Tensor:
        """Compute Mahalanobis distance in PCA-reduced space."""
        # Project to PCA space
        centered = feats - self.pca_mean
        projected = centered @ self.pca_components.T  # (B, target_dim)
        
        # Compute Mahalanobis distance
        d = projected - self.mu
        m = torch.einsum("bd,de,be->b", d, self.inv_cov, d)
        return torch.sqrt(torch.clamp(m, min=0.0))

    def raw_score(self, feats: torch.Tensor) -> np.ndarray:
        """Compute raw Mahalanobis distance scores."""
        # Apply feature normalization for single-view domain adaptation
        feats = feats.float()
        normalized_feats = (feats - self._feature_norm_mean) / self._feature_norm_std
        
        with torch.no_grad():
            return self._mahalanobis(normalized_feats).cpu().numpy()

    def anomaly_index(self, feats: torch.Tensor) -> np.ndarray:
        """Return a value in [0, 1] for each feature vector (higher = more anomalous).
        
        Uses numerically stable sigmoid to prevent overflow and saturation.
        """
        raw = self.raw_score(feats)
        z = (raw - self._sigmoid_center) / self._sigmoid_scale
        
        # Numerically stable sigmoid implementation
        # For z >= 0: 1 / (1 + exp(-z))
        # For z < 0: exp(z) / (1 + exp(z))
        result = np.zeros_like(z)
        pos_mask = z >= 0
        neg_mask = ~pos_mask
        result[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
        exp_z = np.exp(z[neg_mask])
        result[neg_mask] = exp_z / (1.0 + exp_z)
        return result
