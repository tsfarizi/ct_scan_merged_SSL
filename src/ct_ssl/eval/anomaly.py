from __future__ import annotations

from typing import Optional

import numpy as np
import torch


class AnomalyScorer:

    def __init__(self, eps: float = 1e-6, max_components: Optional[int] = None) -> None:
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

    def fit(self, train_feats: torch.Tensor) -> None:
        train_feats = train_feats.float()
        N, D = train_feats.shape

        self._feature_norm_mean = train_feats.mean(dim=0)
        self._feature_norm_std = train_feats.std(dim=0).clamp(min=1e-6)

        normalized_feats = (train_feats - self._feature_norm_mean) / self._feature_norm_std

        target_dim = self.max_components if self.max_components else min(N - 1, D, 128)

        self.pca_mean = normalized_feats.mean(dim=0)
        centered = normalized_feats - self.pca_mean

        U, S, Vh = torch.linalg.svd(centered, full_matrices=False)

        self.pca_components = Vh[:target_dim]

        projected = centered @ self.pca_components.T

        self.mu = projected.mean(dim=0)
        centered_proj = projected - self.mu
        cov = (centered_proj.t() @ centered_proj) / max(1, N - 1)

        cov_reg = cov + self.eps * torch.eye(target_dim, device=cov.device, dtype=cov.dtype)

        self.inv_cov = torch.linalg.pinv(cov_reg, hermitian=True)

        with torch.no_grad():
            scores = self._mahalanobis(normalized_feats)
        self.train_scores = scores.cpu().numpy()

        p95_score = float(np.percentile(self.train_scores, 95))

        self._sigmoid_center = p95_score

        max_train_score = float(np.max(self.train_scores))
        score_range = max_train_score - p95_score

        self._sigmoid_scale = max(score_range * 0.5, p95_score * 0.3, 0.1)

    def _mahalanobis(self, feats: torch.Tensor) -> torch.Tensor:
        centered = feats - self.pca_mean
        projected = centered @ self.pca_components.T

        d = projected - self.mu
        m = torch.einsum("bd,de,be->b", d, self.inv_cov, d)
        return torch.sqrt(torch.clamp(m, min=0.0))

    def raw_score(self, feats: torch.Tensor) -> np.ndarray:
        feats = feats.float()
        normalized_feats = (feats - self._feature_norm_mean) / self._feature_norm_std

        with torch.no_grad():
            return self._mahalanobis(normalized_feats).cpu().numpy()

    def anomaly_index(self, feats: torch.Tensor) -> np.ndarray:
        raw = self.raw_score(feats)
        z = (raw - self._sigmoid_center) / self._sigmoid_scale

        result = np.zeros_like(z)
        pos_mask = z >= 0
        neg_mask = ~pos_mask
        result[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))
        exp_z = np.exp(z[neg_mask])
        result[neg_mask] = exp_z / (1.0 + exp_z)
        return result
