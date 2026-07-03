"""Full multi-view SSL module: merged backbone + projection + cross-view fusion."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .crossview import CrossViewAttentionFusion
from .merger import MergedResNet


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:  # (B, V, D)
            B, V, D = x.shape
            return self.net(x.reshape(B * V, D)).reshape(B, V, -1)
        return self.net(x)


class MultiViewSSLModule(nn.Module):
    """forward(views) -> dict with 'pooled', 'fused', 'proj' keys."""

    def __init__(
        self,
        backbone: MergedResNet,
        views: List[str],
        hidden_dim: int = 1024,
        proj_dim: int = 256,
        fusion_depth: int = 1,
        fusion_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.views = list(views)
        self.feat_dim = 2048  # ResNet-50 global average pool dim
        self.proj = _MLP(self.feat_dim, hidden_dim, proj_dim)
        self.fusion = CrossViewAttentionFusion(
            dim=self.feat_dim, views=len(views), depth=fusion_depth, heads=fusion_heads, dropout=dropout
        )
        # After fusion we project again for the loss.
        self.post_fuse_proj = nn.Sequential(
            nn.Linear(self.feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    # ------------------------------------------------------------------ #
    def encode_views(self, views: torch.Tensor) -> torch.Tensor:
        """(B, V, 3, H, W) -> (B, V, 2048)."""
        B, V, C, H, W = views.shape
        flat = views.reshape(B * V, C, H, W)
        feats = self.backbone(flat)
        return feats.reshape(B, V, -1)

    def forward(self, views: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.encode_views(views)  # (B, V, D)
        proj = self.proj(feats)  # (B, V, P)
        fused, refined = self.fusion(feats)  # (B, D), (B, V, D)
        fused_proj = self.post_fuse_proj(fused)  # (B, P)
        refined_proj = self.proj(refined)  # (B, V, P)
        return {
            "feats": feats,
            "proj": proj,
            "fused_feats": fused,
            "fused_proj": fused_proj,
            "refined_proj": refined_proj,
        }
