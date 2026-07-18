from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class _MHA(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % heads == 0, f"dim {dim} must be divisible by heads {heads}"
        self.heads = heads
        self.dh = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        attn = attn.softmax(dim=-1)
        attn = self.drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.out(out)


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _MHA(dim, heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CrossViewAttentionFusion(nn.Module):

    def __init__(self, dim: int = 2048, views: int = 3, depth: int = 1, heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = dim
        self.views = views
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList(
            [_Block(dim, heads, mlp_ratio=2.0, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, V, D = x.shape
        assert V == self.views, f"expected {self.views} views, got {V}"
        cls = self.cls.expand(B, -1, -1)
        z = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        fused = z[:, 0]
        refined = z[:, 1:]
        return fused, refined
