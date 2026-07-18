from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimCLRProjection(nn.Module):

    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dim: int = 2048,
        out_dim: int = 128,
        n_layers: int = 2,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        assert n_layers in (2, 3), "SimCLRProjection: n_layers must be 2 or 3"
        layers: list[nn.Module] = []
        prev = in_dim
        for i in range(n_layers - 1):
            layers.append(nn.Linear(prev, hidden_dim, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            prev = hidden_dim
        layers.append(nn.Linear(prev, out_dim, bias=False))
        if use_bn:
            layers.append(nn.BatchNorm1d(out_dim))
        self.net = nn.Sequential(*layers)
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])
        z = self.net(x)
        z = F.normalize(z, p=2, dim=-1)
        return z.reshape(*original_shape[:-1], self.out_dim)
