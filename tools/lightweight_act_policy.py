"""Lightweight state + ArUco-pose ACT fallback policy (CPU/GPU agnostic, zero image-domain sensitivity)."""

from __future__ import annotations

import torch
import torch.nn as nn


class LightweightPoseACT(nn.Module):
    """Maps (6D follower_state + 6D source/target cube relative pose) -> (chunk_size x 6) actions."""

    def __init__(self, obs_dim: int = 12, chunk_size: int = 20, act_dim: int = 6, hidden: int = 256):
        super().__init__()
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, chunk_size * act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).view(-1, self.chunk_size, self.act_dim)
