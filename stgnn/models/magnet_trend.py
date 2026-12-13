"""
MaGNet trend predictor for the STGNN pipeline.

Wraps the reference MaGNet architecture (Mamba+MoE+GRU+MHA, 2D feature/node
attention, local/global hypergraph convolutions) for batched trend forecasting.

I/O contract (matches other STGNN predictors):
  - Inputs:  [B, N, W, F]
  - Outputs: [B, N, 2] (signed, H=1) or [B, N, H, 2/4] for horizon / dir_mag

The backbone computation order is unchanged from the reference MaGNet; only the
final FFN is replaced with trend-regression heads (skip + LayerNorm + init)
for fair comparison with GWN/STGAT/DyGraphformer.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections
from stgnn.models.magnet.core import MaGNetBackbone
from stgnn.models.spatial_mode import validate_spatial_mode


class MaGNetTrendPredictor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_nodes: int,
        window_size: int = 21,
        horizon: int = 1,
        slope_mode: str = 'signed',
        dim: int = 64,
        num_MAGE: int = 2,
        num_experts: int = 4,
        num_heads_mha: int = 4,
        num_F2DAttn: int = 1,
        num_channels: int = 8,
        num_heads_CausalMHA: int = 4,
        num_TCH: int = 1,
        TopK: int = 32,
        M1: int = 64,
        num_S2DAttn: int = 1,
        num_GPH: int = 1,
        M2: int = 32,
        dropout: float = 0.1,
        device: str = 'cuda',
        batch_size: int = 32,
        n_epochs: int = 50,
        learning_rate: float = 1e-3,
        spatial_mode: str = 'full',
        **kwargs,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_nodes = int(num_nodes)
        self.window_size = int(window_size)
        self.horizon = int(max(1, horizon))
        self.slope_mode = str(slope_mode)
        self.dropout = float(dropout)
        self.device = device
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.spatial_mode = validate_spatial_mode(spatial_mode)

        tokens = self.num_nodes * self.window_size
        top_k = int(min(max(1, TopK), tokens))

        self.backbone = MaGNetBackbone(
            N=self.num_nodes,
            T=self.window_size,
            F=self.input_dim,
            dim=int(dim),
            num_MAGE=int(num_MAGE),
            num_experts=int(num_experts),
            num_heads_mha=int(num_heads_mha),
            num_F2DAttn=int(num_F2DAttn),
            num_channels=int(num_channels),
            num_heads_CausalMHA=int(num_heads_CausalMHA),
            num_TCH=int(num_TCH),
            TopK=top_k,
            M1=int(M1),
            num_S2DAttn=int(num_S2DAttn),
            num_GPH=int(num_GPH),
            M2=int(M2),
            dropout=self.dropout,
            spatial_mode=self.spatial_mode,
        )

        flat_dim = self.backbone.flat_dim
        h = self.horizon
        self.head_norm = nn.LayerNorm(flat_dim)
        self.slope_skip = nn.Linear(self.input_dim, h)
        self.duration_skip = nn.Linear(self.input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)

        if self.slope_mode == 'dir_mag':
            self.mag_head = nn.Linear(flat_dim, h)
            self.duration_head = nn.Linear(flat_dim, h)
            self.dir_head = nn.Linear(flat_dim, 2 * h)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = nn.Linear(flat_dim, h)
            self.duration_head = nn.Linear(flat_dim, h)
            init_trend_regression_heads(self.slope_head, self.duration_head)

        self._last_spatial_attn: Optional[torch.Tensor] = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(0)
        B, N, W, F_in = inputs.shape
        if N != self.num_nodes:
            raise ValueError(f"num_nodes mismatch: got {N}, expected {self.num_nodes}")
        # MaGNet's backbone is built for a fixed number of steps. A shorter
        # line sequence is left-padded with empty line slots, not calendar days.
        if W < self.window_size:
            inputs = F.pad(inputs, (0, 0, self.window_size - W, 0))
        elif W > self.window_size:
            inputs = inputs[:, :, -self.window_size:, :]
        B, N, W, F_in = inputs.shape
        if F_in != self.input_dim:
            raise ValueError(f"input_dim mismatch: got {F_in}, expected {self.input_dim}")

        last_feat = inputs[:, :, -1, :]
        flat_reprs = []
        spatial_attns = []
        for b in range(B):
            rep, s_attn = self.backbone(inputs[b], return_spatial_attn=True)
            flat_reprs.append(rep)
            if s_attn is not None:
                spatial_attns.append(s_attn)

        if spatial_attns:
            self._last_spatial_attn = torch.stack(spatial_attns, dim=0).mean(dim=0).detach()
        else:
            self._last_spatial_attn = None

        x = torch.stack(flat_reprs, dim=0)
        x = self.head_norm(x)

        H = self.horizon
        if self.slope_mode == 'dir_mag':
            mag = self.mag_head(x) + self.slope_skip(last_feat)
            dur = self.duration_head(x) + self.duration_skip(last_feat)
            dir_logits = self.dir_head(x).view(B, N, H, 2)
            predictions = torch.cat(
                [mag.unsqueeze(-1), dur.unsqueeze(-1), dir_logits], dim=-1
            )
        else:
            slope = self.slope_head(x) + self.slope_skip(last_feat)
            duration = self.duration_head(x) + self.duration_skip(last_feat)
            predictions = torch.stack([slope, duration], dim=-1)

        if H == 1:
            predictions = predictions[:, :, 0, :]
        return predictions

    def get_learned_adjacency(self):
        """Spatial node attention from the last forward pass (N x N proxy graph)."""
        if self.spatial_mode == 'temporal_only':
            return None
        if self._last_spatial_attn is None:
            return None
        adj = self._last_spatial_attn
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            return None
        row_sum = adj.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return (adj / row_sum).cpu().numpy().astype(np.float32)
