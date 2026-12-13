"""
STGAT trend predictor (PyTorch-Geometric, paper-faithful adaptation).

This wraps the original authors' STGAT architecture (`models/stgat.py`:
GLU `TemporalConv` + a residual `GATConv` stack with parallel temporal/spatial
branches + temporal fusion + node-wise BatchNorm) and adapts it for next-trend
prediction.

Adaptations vs. the original paper code:
  - I/O: accepts a dense windowed tensor [B, N, W, F] and returns per-node trend
    parameters [B, N, 2] (signed) or [B, N, 4] (dir_mag), instead of consuming a
    torch_geometric `Data` object and emitting a flat per-stock vector.
  - Graph: built internally from the windowed series (correlation) blended with a
    learnable adaptive adjacency (and an optional industry prior), then converted
    to a sparse, top-k `edge_index`/`edge_weight` and fed to `GATConv` exactly as
    in the paper (edge_dim=1). This keeps `get_learned_adjacency()` meaningful for
    the adjacency/centrality plots in `stgnn_main.py`.
  - Final flatten+FC regression head is replaced by per-node dual-output heads.

Requires `torch_geometric` (tested with PyG 2.0.4 on torch 1.9.1).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cuda_libpath import require_conda_cuda_libraries

require_conda_cuda_libraries()
from torch_geometric.nn import GATConv  # noqa: E402  # after CUDA runtime preload

from stgnn.models.spatial_mode import validate_spatial_mode
from stgnn.models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections


class TemporalConv(nn.Module):
    """
    GLU-gated temporal convolution (paper STGAT `TemporalConv`).
    Input and output are laid out as [B, T, N, C] -> [B, T, N, C_out].
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0.5):
        super().__init__()
        padding = (0, kernel_size // 2)
        self.conv_1 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=padding)
        self.conv_2 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=padding)
        self.conv_3 = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=padding)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, N, C] -> [B, C, N, T] for Conv2d over the time axis.
        x = x.permute(0, 3, 2, 1)
        p = self.conv_1(x)
        q = torch.sigmoid(self.conv_2(x))
        h = F.relu(p * q + self.conv_3(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return h.permute(0, 3, 2, 1)  # [B, T, N, C_out]


class GAT(nn.Module):
    """
    Residual GAT stack (paper STGAT `GAT`), adapted to take tensors directly
    instead of a torch_geometric `Data` object.

    x: [num_nodes_total, in_feat]  (num_nodes_total = B * N for a batched graph)
    returns: [num_nodes_total, hidden_channels]
    """

    def __init__(self, in_feat: int, hidden_channels: int, heads: int, num_layers: int, dropout: float = 0.5):
        super().__init__()
        self.num_layers = max(1, int(num_layers))
        self.dropout = float(dropout)

        self.conv_0 = GATConv(
            in_feat, hidden_channels, heads=heads, concat=True,
            dropout=dropout, add_self_loops=True, edge_dim=1, fill_value=0.0, bias=True,
        )
        self.bn_0 = nn.BatchNorm1d(hidden_channels * heads)

        self.layers = nn.ModuleList([
            GATConv(
                in_feat if i == 0 else hidden_channels * heads,
                hidden_channels, heads=heads, concat=True,
                dropout=dropout, add_self_loops=True, edge_dim=1, fill_value=0.0,
            )
            for i in range(self.num_layers)
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(hidden_channels * heads) for _ in range(self.num_layers)
        ])

        self.fc = nn.Linear(hidden_channels * heads, hidden_channels)
        self.activation = F.relu

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        x_0 = self.activation(self.bn_0(self.conv_0(x, edge_index, edge_weight)))

        for i in range(self.num_layers - 1):
            x = self.layers[i](x, edge_index, edge_weight)
            x = self.bns[i](x)
            x = self.activation(x)
            x = F.dropout(x, self.dropout, training=self.training)

        x = self.layers[self.num_layers - 1](x, edge_index, edge_weight)
        x = x + x_0  # residual from conv_0
        x = self.bns[self.num_layers - 1](x)
        x = self.activation(x)
        x = self.fc(x)
        x = F.dropout(x, self.dropout, training=self.training)
        return x  # [num_nodes_total, hidden_channels]


class STGATTrendPredictor(nn.Module):
    """
    STGAT-based trend predictor.
      - Inputs:  [B, N, W, F]
      - Outputs: [B, N, 2] for signed, [B, N, 4] for dir_mag ([mag, dur, dir_logits(2)])
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_nodes: int,
        hidden_channels: int = 128,
        out_channels: int = 128,
        heads: int = 3,
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.5,
        learning_rate: float = 1e-3,
        device: str = "cuda",
        batch_size: int = 256,
        n_epochs: int = 50,
        slope_mode: str = "signed",
        horizon: int = 1,
        industry_alpha: float = 0.0,
        adapt_adj: bool = True,
        adaptive_weight: float = 1.0,
        graph_top_k: int = 10,
        industry_adj=None,
        window_size: int = 21,
        spatial_mode: str = "full",
        **kwargs,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.num_nodes = int(num_nodes)
        self.window_size = int(window_size)
        self.horizon = int(max(1, horizon))
        self.hidden_channels = int(hidden_channels)
        self.out_channels = int(out_channels)
        self.heads = int(heads)
        self.num_layers = int(num_layers)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.slope_mode = slope_mode
        self.spatial_mode = validate_spatial_mode(spatial_mode)
        # Stored for parity with other wrappers; consumed by the walk-forward harness.
        self.learning_rate = learning_rate
        self.device_str = device
        self.batch_size = batch_size
        self.n_epochs = n_epochs

        self.industry_alpha = float(industry_alpha)
        self.adapt_adj = bool(adapt_adj)
        self.adaptive_weight = float(adaptive_weight)
        self.graph_top_k = int(graph_top_k)
        self.corr_eps = 1e-6

        # Learnable adaptive adjacency (low-rank), blended with correlation/industry.
        self.nodevec1 = nn.Parameter(torch.empty(self.num_nodes, 16))
        self.nodevec2 = nn.Parameter(torch.empty(16, self.num_nodes))
        nn.init.xavier_uniform_(self.nodevec1)
        nn.init.xavier_uniform_(self.nodevec2)
        if industry_adj is None:
            industry_adj_t = torch.eye(self.num_nodes, dtype=torch.float32)
        else:
            industry_adj_t = torch.as_tensor(industry_adj, dtype=torch.float32)
            if tuple(industry_adj_t.shape) != (self.num_nodes, self.num_nodes):
                raise ValueError(
                    f"industry_adj must be [{self.num_nodes},{self.num_nodes}], got {tuple(industry_adj_t.shape)}"
                )
        self.register_buffer("industry_adj", industry_adj_t)
        self._last_graph = None

        # Temporal branch + residual projection.
        self.tcn_1 = TemporalConv(self.input_dim, self.hidden_channels, kernel_size=kernel_size, dropout=dropout)
        self.tcn_2 = TemporalConv(self.hidden_channels, self.out_channels, kernel_size=kernel_size, dropout=dropout)
        self.linear_residual = nn.Linear(self.input_dim, self.hidden_channels)
        self.bn = nn.BatchNorm2d(self.num_nodes)

        # Spatial GAT branches ("t" and "s"); built eagerly so optimizers/checkpoints see all params.
        self.gat_t = GAT(
            self.window_size, self.hidden_channels, self.heads, self.num_layers, dropout=self.dropout,
        )
        self.gat_s = GAT(
            self.window_size, self.hidden_channels, self.heads, self.num_layers, dropout=self.dropout,
        )

        self.fuse_proj = nn.Linear(self.out_channels, self.out_channels)
        self.head_norm = nn.LayerNorm(self.out_channels)
        h = self.horizon
        # Direct skip from last window step (strong gradient path for trend targets).
        self.slope_skip = nn.Linear(self.input_dim, h)
        self.duration_skip = nn.Linear(self.input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)
        if self.slope_mode == "dir_mag":
            self.mag_head = nn.Linear(self.out_channels, h)
            self.duration_head = nn.Linear(self.out_channels, h)
            self.dir_head = nn.Linear(self.out_channels, 2 * h)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = nn.Linear(self.out_channels, h)
            self.duration_head = nn.Linear(self.out_channels, h)
            init_trend_regression_heads(self.slope_head, self.duration_head)

    def _adaptive_adj(self) -> torch.Tensor:
        return F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)

    def _build_graph(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, N, W, F]; use the primary channel for correlation.
        series = inputs[..., 0]
        series = series - series.mean(dim=2, keepdim=True)
        std = series.std(dim=2, unbiased=False, keepdim=True) + self.corr_eps
        z = series / std
        corr_b = torch.bmm(z, z.transpose(1, 2)) / max(1, z.shape[2])  # [B, N, N]
        corr = torch.clamp(corr_b.mean(dim=0), min=0.0)                # [N, N]
        industry = self.industry_adj.to(inputs.device, dtype=inputs.dtype)
        base = self.industry_alpha * industry + (1.0 - self.industry_alpha) * corr
        base = torch.clamp(base, min=0.0)
        if self.adapt_adj:
            adp = self._adaptive_adj().to(inputs.device, dtype=inputs.dtype)
            base = (1.0 - self.adaptive_weight) * base + self.adaptive_weight * adp
        base = base / (base.sum(dim=1, keepdim=True) + self.corr_eps)
        self._last_graph = base.detach()
        return base

    def _adj_to_batched_edges(self, A: torch.Tensor, bsz: int, device: torch.device):
        """
        Convert a dense [N, N] adjacency into a sparse, top-k edge set, replicated
        across `bsz` disjoint graphs (block-diagonal batching for GATConv).
        Edges flow neighbor -> node i (source_to_target), so node i attends to its
        strongest neighbors. Returns (edge_index [2, E_b], edge_weight [E_b, 1]).
        """
        n = A.shape[0]
        k = max(1, min(self.graph_top_k, n))
        topv, topi = torch.topk(A, k=k, dim=1)        # [N, k]
        node_i = torch.arange(n, device=device).view(n, 1).repeat(1, k).reshape(-1)
        neigh_j = topi.reshape(-1).clamp(0, n - 1)
        # Keep full top-k structure; dropping w<=0 can yield empty edge sets that
        # crash GATConv/torch_scatter CUDA kernels with edge_dim=1.
        w = topv.reshape(-1).clamp(min=0.0)
        if node_i.numel() == 0:
            node_i = torch.arange(n, device=device)
            neigh_j = node_i.clone()
            w = torch.ones(n, device=device)

        offsets = (torch.arange(bsz, device=device) * n).view(bsz, 1)
        i_b = (node_i.unsqueeze(0) + offsets).reshape(-1)
        j_b = (neigh_j.unsqueeze(0) + offsets).reshape(-1)
        # source = neighbor j, target = node i
        edge_index = torch.stack([j_b, i_b], dim=0).long()
        edge_weight = w.unsqueeze(0).expand(bsz, -1).reshape(-1, 1)  # [E_b, 1]
        return edge_index, edge_weight

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, N, W, F]
        bsz, n_nodes, win, feat = inputs.shape
        if n_nodes != self.num_nodes:
            raise ValueError(f"num_nodes mismatch: got {n_nodes}, expected {self.num_nodes}")
        if self.spatial_mode == "temporal_only":
            g_fused = None
            self._last_graph = None
        else:
            device = inputs.device
            A = self._build_graph(inputs)
            edge_index, edge_weight = self._adj_to_batched_edges(A, bsz, device)
            edge_weight = edge_weight.to(inputs.dtype)

            # Spatial branches read a fixed-length series. When the batch is a
            # line sequence shorter than the constructor window, left-pad empty
            # line slots so the existing GAT width still matches.
            t_series = inputs[..., 0]
            s_idx = 1 if feat > 1 else 0
            s_series = inputs[..., s_idx]
            if win < self.window_size:
                pad = self.window_size - win
                t_series = F.pad(t_series, (pad, 0))
                s_series = F.pad(s_series, (pad, 0))
            elif win > self.window_size:
                t_series = t_series[..., -self.window_size:]
                s_series = s_series[..., -self.window_size:]
            t_series = t_series.reshape(bsz * n_nodes, self.window_size)
            s_series = s_series.reshape(bsz * n_nodes, self.window_size)
            g_t = self.gat_t(t_series, edge_index, edge_weight).view(
                bsz, n_nodes, self.hidden_channels
            )
            g_s = self.gat_s(s_series, edge_index, edge_weight).view(
                bsz, n_nodes, self.hidden_channels
            )
            g_fused = (g_t + g_s).unsqueeze(1)

        # Temporal branch + residual fusion.
        x_t = inputs.permute(0, 2, 1, 3).contiguous()           # [B, W, N, F]
        r = F.relu(self.linear_residual(x_t))                   # [B, W, N, hidden]
        r = F.dropout(r, p=self.dropout, training=self.training)
        x_temp = self.tcn_1(x_t)                                # [B, W, N, hidden]
        fusion = r if g_fused is None else r + g_fused
        x = torch.cat([x_temp, fusion], dim=1)                  # [B, 2W, N, hidden]
        x = self.tcn_2(x)                                       # [B, 2W, N, out]

        # Node-wise BatchNorm (paper layout), then pool over time.
        x = x.permute(0, 2, 1, 3).contiguous()                  # [B, N, 2W, out]
        x = self.bn(x)
        x = x.permute(0, 2, 1, 3).contiguous()                  # [B, 2W, N, out]
        x = x.mean(dim=1)                                       # [B, N, out]
        x = self.head_norm(self.fuse_proj(x))
        last_feat = inputs[:, :, -1, :]  # [B, N, F]

        if self.slope_mode == "dir_mag":
            mag = self.mag_head(x) + self.slope_skip(last_feat)                         # [B, N, H]
            dur = self.duration_head(x) + self.duration_skip(last_feat)                 # [B, N, H]
            logits = self.dir_head(x).view(bsz, n_nodes, self.horizon, 2)             # [B, N, H, 2]
            out = torch.cat([mag.unsqueeze(-1), dur.unsqueeze(-1), logits], dim=-1)    # [B, N, H, 4]
        else:
            slope = self.slope_head(x) + self.slope_skip(last_feat)                     # [B, N, H]
            dur = self.duration_head(x) + self.duration_skip(last_feat)                 # [B, N, H]
            out = torch.stack([slope, dur], dim=-1)                                     # [B, N, H, 2]
        if self.horizon == 1:
            out = out[:, :, 0, :]                                   # [B, N, C] (backward-compatible)
        return out

    def get_learned_adjacency(self):
        if self.spatial_mode == "temporal_only":
            return None
        if self._last_graph is not None:
            return self._last_graph.cpu().numpy()
        return self._adaptive_adj().detach().cpu().numpy()
