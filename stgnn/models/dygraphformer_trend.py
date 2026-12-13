import torch
import torch.nn as nn
import torch.nn.functional as F

from stgnn.models.spatial_mode import validate_spatial_mode
from stgnn.models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections


############################################################
# 1. DSW EMBEDDING
############################################################

class DSWEmbedding(nn.Module):
    """
    Dimension Segment-Wise embedding from DyGraphformer paper.
    """

    def __init__(self, num_nodes, seg_len, embed_dim):
        super().__init__()
        self.seg_len = seg_len
        self.segment_proj = nn.Linear(seg_len, embed_dim)
        self.node_embedding = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.position_embedding = nn.Parameter(torch.randn(512, embed_dim))

    def forward(self, x):
        # x : [B, T, N]
        B, T, N = x.shape
        S = T // self.seg_len
        x = x[:, :S * self.seg_len, :]
        x = x.view(B, S, self.seg_len, N)
        x = x.permute(0, 3, 1, 2)  # B N S seg
        x = self.segment_proj(x)   # B N S D
        pos = self.position_embedding[:S].unsqueeze(0).unsqueeze(0)
        node = self.node_embedding.unsqueeze(0).unsqueeze(2)
        return x + pos + node


############################################################
# 2. DYNAMIC GRAPH CONSTRUCTION (DGC)
############################################################

class DynamicGraphConstructor(nn.Module):
    """
    Implements paper's Dynamic Graph Construction module.
    """

    def __init__(self, embed_dim, num_nodes, num_subgraphs=4):
        super().__init__()
        self.num_subgraphs = num_subgraphs
        self.gru = nn.GRU(embed_dim, embed_dim, batch_first=True)
        self.fc = nn.Linear(embed_dim, embed_dim)
        self.node_embeddings = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.subspace_proj = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(num_subgraphs)])

    def forward(self, x):
        # x : B N S D
        B, N, S, D = x.shape
        h = x.mean(dim=2)  # B N D
        hist, _ = self.gru(h)      # historical spatial
        current = self.fc(h)       # current spatial
        fusion = hist + current
        fusion = fusion + self.node_embeddings.unsqueeze(0)
        graphs = []
        for proj in self.subspace_proj:
            z = proj(fusion)
            A = torch.matmul(z, z.transpose(-1, -2))
            A = F.softmax(A, dim=-1)
            graphs.append(A)
        return sum(graphs) / self.num_subgraphs


############################################################
# 3. DYNAMIC GRAPH CONVOLUTION
############################################################

class DynamicGraphConv(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, A):
        # x : B N S D
        # A : B N N
        x = torch.einsum("bnld,bnm->bmld", x, A)
        x = self.linear(x)
        return x


############################################################
# 4. DYGRAPHFORMER ENCODER BLOCK
############################################################

class DyGraphformerEncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_nodes, num_subgraphs=4):
        super().__init__()
        self.temporal_attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.graph_constructor = DynamicGraphConstructor(embed_dim, num_nodes, num_subgraphs=num_subgraphs)
        self.graph_conv = DynamicGraphConv(embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x, spatial_mode="full"):
        B, N, S, D = x.shape
        x = x.contiguous()
        x_temp = x.reshape(B * N, S, D)
        attn, _ = self.temporal_attention(x_temp, x_temp, x_temp)
        x_temp = self.norm1(x_temp + attn)
        x = x_temp.reshape(B, N, S, D)
        if spatial_mode == "temporal_only":
            A = None
            x = self.norm2(x)
        else:
            A = self.graph_constructor(x)
            g = self.graph_conv(x, A)
            x = self.norm2(x + g)
        x = x + self.ffn(self.norm3(x))
        return x, A


############################################################
# 5. HIERARCHICAL TEMPORAL MERGING
############################################################

class TemporalMerge(nn.Module):
    def forward(self, x):
        # x : B N S D
        x = x.permute(0, 3, 1, 2)
        x = F.avg_pool2d(x, kernel_size=(1, 2), stride=(1, 2))
        x = x.permute(0, 2, 3, 1)
        return x


############################################################
# 6. DYGRAPHFORMER TREND MODEL
############################################################

class DyGraphformerTrendPredictor(nn.Module):
    """
    DyGraphformer architecture aligned with paper, adapted for trend targets.
    - Inputs: [B, N, W, F]
    - Outputs: [B, N, 2] (signed) or [B, N, 4] (dir_mag)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_nodes: int,
        input_len: int = 21,
        embed_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        seg_len: int = 4,
        num_subgraphs: int = 4,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        device: str = "cuda",
        batch_size: int = 256,
        n_epochs: int = 50,
        slope_mode: str = "signed",
        horizon: int = 1,
        spatial_mode: str = "full",
        **kwargs
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.input_len = input_len
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.seg_len = int(seg_len)
        if self.input_len % self.seg_len != 0:
            raise ValueError(
                f"input_len ({self.input_len}) must be divisible by seg_len ({self.seg_len})"
            )
        self.slope_mode = slope_mode
        self.horizon = int(max(1, horizon))
        self.spatial_mode = validate_spatial_mode(spatial_mode)

        # Nonlinear mix of all input features before DSW embedding (avoid single-linear collapse).
        proj_hidden = max(8, input_dim * 2)
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, proj_hidden),
            nn.GELU(),
            nn.Linear(proj_hidden, 1),
        )
        nn.init.xavier_uniform_(self.feature_proj[0].weight, gain=0.5)
        nn.init.zeros_(self.feature_proj[0].bias)
        nn.init.xavier_uniform_(self.feature_proj[2].weight, gain=0.5)
        nn.init.zeros_(self.feature_proj[2].bias)
        self.embedding = DSWEmbedding(num_nodes, self.seg_len, embed_dim)
        self.encoders = nn.ModuleList([
            DyGraphformerEncoderLayer(embed_dim, num_heads, num_nodes, num_subgraphs=num_subgraphs)
            for _ in range(num_layers)
        ])
        self.merge = TemporalMerge()
        self.dropout = nn.Dropout(dropout)
        self.head_norm = nn.LayerNorm(embed_dim)
        h = self.horizon
        self.slope_skip = nn.Linear(input_dim, h)
        self.duration_skip = nn.Linear(input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)

        # Multi-scale heads (one per encoder stage), then average fusion.
        if self.slope_mode == "dir_mag":
            self.mag_heads = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_layers)])
            self.duration_heads = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_layers)])
            self.dir_heads = nn.ModuleList([nn.Linear(embed_dim, 2 * h) for _ in range(num_layers)])
            init_trend_regression_heads(self.mag_heads, self.duration_heads)
            for head in self.dir_heads:
                nn.init.xavier_uniform_(head.weight, gain=0.5)
                nn.init.zeros_(head.bias)
        else:
            self.slope_heads = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_layers)])
            self.duration_heads = nn.ModuleList([nn.Linear(embed_dim, h) for _ in range(num_layers)])
            init_trend_regression_heads(self.slope_heads, self.duration_heads)

        self._last_learned_adj = None

    def forward(self, inputs):
        # inputs : [B, N, W, F]
        B, N, W, F_in = inputs.shape
        if N != self.num_nodes:
            raise ValueError(f"num_nodes mismatch: got {N}, expected {self.num_nodes}")
        # The line axis is the batch's max line count. Pad only up to the next
        # segment boundary so the embedding can split it. This is not a day axis.
        if W % self.seg_len != 0:
            pad = self.seg_len - (W % self.seg_len)
            inputs = F.pad(inputs, (0, 0, pad, 0))

        x_scalar = self.feature_proj(inputs).squeeze(-1).permute(0, 2, 1).contiguous()  # [B,W,N]
        x = self.embedding(x_scalar).contiguous()  # [B,N,S,D]

        predictions = []
        adjacencies = []
        for i, enc in enumerate(self.encoders):
            x, A = enc(x, spatial_mode=self.spatial_mode)
            if A is not None:
                adjacencies.append(A.mean(dim=0))
            pooled = self.head_norm(x.mean(dim=2))  # [B,N,D]
            Hh = self.horizon
            if self.slope_mode == "dir_mag":
                mag = self.mag_heads[i](pooled)                    # [B,N,H]
                dur = self.duration_heads[i](pooled)               # [B,N,H]
                dlog = self.dir_heads[i](pooled).reshape(B, N, Hh, 2)  # [B,N,H,2]
                predictions.append(torch.cat([mag.unsqueeze(-1), dur.unsqueeze(-1), dlog], dim=-1))  # [B,N,H,4]
            else:
                slope = self.slope_heads[i](pooled)                # [B,N,H]
                dur = self.duration_heads[i](pooled)               # [B,N,H]
                predictions.append(torch.stack([slope, dur], dim=-1))  # [B,N,H,2]
            if x.shape[2] >= 2:
                x = self.merge(x)

        self._last_learned_adj = (
            torch.stack(adjacencies, dim=0).mean(dim=0).detach()
            if adjacencies
            else None
        )
        out = sum(predictions) / len(predictions)  # [B,N,H,C]
        last_feat = inputs[:, :, -1, :]  # [B,N,F]
        if self.slope_mode == "dir_mag":
            out = out.clone()
            out[..., 0] = out[..., 0] + self.slope_skip(last_feat)
            out[..., 1] = out[..., 1] + self.duration_skip(last_feat)
        else:
            out = out.clone()
            out[..., 0] = out[..., 0] + self.slope_skip(last_feat)
            out[..., 1] = out[..., 1] + self.duration_skip(last_feat)
        if self.horizon == 1:
            out = out[:, :, 0, :]  # [B, N, C] backward-compatible
        return out

    def get_learned_adjacency(self):
        if self.spatial_mode == "temporal_only":
            return None
        if self._last_learned_adj is None:
            return None
        return self._last_learned_adj.cpu().numpy()
