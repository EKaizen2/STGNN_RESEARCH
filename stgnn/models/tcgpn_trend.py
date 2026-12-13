import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tcgpn import TCGPN
from stgnn.models.spatial_mode import validate_spatial_mode


class TCGPNTrendPredictor(nn.Module):
    """
    Wrapper adapting the original TCGPN for trend forecasting.
    - Inputs: [B, N, W, F]
    - Outputs: [B, N, 2] for 'signed' or [B, N, 4] for 'dir_mag'
    - Provides get_learned_adjacency() for plotting.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_nodes: int,
                 dropout: float = 0.0,
                 end_channels: int = 128,
                 learning_rate: float = 1e-3,
                 device: str = 'cuda',
                 batch_size: int = 32,
                 n_epochs: int = 50,
                 slope_mode: str = 'signed',
                 horizon: int = 1,
                 # TCGPN-specific defaults (override via hyperparameters.json)
                 time_step: int = 21,
                 input_embedding_temporal_hidden_dim: int = 64,
                 input_embedding_temporal_out_dim: int = 64,
                 gat_output_dim: int = 64,
                 num_head: int = 4,
                 transformer_encoder_hidden_dim: int = 64,
                 transformer_encoder_output_dim: int = 64,
                 transformer_encoder_head_num: int = 4,
                 transformer_encoder_use_mask: bool = False,
                 transformer_decoder_hidden_dim: int = 64,
                 transformer_decoder_output_dim: int = 64,
                 transformer_decoder_head_num: int = 4,
                 transformer_decoder_use_mask: bool = False,
                 gen_graph_hidden_dim: int = 64,
                 output_hidden_dim: int = 64,
                 spatial_mode: str = 'full'):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.device_name = device
        self.slope_mode = slope_mode
        self.horizon = int(max(1, horizon))
        self.time_step = time_step
        self.spatial_mode = validate_spatial_mode(spatial_mode)

        # Low-rank learnable adjacency (like GWN) used as initial Graph for TCGPN
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10))
        self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes))

        # Build TCGPN settings
        settings = {
            "input_dim": input_dim,
            "input_embedding_temporal_hidden_dim": input_embedding_temporal_hidden_dim,
            "input_embedding_temporal_out_dim": input_embedding_temporal_out_dim,
            "gat_output_dim": gat_output_dim,
            "num_head": num_head,
            "time_step": time_step,
            "gat_1_dropout": dropout,
            "transformer_encoder_hidden_dim": transformer_encoder_hidden_dim,
            "transformer_encoder_output_dim": transformer_encoder_output_dim,
            "transformer_encoder_head_num": transformer_encoder_head_num,
            "transformer_encoder_use_mask": transformer_encoder_use_mask,
            "transformer_decoder_hidden_dim": transformer_decoder_hidden_dim,
            "transformer_decoder_output_dim": transformer_decoder_output_dim,
            "transformer_decoder_head_num": transformer_decoder_head_num,
            "transformer_decoder_use_mask": transformer_decoder_use_mask,
            "gen_graph_hidden_dim": gen_graph_hidden_dim,
            "output_hidden_dim": output_hidden_dim,
        }

        self.core = TCGPN(settings)

        # Final heads from last time-step feature vector per node
        hidden_out = output_hidden_dim
        self.proj_last = nn.Linear(input_dim, hidden_out)
        h = self.horizon
        if slope_mode == 'dir_mag':
            self.mag_head = nn.Linear(hidden_out, h)
            self.dur_head = nn.Linear(hidden_out, h)
            self.dir_head = nn.Linear(hidden_out, 2 * h)
        else:
            self.slope_head = nn.Linear(hidden_out, h)
            self.dur_head = nn.Linear(hidden_out, h)

    def _learned_adj(self, device):
        adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
        # Use the learned adaptive weights directly for message passing.
        return adp.to(torch.float32).to(device)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, N, W, F]
        B, N, W, F_in = inputs.shape
        assert N == self.num_nodes, "num_nodes mismatch"
        outputs = []
        device = inputs.device
        adj = self._learned_adj(device) if self.spatial_mode == 'full' else None
        for b in range(B):
            X_b = inputs[b]  # [N, W, F]
            # TCGPN expects [N, time_step, input_dim]
            X_temporal, _, _ = self.core(
                X_b, adj, spatial_mode=self.spatial_mode
            )
            # last time-step features per node
            last_feat = X_temporal[:, -1, :]  # [N, F]
            feat = torch.relu(self.proj_last(last_feat))  # [N, hidden]
            Hh = self.horizon
            if self.slope_mode == 'dir_mag':
                mag = self.mag_head(feat)                       # [N, H]
                dur = self.dur_head(feat)                       # [N, H]
                logits = self.dir_head(feat).view(N, Hh, 2)     # [N, H, 2]
                out_b = torch.cat([mag.unsqueeze(-1), dur.unsqueeze(-1), logits], dim=-1)  # [N, H, 4]
            else:
                slope = self.slope_head(feat)                   # [N, H]
                dur = self.dur_head(feat)                       # [N, H]
                out_b = torch.stack([slope, dur], dim=-1)       # [N, H, 2]
            outputs.append(out_b.unsqueeze(0))                  # [1, N, H, C]
        out = torch.cat(outputs, dim=0)                         # [B, N, H, C]
        if self.horizon == 1:
            out = out[:, :, 0, :]                               # [B, N, C] backward-compatible
        return out

    def get_learned_adjacency(self):
        if self.spatial_mode == 'temporal_only':
            return None
        adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
        return adp.detach().cpu().numpy()


