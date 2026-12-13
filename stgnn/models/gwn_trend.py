import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.base import BaseEstimator

from stgnn.models.spatial_mode import validate_spatial_mode
from stgnn.models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections

class NConv(nn.Module):
    def __init__(self):
        super(NConv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,vw->ncwl', (x, A))
        return x.contiguous()


class Linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(Linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class GCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=1):
        super(GCN, self).__init__()
        self.nconv = NConv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = Linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class GWNTrendPredictor(nn.Module):
    """
    Graph WaveNet model adapted for trend prediction.
    Predicts slope and duration for future trend segments.
    Based on the core GWN architecture with dual output adaptation.
    """
    
    def __init__(self, input_dim, output_dim, num_nodes, dropout=0.3, gcn_bool=True, 
                 adapt_adj=True, hidden_dim=64, residual_channels=32, dilation_channels=32, 
                 skip_channels=128, end_channels=256, kernel_size=2, blocks=2, layers=2, 
                 learning_rate=1e-3, device='cuda', batch_size=32, n_epochs=100, slope_mode: str = 'signed',
                 horizon: int = 1, spatial_mode: str = 'full'):
        super(GWNTrendPredictor, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim  # per-step: 2 for signed, 4 for dir_mag
        self.num_nodes = num_nodes
        self.horizon = int(max(1, horizon))
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.adapt_adj = adapt_adj
        self.device = device
        self.slope_mode = slope_mode
        self.spatial_mode = validate_spatial_mode(spatial_mode)
        
        # Learnable adaptive adjacency (Xavier init for stable early graph learning).
        self.nodevec1 = nn.Parameter(torch.empty(num_nodes, 10))
        self.nodevec2 = nn.Parameter(torch.empty(10, num_nodes))
        nn.init.xavier_uniform_(self.nodevec1)
        nn.init.xavier_uniform_(self.nodevec2)
        
        # Core GWN components
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()
        
        # Initial convolution to project input to residual channels
        self.start_conv = nn.Conv2d(in_channels=input_dim,
                                    out_channels=residual_channels,
                                    kernel_size=(1, 1))
        
        # Calculate receptive field
        receptive_field = 1
        additional_scope = kernel_size - 1
        
        # Build WaveNet layers with temporal convolutions and graph convolutions
        for b in range(blocks):
            new_dilation = 1
            for i in range(layers):
                # Temporal convolution layers
                # Use 2D convolutions consistently for [N, C, V, T] tensors
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))

                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                
                # Native Graph WaveNet block normalization.
                self.bn.append(nn.BatchNorm2d(residual_channels))
                
                # Graph convolution layer
                if self.gcn_bool:
                    self.gconv.append(GCN(dilation_channels, residual_channels, dropout, support_len=1, order=1))
                
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        
        # Final output layers with separate heads for slope and duration
        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 1),
                                    bias=True)
        self.head_norm = nn.LayerNorm(end_channels)

        h = self.horizon
        self.slope_skip = nn.Linear(input_dim, h)
        self.duration_skip = nn.Linear(input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)
        if self.slope_mode == 'dir_mag':
            self.mag_head = nn.Conv2d(in_channels=end_channels,
                                      out_channels=h,
                                      kernel_size=(1, 1),
                                      bias=True)
            self.duration_head = nn.Conv2d(in_channels=end_channels,
                                           out_channels=h,
                                           kernel_size=(1, 1),
                                           bias=True)
            self.dir_head = nn.Conv2d(in_channels=end_channels,
                                       out_channels=2 * h,  # 2 logits per horizon step (down/up)
                                       kernel_size=(1, 1),
                                       bias=True)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = nn.Conv2d(in_channels=end_channels,
                                        out_channels=h,  # slope per horizon step
                                        kernel_size=(1, 1),
                                        bias=True)
            self.duration_head = nn.Conv2d(in_channels=end_channels,
                                           out_channels=h,  # duration per horizon step
                                           kernel_size=(1, 1),
                                           bias=True)
            init_trend_regression_heads(self.slope_head, self.duration_head)
        
        self.receptive_field = receptive_field
        
    def forward(self, inputs):
        """
        Forward pass for trend prediction.
        Based on original GWN architecture with dual output adaptation.
        
        Args:
            inputs: Input data of shape [batch_size, num_nodes, window_size, input_dim]
            
        Returns:
            Predictions of shape [batch_size, num_nodes, 2] (slope, duration)
        """
        # Reshape input for GWN: [batch_size, input_dim, num_nodes, window_size]
        batch_size, num_nodes, window_size, input_dim = inputs.shape
        x = inputs.permute(0, 3, 1, 2)  # [batch_size, input_dim, num_nodes, window_size]
        
        # Handle receptive field padding (exactly like original GWN)
        in_len = x.size(3)
        if in_len < self.receptive_field:
            x = F.pad(x, (self.receptive_field - in_len, 0, 0, 0))
        
        # Initial convolution
        x = self.start_conv(x)
        skip = 0
        
        # Adaptive adjacency matrix (exactly like original GWN)
        new_supports = None
        if self.spatial_mode == 'full' and self.gcn_bool and self.adapt_adj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = [adp]
        
        # WaveNet layers (exactly like original GWN)
        for i in range(self.blocks * self.layers):
            residual = x
            
            # Temporal convolution with gated mechanism
            filter_ = self.filter_convs[i](residual)
            filter_ = torch.tanh(filter_)
            gate = self.gate_convs[i](residual)
            gate = torch.sigmoid(gate)
            x = filter_ * gate
            
            # Skip connection (exactly like original GWN)
            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :, -s.size(3):]
            except BaseException:
                skip = 0
            skip = s + skip
            
            # Graph convolution or residual connection (exactly like original GWN)
            if self.spatial_mode == 'full' and self.gcn_bool and new_supports is not None:
                x = self.gconv[i](x, new_supports)
            else:
                x = self.residual_convs[i](x)
            
            # Residual connection
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        
        # Final processing: single ReLU + end conv; LayerNorm before heads (no ReLU bottleneck).
        x = F.relu(skip)
        x = self.end_conv_1(x)
        x = self.head_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        last_feat = inputs[:, :, -1, :]
        num_nodes = x.shape[2]
        H = self.horizon
        if self.slope_mode == 'dir_mag':
            mag_pred = self.mag_head(x)[:, :, :, -1].transpose(1, 2) + self.slope_skip(last_feat)
            dur_pred = self.duration_head(x)[:, :, :, -1].transpose(1, 2) + self.duration_skip(last_feat)
            dir_logits = self.dir_head(x)[:, :, :, -1].transpose(1, 2)
            dir_logits = dir_logits.reshape(-1, num_nodes, H, 2)
            predictions = torch.cat(
                [mag_pred.unsqueeze(-1), dur_pred.unsqueeze(-1), dir_logits], dim=-1
            )
        else:
            slope_pred = self.slope_head(x)[:, :, :, -1].transpose(1, 2) + self.slope_skip(last_feat)
            duration_pred = self.duration_head(x)[:, :, :, -1].transpose(1, 2) + self.duration_skip(last_feat)
            predictions = torch.stack([slope_pred, duration_pred], dim=-1)

        if H == 1:
            predictions = predictions[:, :, 0, :]  # [B, N, C] backward-compatible
        return predictions
    
    def get_learned_adjacency(self):
        """Return the learned adjacency matrix as a numpy array."""
        if self.spatial_mode == 'temporal_only':
            return None
        if self.gcn_bool and self.adapt_adj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            return adp.detach().cpu().numpy()
        return None 