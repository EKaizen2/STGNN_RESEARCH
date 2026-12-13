import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from stgnn.models.spatial_mode import validate_spatial_mode
from stgnn.models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections


class SpatialAttentionLayer(nn.Module):
    """
    PyTorch version of Spatial_Attention_layer from ASTGCN.
    Computes spatial attention scores S' of shape [B, N, N].
    """
    def __init__(self):
        super().__init__()
        # Parameters are initialized lazily after seeing input shapes
        self.W_1 = None
        self.W_2 = None
        self.W_3 = None
        self.b_s = None
        self.V_s = None

    def _init_params(self, num_vertices: int, num_features: int, num_timesteps: int, device):
        if self.W_1 is None:
            self.W_1 = nn.Parameter(torch.empty(num_timesteps, device=device))
            self.W_2 = nn.Parameter(torch.empty(num_features, num_timesteps, device=device))
            self.W_3 = nn.Parameter(torch.empty(num_features, device=device))
            self.b_s = nn.Parameter(torch.empty(1, num_vertices, num_vertices, device=device))
            self.V_s = nn.Parameter(torch.empty(num_vertices, num_vertices, device=device))
            # Xavier-like init
            nn.init.xavier_uniform_(self.W_2)
            nn.init.uniform_(self.W_1, -0.1, 0.1)
            nn.init.uniform_(self.W_3, -0.1, 0.1)
            nn.init.zeros_(self.b_s)
            nn.init.xavier_uniform_(self.V_s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C, T]
        B, N, C, T = x.shape
        device = x.device
        self._init_params(N, C, T, device)
        w1 = _resize_last(self.W_1, T)
        w2 = _resize_last(self.W_2, T)

        # lhs: (B, N, T) = ((x dot W_1) dot W_2)
        lhs = torch.einsum('bnct,t->bnc', x, w1)
        lhs = torch.einsum('bnc,ct->bnt', lhs, w2)

        # rhs: (B, T, N) = sum over feature dim then swap axes
        rhs = torch.einsum('c,bnct->bnt', self.W_3, x).transpose(1, 2)

        product = torch.bmm(lhs, rhs)  # (B, N, N) = (B,N,T) x (B,T,N)
        S = torch.einsum('vw,bvw->bvw', self.V_s, torch.sigmoid(product + self.b_s))
        # normalization
        S = S - S.max(dim=1, keepdim=True).values
        exp_S = torch.exp(S)
        S_normalized = exp_S / (exp_S.sum(dim=1, keepdim=True) + 1e-8)
        return S_normalized


class ChebConvWithSAt(nn.Module):
    """
    K-order Chebyshev graph convolution with Spatial Attention modulation.
    Follows cheb_conv_with_SAt semantics from ASTGCN.
    """
    def __init__(self, num_filters: int, K: int):
        super().__init__()
        self.K = K
        self.num_filters = num_filters
        self.Theta = None  # lazy init: [K, F_in, num_filters]

    def _init_theta(self, num_features: int, device):
        if self.Theta is None:
            self.Theta = nn.Parameter(
                torch.empty(self.K, num_features, self.num_filters, device=device)
            )
            nn.init.xavier_uniform_(self.Theta)

    def forward(self, x: torch.Tensor, spatial_attention: torch.Tensor, cheb_polynomials: list) -> torch.Tensor:
        # x: [B, N, F, T] ; spatial_attention: [B, N, N]
        B, N, F_in, T = x.shape
        device = x.device
        self._init_theta(F_in, device)

        outputs = []
        for t in range(T):
            graph_signal = x[:, :, :, t]  # [B, N, F]
            out = torch.zeros(B, N, self.num_filters, device=device)
            for k in range(self.K):
                T_k = cheb_polynomials[k].to(device)  # [N, N]
                T_k_with_at = T_k.unsqueeze(0) * spatial_attention  # [B, N, N]
                rhs = torch.bmm(T_k_with_at.transpose(1, 2), graph_signal)  # [B, N, F]
                theta_k = self.Theta[k]  # [F, num_filters]
                out = out + torch.matmul(rhs, theta_k)  # [B, N, num_filters]
            outputs.append(out.unsqueeze(-1))
        x_out = torch.relu(torch.cat(outputs, dim=-1))  # [B, N, num_filters, T]
        return x_out


class TemporalAttentionLayer(nn.Module):
    """
    PyTorch version of Temporal_Attention_layer from ASTGCN.
    Computes temporal attention scores E' of shape [B, T, T].
    """
    def __init__(self):
        super().__init__()
        self.U_1 = None
        self.U_2 = None
        self.U_3 = None
        self.b_e = None
        self.V_e = None

    def _init_params(self, num_vertices: int, num_features: int, num_timesteps: int, device):
        if self.U_1 is None:
            self.U_1 = nn.Parameter(torch.empty(num_vertices, device=device))
            self.U_2 = nn.Parameter(torch.empty(num_features, num_vertices, device=device))
            self.U_3 = nn.Parameter(torch.empty(num_features, device=device))
            self.b_e = nn.Parameter(torch.empty(1, num_timesteps, num_timesteps, device=device))
            self.V_e = nn.Parameter(torch.empty(num_timesteps, num_timesteps, device=device))
            nn.init.uniform_(self.U_1, -0.1, 0.1)
            nn.init.xavier_uniform_(self.U_2)
            nn.init.uniform_(self.U_3, -0.1, 0.1)
            nn.init.zeros_(self.b_e)
            nn.init.xavier_uniform_(self.V_e)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C, T]
        B, N, C, T = x.shape
        device = x.device
        self._init_params(N, C, T, device)
        b_e = _resize_square(self.b_e, T)
        v_e = _resize_square(self.V_e, T)

        # lhs: (B, T, V) = ((x^T dot U_1) dot U_2)
        lhs = torch.einsum('bnct,n->bct', x, self.U_1)
        lhs = torch.einsum('bct,cv->btv', lhs, self.U_2)
        # rhs: (B, N, T) = sum over feature dim with U_3
        rhs = torch.einsum('c,bnct->bnt', self.U_3, x)
        product = torch.bmm(lhs, rhs)  # [B, T, T]
        E = torch.sigmoid(product + b_e)  # [B, T, T]
        # Elementwise weighting with V_e across time dims (broadcast over batch)
        E = E * v_e
        # normalization
        E = E - E.max(dim=1, keepdim=True).values
        exp_E = torch.exp(E)
        E_normalized = exp_E / (exp_E.sum(dim=1, keepdim=True) + 1e-8)
        return E_normalized


def _resize_last(param: torch.Tensor, timesteps: int) -> torch.Tensor:
    """Match a trailing time axis without allocating a new parameter.

    Same samples as ``F.interpolate(..., mode='linear', align_corners=True)``.
    Written with index arithmetic so the backward pass stays deterministic on
    CUDA. The stock interpolate kernel is not.
    """
    old = int(param.shape[-1])
    new = int(timesteps)
    if old == new:
        return param
    src = param.to(dtype=torch.float32)
    if new == 1:
        out = src[..., :1]
    elif old == 1:
        out = src.expand(*src.shape[:-1], new)
    else:
        scale = (old - 1) / float(new - 1)
        pos = torch.arange(new, device=param.device, dtype=torch.float32) * scale
        i0 = pos.floor().long().clamp(max=old - 1)
        i1 = (i0 + 1).clamp(max=old - 1)
        weight = (pos - i0.to(dtype=torch.float32)).view(*([1] * (src.dim() - 1)), new)
        left = src.index_select(-1, i0)
        right = src.index_select(-1, i1)
        out = left * (1.0 - weight) + right * weight
    return out.to(dtype=param.dtype)


def _resize_square(param: torch.Tensor, timesteps: int) -> torch.Tensor:
    """Match a trailing [T, T] time block without allocating a new parameter.

    Separable form of bilinear ``align_corners=True`` interpolation.
    """
    if int(param.shape[-1]) == int(timesteps):
        return param
    once = _resize_last(param, timesteps)
    twice = _resize_last(once.transpose(-1, -2), timesteps)
    return twice.transpose(-1, -2).contiguous()


def scaled_laplacian(A: torch.Tensor) -> torch.Tensor:
    # A: [N, N], non-negative
    N = A.size(0)
    d = torch.sum(A, dim=1)
    D_inv_sqrt = torch.diag(torch.pow(d + 1e-8, -0.5))
    I = torch.eye(N, device=A.device)
    L = I - D_inv_sqrt @ A @ D_inv_sqrt
    # Scale by largest eigenvalue (approximate with power iteration)
    lambda_max = power_iteration_max_eig(L)
    L_tilde = (2.0 / (lambda_max + 1e-8)) * L - I
    return L_tilde


def power_iteration_max_eig(M: torch.Tensor, iters: int = 20) -> torch.Tensor:
    N = M.size(0)
    v = torch.randn(N, device=M.device)
    v = v / (v.norm() + 1e-8)
    for _ in range(iters):
        v = M @ v
        v = v / (v.norm() + 1e-8)
    rayleigh = v @ (M @ v)
    return torch.abs(rayleigh)


def chebyshev_polynomials(A: torch.Tensor, K: int) -> list:
    # Compute Chebyshev polynomials T_k(L_tilde) up to order K-1
    N = A.size(0)
    L_tilde = scaled_laplacian(A)
    T_k = []
    I = torch.eye(N, device=A.device)
    if K >= 1:
        T_k.append(I)
    if K >= 2:
        T_k.append(L_tilde)
    for k in range(2, K):
        T_k.append(2 * L_tilde @ T_k[-1] - T_k[-2])
    return T_k


class ASTGCNBlock(nn.Module):
    def __init__(self, K: int, num_chev_filters: int, num_time_filters: int, time_conv_strides: int):
        super().__init__()
        self.SAt = SpatialAttentionLayer()
        self.cheb_conv_SAt = ChebConvWithSAt(num_filters=num_chev_filters, K=K)
        self.TAt = TemporalAttentionLayer()
        # Time conv over channels-last along T; expect input [B, N, C, T]
        self.time_conv = nn.Conv2d(in_channels=num_chev_filters, out_channels=num_time_filters, kernel_size=(1, 3), padding=(0, 1), stride=(1, time_conv_strides))
        # Residual projection will map from input channels (num_chev_filters) to time filters
        self.residual_conv = nn.Conv2d(in_channels=num_chev_filters, out_channels=num_time_filters, kernel_size=(1, 1), stride=(1, time_conv_strides))
        # Normalize over feature/channel dimension (num_time_filters)
        self.layer_norm = nn.LayerNorm(normalized_shape=num_time_filters)

    def forward(
        self,
        x: torch.Tensor,
        cheb_polynomials=None,
        spatial_mode: str = 'full',
    ) -> torch.Tensor:
        # x: [B, N, C_in, T]
        B, N, C_in, T = x.shape
        if spatial_mode == 'temporal_only':
            # Preserve only node-local temporal/residual processing.
            spatial_gcn = x
        else:
            # Temporal attention
            E = self.TAt(x)  # [B, T, T]
            x_TAt = torch.matmul(x.reshape(B, N * C_in, T), E).reshape(B, N, C_in, T)
            # Spatial attention
            S = self.SAt(x_TAt)  # [B, N, N]
            # Chebyshev graph conv with spatial attention
            spatial_gcn = self.cheb_conv_SAt(x, S, cheb_polynomials)  # [B, N, F_chev, T]
        # Time conv
        tc_in = spatial_gcn.permute(0, 2, 1, 3)  # [B, F_chev, N, T]
        time_conv_out = self.time_conv(tc_in).permute(0, 2, 1, 3)  # [B, N, F_time, T']
        # Residual (use learnable conv with same stride as time conv to align T')
        res_in = x.permute(0, 2, 1, 3)  # [B, F_chev, N, T]
        res = self.residual_conv(res_in).permute(0, 2, 1, 3)  # [B, N, F_time, T']
        out = F.relu(res + time_conv_out)
        # LayerNorm over feature/channel axis
        out = out.permute(0, 1, 3, 2)  # [B, N, T', C]
        out = self.layer_norm.to(out.device)(out)
        out = out.permute(0, 1, 3, 2)
        return out


class ASTGCNTrendPredictor(nn.Module):
    """
    ASTGCN architecture adapted for trend prediction (slope/duration or dir_mag),
    keeping core architectural components (temporal/spatial attention, Cheb conv, time conv, residual, LN).
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_nodes: int,
                 dropout: float = 0.0,
                 gcn_bool: bool = True,
                 adapt_adj: bool = True,
                 hidden_dim: int = 64,
                 residual_channels: int = 64,
                 dilation_channels: int = 64,
                 skip_channels: int = 128,
                 end_channels: int = 128,
                 kernel_size: int = 2,
                 blocks: int = 1,
                 layers: int = 1,
                 K: int = 3,
                 num_of_chev_filters: int = 64,
                 num_of_time_filters: int = 64,
                 time_conv_strides: int = 1,
                 learning_rate: float = 1e-3,
                 device: str = 'cuda',
                 batch_size: int = 32,
                 n_epochs: int = 50,
                 slope_mode: str = 'signed',
                 horizon: int = 1,
                 spatial_mode: str = 'full'):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.horizon = int(max(1, horizon))
        self.dropout = dropout
        self.device_name = device
        self.slope_mode = slope_mode
        self.spatial_mode = validate_spatial_mode(spatial_mode)
        self.K = K
        self.num_of_chev_filters = num_of_chev_filters
        self.num_of_time_filters = num_of_time_filters
        self.time_conv_strides = time_conv_strides

        # Learnable base adjacency via low-rank factors (similar spirit to GWN)
        self.nodevec1 = nn.Parameter(torch.empty(num_nodes, 10))
        self.nodevec2 = nn.Parameter(torch.empty(10, num_nodes))
        nn.init.xavier_uniform_(self.nodevec1)
        nn.init.xavier_uniform_(self.nodevec2)

        # Input projection to channels used by the first block
        self.input_proj = nn.Conv2d(in_channels=input_dim, out_channels=num_of_chev_filters, kernel_size=(1, 1))

        # Single ASTGCN block (faithful components)
        self.block = ASTGCNBlock(K=K, num_chev_filters=num_of_chev_filters, num_time_filters=num_of_time_filters, time_conv_strides=time_conv_strides)

        # End projection
        self.end_conv = nn.Conv2d(in_channels=num_of_time_filters, out_channels=end_channels, kernel_size=(1, 1))
        self.head_norm = nn.LayerNorm(end_channels)

        h = self.horizon
        self.slope_skip = nn.Linear(input_dim, h)
        self.duration_skip = nn.Linear(input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)
        if self.slope_mode == 'dir_mag':
            self.mag_head = nn.Conv2d(in_channels=end_channels, out_channels=h, kernel_size=(1, 1), bias=True)
            self.duration_head = nn.Conv2d(in_channels=end_channels, out_channels=h, kernel_size=(1, 1), bias=True)
            self.dir_head = nn.Conv2d(in_channels=end_channels, out_channels=2 * h, kernel_size=(1, 1), bias=True)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = nn.Conv2d(in_channels=end_channels, out_channels=h, kernel_size=(1, 1), bias=True)
            self.duration_head = nn.Conv2d(in_channels=end_channels, out_channels=h, kernel_size=(1, 1), bias=True)
            init_trend_regression_heads(self.slope_head, self.duration_head)

    def _learned_adj(self, device):
        A = F.softmax(F.relu(self.nodevec1.to(device) @ self.nodevec2.to(device)), dim=1)
        return A

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: [B, N, W, C_in]
        B, N, W, C = inputs.shape
        x = inputs.permute(0, 3, 1, 2)  # [B, C, N, W]
        x = self.input_proj(x)  # [B, F_chev, N, W]
        x = x.permute(0, 2, 1, 3)  # [B, N, F_chev, W]

        # Build Chebyshev polynomials from learned adjacency
        T_k = None
        if self.spatial_mode == 'full':
            A = self._learned_adj(inputs.device)
            T_k = chebyshev_polynomials(A, self.K)

        # ASTGCN block
        x = self.block(x, T_k, spatial_mode=self.spatial_mode)  # [B, N, F_time, T']

        # End conv, normalize, and heads (last timestep + input skip for trend targets).
        y = self.end_conv(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)  # [B, N, end_channels, T']
        y = self.head_norm(y.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)

        last_feat = inputs[:, :, -1, :]
        n_nodes = y.shape[1]
        H = self.horizon
        if self.slope_mode == 'dir_mag':
            mag = self.mag_head(y.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)[:, :, :, -1] + self.slope_skip(last_feat)
            dur = self.duration_head(y.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)[:, :, :, -1] + self.duration_skip(last_feat)
            dlog = self.dir_head(y.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)[:, :, :, -1]
            dlog = dlog.reshape(-1, n_nodes, H, 2)
            out = torch.cat([mag.unsqueeze(-1), dur.unsqueeze(-1), dlog], dim=-1)
        else:
            slope = self.slope_head(y.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)[:, :, :, -1] + self.slope_skip(last_feat)
            dur = self.duration_head(y.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)[:, :, :, -1] + self.duration_skip(last_feat)
            out = torch.stack([slope, dur], dim=-1)
        if H == 1:
            out = out[:, :, 0, :]  # [B, N, C] backward-compatible
        return out

    def get_learned_adjacency(self):
        if self.spatial_mode == 'temporal_only':
            return None
        A = self._learned_adj(next(self.parameters()).device)
        return A.detach().cpu().numpy()


