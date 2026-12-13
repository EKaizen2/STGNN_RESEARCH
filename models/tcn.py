import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections


class _CausalConv1d(nn.Module):
    """Dilated convolution over the past and the current step only."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.left_pad = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(
            in_channels, out_channels, int(kernel_size),
            dilation=int(dilation), padding=0,
        )

    def forward(self, x):
        if self.left_pad:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class _CausalResidualBlock(nn.Module):
    """Two dilated causal convolutions and a channel residual. This is not an output head."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = _CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = _CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout_p = float(dropout)
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        y = F.relu(self.conv1(x))
        y = F.dropout(y, p=self.dropout_p, training=self.training)
        y = F.relu(self.conv2(y))
        y = F.dropout(y, p=self.dropout_p, training=self.training)
        return F.relu(y + self.residual(x))


class TCN(nn.Module):
    """
    TCN model for time series regression (e.g., slope and duration prediction)
    Args:
        input_dim (int): input dimension
        output_dim (int): output dimension (e.g., 2 for [slope, duration])
        num_channels (list): list of channels
        kernel_size (int, optional): kernel size. Defaults to 1
        dropout (float, optional): dropout rate. Defaults to 0.2
    """
    def __init__(self, input_dim, output_dim, num_channels, kernel_size=1, dropout=0.2, batch_size=32, n_epochs=100, learning_rate=1e-3, weight_decay=0.0, verbose=False, horizon=1, **kwargs):
        super(TCN, self).__init__()
        self.num_channels = num_channels
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.horizon = int(max(1, horizon))
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.verbose = verbose
        self.dropout = dropout
        self.kernel_size = kernel_size
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # Causal residual stack. There is no 1D conv that emits the target.
        widths = [self.input_dim] + list(self.num_channels)
        blocks = []
        for i, out_channels in enumerate(self.num_channels):
            blocks.append(_CausalResidualBlock(
                widths[i], out_channels, kernel_size, dilation=2 ** i, dropout=dropout,
            ))
        self.tcn = nn.Sequential(*blocks)
        self.head_norm = nn.LayerNorm(self.num_channels[-1])
        # Output heads: per-step signed (2) or dir_mag (4); each emits `horizon` values.
        h = self.horizon
        self.slope_skip = nn.Linear(self.input_dim, h)
        self.duration_skip = nn.Linear(self.input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)
        if self.output_dim == 4:
            self.mag_head = nn.Linear(self.num_channels[-1], h)
            self.duration_head = nn.Linear(self.num_channels[-1], h)
            self.dir_head = nn.Linear(self.num_channels[-1], 2 * h)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = nn.Linear(self.num_channels[-1], h)
            self.duration_head = nn.Linear(self.num_channels[-1], h)
            init_trend_regression_heads(self.slope_head, self.duration_head)
        self.to(self.device)

    def forward(self, x):
        # Handle different input shapes for DNN models (single node processing)
        if x.dim() == 3:
            # Input shape: [batch, window_size, features] - already correct for single node
            pass
        elif x.dim() == 2:
            # Input shape: [batch, features] - add sequence dimension
            x = x.unsqueeze(1)  # [batch, 1, features]
        else:
            raise ValueError(f"Unexpected input shape for TCN: {x.shape}. Expected [batch, window_size, features] or [batch, features]")
        
        # Now x should be [batch, seq_len, features]
        # TCN expects [batch, features, seq_len], so permute
        if x.shape[-1] == self.input_dim and x.shape[1] != self.input_dim:
            last_feat = x[:, -1, :].contiguous()
            x = x.permute(0, 2, 1).contiguous()  # [batch, features, seq_len]
        elif x.shape[1] == self.input_dim:
            last_feat = x[:, :, -1].contiguous()
            # Already [batch, features, seq_len]
            pass
        else:
            raise ValueError(f"Unexpected input shape for TCN after reshaping: {x.shape}")
        
        x = self.tcn(x)
        # Last index is the last observed step: causal padding is on the left only.
        feat = self.head_norm(x[:, :, -1])
        
        H = self.horizon
        if self.output_dim == 4:
            mag_pred = self.mag_head(feat) + self.slope_skip(last_feat)          # [B, H]
            duration_pred = self.duration_head(feat) + self.duration_skip(last_feat)  # [B, H]
            dir_logits = self.dir_head(feat).view(-1, H, 2)  # [B, H, 2]
            predictions = torch.cat(
                [mag_pred.unsqueeze(-1), duration_pred.unsqueeze(-1), dir_logits], dim=-1
            )  # [B, H, 4]
        else:
            slope_pred = self.slope_head(feat) + self.slope_skip(last_feat)      # [B, H]
            duration_pred = self.duration_head(feat) + self.duration_skip(last_feat)  # [B, H]
            predictions = torch.stack([slope_pred, duration_pred], dim=-1)  # [B, H, 2]

        if H == 1:
            predictions = predictions[:, 0, :]  # [B, C] backward-compatible
        return predictions

    def fit(self, X, Y):
        # Ensure sequence length is at least kernel_size
        seq_len = X.shape[1] if X.ndim == 3 and X.shape[2] == self.input_dim else (X.shape[2] if X.ndim == 3 else None)
        if seq_len is not None and seq_len < self.kernel_size:
            raise ValueError(f"TCN fit: window_size/sequence length ({seq_len}) must be >= kernel_size ({self.kernel_size})")
        # X: [num_samples, seq_len, input_dim], Y: [num_samples, output_dim]
        X = torch.from_numpy(X).float().to(self.device)
        Y = torch.from_numpy(Y).float().to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_function = nn.MSELoss()
        n_samples = X.shape[0]
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size
        for epoch in range(self.n_epochs):
            self.train()
            epoch_loss = 0.0
            for i in range(n_batches):
                start_idx = i * self.batch_size
                end_idx = min((i + 1) * self.batch_size, n_samples)
                X_batch = X[start_idx:end_idx]
                Y_batch = Y[start_idx:end_idx]
                optimizer.zero_grad()
                y_pred = self(X_batch)
                loss = loss_function(y_pred, Y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * (end_idx - start_idx)
            if self.verbose:
                print(f"Epoch {epoch+1}/{self.n_epochs}, Loss: {epoch_loss / n_samples:.6f}")
        return self

    def predict(self, X):
        # Ensure sequence length is at least kernel_size
        seq_len = X.shape[1] if X.ndim == 3 and X.shape[2] == self.input_dim else (X.shape[2] if X.ndim == 3 else None)
        if seq_len is not None and seq_len < self.kernel_size:
            raise ValueError(f"TCN predict: window_size/sequence length ({seq_len}) must be >= kernel_size ({self.kernel_size})")
        # X: [num_samples, seq_len, input_dim] (numpy)
        self.eval()
        X_tensor = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            y_pred = self(X_tensor).cpu().numpy()
        return y_pred

    def get_params(self, deep=True):
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "num_channels": self.num_channels,
            "kernel_size": getattr(self, "kernel_size", 2),
            "dropout": self.dropout,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "verbose": self.verbose
        }

    def set_params(self, **params):
        for param, value in params.items():
            setattr(self, param, value)
        return self
