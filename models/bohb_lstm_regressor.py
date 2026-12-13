from common._base_estimator import _Estimator
from common._pytorch_utility import create_tensor_from_numpy, detach_tensor
import torch
import torch.nn as nn
from sklearn.utils import gen_batches
import gc
import numpy as np

from models.trend_head_utils import init_trend_regression_heads, init_trend_skip_connections


def _normalize_n_cells(n_cells):
    """Coerce n_cells to a flat list of int hidden sizes (one per stacked LSTM block)."""
    cells = list(n_cells)
    while len(cells) == 1 and isinstance(cells[0], (list, tuple)):
        inner = list(cells[0])
        if inner and all(isinstance(x, (int, np.integer)) for x in inner):
            cells = inner
        else:
            break
    if not cells or not all(isinstance(x, (int, np.integer)) for x in cells):
        raise ValueError(f"n_cells must be a list of int hidden sizes, got {n_cells!r}")
    return [int(x) for x in cells]


class BOHBLSTMRegressor(torch.nn.Module, _Estimator):
    def __init__(self, input_dim, output_dim, n_cells, batch_size, n_layers_per_lstm=1,
                 dropout=0.0, n_epochs=100, learning_rate=1e-3, weight_decay=0.0, warm_start=False,
                 warm_start_n_epoch=0.0025, lowest_train_loss=True, validation_fraction=0.05, verbose=False,
                 horizon=1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.horizon = int(max(1, horizon))

        self.n_cells = _normalize_n_cells(n_cells)
        self.dropout = dropout
        self.n_layers_per_lstm = n_layers_per_lstm

        self.lstm_layers = torch.nn.ModuleList()
        for in_features, out_features in zip([self.input_dim] + self.n_cells[: -1], self.n_cells):
            self.lstm_layers.append(torch.nn.LSTM(in_features, out_features, self.n_layers_per_lstm,
                                                  batch_first=True, dropout=0.0))
        self.head_norm = torch.nn.LayerNorm(self.n_cells[-1])
        # Output heads: per-step signed (2) or dir_mag (4); each emits `horizon` values.
        h = self.horizon
        self.slope_skip = torch.nn.Linear(self.input_dim, h)
        self.duration_skip = torch.nn.Linear(self.input_dim, h)
        init_trend_skip_connections(self.slope_skip, self.duration_skip)
        if self.output_dim == 4:
            self.mag_head = torch.nn.Linear(self.n_cells[-1], h)
            self.duration_head = torch.nn.Linear(self.n_cells[-1], h)
            self.dir_head = torch.nn.Linear(self.n_cells[-1], 2 * h)
            init_trend_regression_heads(self.mag_head, self.duration_head)
            torch.nn.init.xavier_uniform_(self.dir_head.weight, gain=0.5)
            torch.nn.init.zeros_(self.dir_head.bias)
        else:
            self.slope_head = torch.nn.Linear(self.n_cells[-1], h)
            self.duration_head = torch.nn.Linear(self.n_cells[-1], h)
            init_trend_regression_heads(self.slope_head, self.duration_head)
        self.activation = torch.nn.ReLU()
        self.softmax = torch.nn.LogSoftmax(dim=1)

        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.weight_decay = weight_decay
        self.validation_fraction = validation_fraction
        self.lowest_train_loss = lowest_train_loss
        self.warm_start_n_epoch = warm_start_n_epoch
        self.warm_start = warm_start
        if 0.0 < self.warm_start_n_epoch < 1:
            self.warm_start_n_epoch = int(self.warm_start_n_epoch * self.n_epochs)
        self.verbose = verbose
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        # self.hidden = self.init_hidden(self.n_cells[0])

        # n_gpus = torch.cuda.device_count()
        # if n_gpus > 1:
        # 	self = torch.nn.DataParallel(self, list(range(n_gpus)))
        self.to(self.device)

    def init_hidden(self, n_cells):
        # This is what we'll initialise our hidden state as
        hidden_1 = torch.empty((self.n_layers_per_lstm, self.batch_size, n_cells))
        hidden_1 = torch.nn.init.xavier_normal_(hidden_1)
        hidden_2 = torch.empty(self.n_layers_per_lstm, self.batch_size, n_cells)
        hidden_2 = torch.nn.init.xavier_normal_(hidden_2)
        hidden_1 = torch.nn.Parameter(hidden_1, requires_grad=True)
        hidden_2 = torch.nn.Parameter(hidden_2, requires_grad=True)
        return hidden_1.to(self.device), hidden_2.to(self.device)

    def forward(self, X, batch_size=None):
        if batch_size is None:
            batch_size = min(self.batch_size, len(X))
        
        # Handle different input shapes for DNN models (single node processing)
        if len(X.shape) == 3:
            # Input shape: [batch, window_size, features] - already correct for single node
            pass
        elif len(X.shape) == 2:
            # Input shape: [batch, features] - add sequence dimension
            X = X.unsqueeze(1)  # [batch, 1, features]
        else:
            raise ValueError(f"Unexpected input shape: {X.shape}. Expected [batch, window_size, features] or [batch, features]")
        
        # Raw features at the last observed step. The skip reads this, not a hidden state.
        last_feat = X[:, -1, :]
        last_layer = len(self.lstm_layers) - 1
        for layer_idx, lstm_layer in enumerate(self.lstm_layers):
            lstm_layer.flatten_parameters()
            X = lstm_layer(X)[0]
            if layer_idx != last_layer:
                X = self.activation(X.contiguous())
                X = torch.nn.functional.dropout(X, p=self.dropout, training=self.training)
        # LayerNorm sits on the final recurrent state, with no activation between them.
        X = self.head_norm(X[:, -1, :])  # [batch, features]

        # Heads (each emits `horizon` values per output)
        H = self.horizon
        if self.output_dim == 4:
            mag_pred = self.mag_head(X) + self.slope_skip(last_feat)                       # [B, H]
            duration_pred = self.duration_head(X) + self.duration_skip(last_feat)             # [B, H]
            dir_logits = self.dir_head(X).view(-1, H, 2)      # [B, H, 2]
            predictions = torch.cat(
                [mag_pred.unsqueeze(-1), duration_pred.unsqueeze(-1), dir_logits], dim=-1
            )  # [B, H, 4]
        else:
            slope_pred = self.slope_head(X) + self.slope_skip(last_feat)                   # [B, H]
            duration_pred = self.duration_head(X) + self.duration_skip(last_feat)             # [B, H]
            predictions = torch.stack([slope_pred, duration_pred], dim=-1)  # [B, H, 2]

        if H == 1:
            predictions = predictions[:, 0, :]  # [B, C] backward-compatible
        
        return predictions

    def number_of_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def fit(self, X, Y):
        if self.warm_start:
            self.n_epochs = self.warm_start_n_epoch
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate,
                                      betas=(0.9, 0.999), eps=1e-08,
                                      weight_decay=self.weight_decay, amsgrad=False)
        loss_function = torch.nn.MSELoss()
        if self.validation_fraction is not None:
            train_end = int(Y.shape[0]*(1 - self.validation_fraction))
            val_loss, stopping_counter = 0, -1
        else:
            train_end = Y.shape[0]
        if self.lowest_train_loss:
            best_parameters = self.state_dict()
            from sys import maxsize
            min_loss = maxsize
        for epoch in range(self.n_epochs):
            epoch_loss = 0
            self.train()
            for batch_slice in gen_batches(train_end, self.batch_size):
                # Forward pass
                y_pred = self(create_tensor_from_numpy(X[batch_slice]))
                loss = loss_function(y_pred, create_tensor_from_numpy(Y[batch_slice]))
                epoch_loss += loss.item() * len(Y[batch_slice])
                # Zero out gradient, else they will accumulate between epochs
                optimizer.zero_grad()
                # Backward pass
                loss.backward()
                # Update parameters
                optimizer.step()
            if self.lowest_train_loss:
                train_loss = loss_function(self(create_tensor_from_numpy(X), X.shape[0]),
                                           create_tensor_from_numpy(Y)).item()
                if train_loss < min_loss:
                    min_loss = train_loss
                    best_parameters = self.state_dict()
                if self.verbose:
                    print("Epoch ", epoch, " - batch Loss: ", train_loss)
            if self.verbose:
                print("Epoch ", epoch, " - min-batched Loss: ", epoch_loss / train_end)
            if self.validation_fraction is not None:
                temp_val_loss = loss_function(self(create_tensor_from_numpy(X[train_end:]), len(X[train_end:])),
                                              create_tensor_from_numpy(Y[train_end:])).item()
                if temp_val_loss > val_loss:
                    stopping_counter += 1
                elif temp_val_loss < val_loss:
                    stopping_counter = 0
                val_loss = temp_val_loss
                if self.verbose:
                    print("Validation Loss: ", temp_val_loss)
                if stopping_counter > 10:
                    if self.verbose:
                        print("Early Stopping")
                    break
        if self.lowest_train_loss:
            self.load_state_dict(best_parameters)
        return self

    def predict(self, X):
        self.eval()
        return detach_tensor(self.forward(torch.from_numpy(X).type(torch.FloatTensor).to(self.device), X.shape[0]))
