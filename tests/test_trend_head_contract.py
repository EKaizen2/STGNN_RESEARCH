"""Shared dual-head adaptation and optimization-contract checks."""

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dnn_main import load_hyperparameters as load_dnn_hyperparameters
from evaluation.walkforward_loss import (
    compute_head_scales_from_train,
    dual_output_training_loss,
    weighted_val_rmse_stop_metric,
)
from models.bohb_lstm_regressor import BOHBLSTMRegressor
from models.tcn import TCN
from models.trend_head_utils import DURATION_BIAS, HEAD_XAVIER_GAIN
from stgnn.run.stgnn_main import load_hyperparameters as load_stgnn_hyperparameters
from tests.test_stgnn_spatial_modes import (
    FEATURES,
    HORIZON,
    NODES,
    WINDOW,
    _builders,
)


MODEL_NAMES = ("lstm", "tcn", "gwn", "astgcn", "stgat", "dygraphformer")


def _models():
    models = {
        "lstm": BOHBLSTMRegressor(
            FEATURES, 2, [4], 8, dropout=0.0, horizon=HORIZON,
        ),
        "tcn": TCN(
            FEATURES, 2, [4], kernel_size=2, dropout=0.0,
            batch_size=8, horizon=HORIZON,
        ),
    }
    stgnn = _builders("full")
    for name in MODEL_NAMES[2:]:
        models[name] = stgnn[name]()
    return models


def _modules(value):
    return list(value) if isinstance(value, nn.ModuleList) else [value]


def _xavier_bound(weight, gain):
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(weight)
    return float(gain) * math.sqrt(6.0 / float(fan_in + fan_out))


def test_all_six_models_share_the_head_initialization_contract():
    assert HEAD_XAVIER_GAIN == 0.5
    assert DURATION_BIAS == 2.0
    for name, model in _models().items():
        assert isinstance(model.head_norm, nn.LayerNorm), name
        for skip_name in ("slope_skip", "duration_skip"):
            skip = getattr(model, skip_name)
            assert torch.count_nonzero(skip.bias).item() == 0, (name, skip_name)
            assert float(skip.weight.detach().abs().max()) <= _xavier_bound(
                skip.weight, HEAD_XAVIER_GAIN,
            ) + 1e-7

        slope_heads = getattr(model, "slope_head", None)
        if slope_heads is None:
            slope_heads = model.slope_heads
        duration_heads = getattr(model, "duration_head", None)
        if duration_heads is None:
            duration_heads = model.duration_heads
        for head in _modules(slope_heads):
            assert torch.count_nonzero(head.bias).item() == 0, name
            assert float(head.weight.detach().abs().max()) <= _xavier_bound(
                head.weight, HEAD_XAVIER_GAIN,
            ) + 1e-7
        for head in _modules(duration_heads):
            assert torch.allclose(
                head.bias.detach(), torch.full_like(head.bias.detach(), DURATION_BIAS),
            ), name
            assert float(head.weight.detach().abs().max()) <= _xavier_bound(
                head.weight, HEAD_XAVIER_GAIN,
            ) + 1e-7


def test_adaptive_graph_vectors_use_xavier_initialization():
    models = _models()
    for name in ("gwn", "astgcn", "stgat"):
        model = models[name]
        for vector_name in ("nodevec1", "nodevec2"):
            vector = getattr(model, vector_name)
            assert torch.isfinite(vector).all(), (name, vector_name)
            assert float(vector.detach().abs().max()) <= _xavier_bound(vector, 1.0) + 1e-7


def test_json_loss_weights_are_the_runtime_source_of_truth():
    with open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "hyperparameters",
            "hyperparameters.json",
        ),
        "r",
    ) as handle:
        source = json.load(handle)
    for algorithm in ("lstm", "tcn"):
        walkforward = load_dnn_hyperparameters(algorithm)["walkforward_params"]
        key = "bohb_lstm_regressor" if algorithm == "lstm" else algorithm
        assert walkforward["slope_weight"] == source[key]["walkforward_params"]["slope_weight"]
        assert walkforward["duration_weight"] == source[key]["walkforward_params"]["duration_weight"]
    for algorithm in ("gwn", "astgcn", "stgat", "dygraphformer"):
        walkforward = load_stgnn_hyperparameters(algorithm)["walkforward_params"]
        assert walkforward["slope_weight"] == source[algorithm]["walkforward_params"]["slope_weight"]
        assert walkforward["duration_weight"] == source[algorithm]["walkforward_params"]["duration_weight"]


def test_all_six_models_reduce_the_shared_dual_output_loss():
    torch.manual_seed(5)
    rng = np.random.RandomState(5)
    scales = compute_head_scales_from_train(
        np.stack([rng.normal(0, 10, 256), rng.normal(10, 3, 256)], axis=-1).astype(np.float32),
    )
    for name, model in _models().items():
        device = next(model.parameters()).device
        if name in ("lstm", "tcn"):
            x = torch.randn(8, WINDOW, FEATURES, device=device)
            target = torch.zeros(8, HORIZON, 2, device=device)
        else:
            x = torch.randn(4, NODES, WINDOW, FEATURES, device=device)
            target = torch.zeros(4, NODES, HORIZON, 2, device=device)
        target[..., 0] = 15.0
        target[..., 1] = 5.0

        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            prediction = model(x)
            loss, _ = dual_output_training_loss(
                prediction, target, scales,
                slope_weight=0.5, duration_weight=0.5,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < losses[0], (name, losses[0], losses[-1])


def test_loss_weights_set_the_effective_head_shares():
    rng = np.random.RandomState(0)
    y = np.stack([rng.normal(0, 60, 4096), rng.normal(10, 3, 4096)], axis=-1).astype(np.float32)
    scales = compute_head_scales_from_train(y, 10.0)
    target = torch.from_numpy(y)
    mean_pred = torch.from_numpy(np.broadcast_to(y.mean(axis=0), y.shape).copy())
    _, parts = dual_output_training_loss(
        mean_pred, target, scales, slope_weight=0.7, duration_weight=0.3,
        huber_delta_slope_deg=10.0,
    )
    # A train-mean predictor scores 1.0 on each normalised term, so the
    # JSON weights are the actual shares regardless of the units.
    assert abs(float(parts["slope_or_mag"]) - 1.0) < 1e-3
    assert abs(float(parts["duration"]) - 1.0) < 1e-3
    stop = weighted_val_rmse_stop_metric(
        scales["sigma_slope"], scales["sigma_duration"], 0.7, 0.3, scales,
    )
    assert abs(stop - 1.0) < 1e-6
