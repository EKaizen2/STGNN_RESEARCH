"""Horizon-aware metric pooling (H >= 1) for DNN and STGNN."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from evaluation.horizon_metrics import epoch_scalar_metrics, epoch_slope_duration_vectors
from evaluation.trend_plotter import add_horizon_axis
from stgnn.evaluation.stgnn_metrics import compute_banded_metrics


def test_unlabelled_nodes_are_excluded_from_rmse():
    y_true = np.array([[[1.0, 4.0], [100.0, 100.0]],
                       [[2.0, 4.0], [3.0, 6.0]]], dtype=float)
    y_pred = np.zeros_like(y_true)
    y_true[0, 1] = np.nan
    y_pred[0, 1] = np.nan
    banded = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    rmse0 = float(np.sqrt(1.0))
    rmse1 = float(np.sqrt(np.mean([4.0, 9.0])))
    assert np.isclose(banded["slope"]["rmse"]["mean"], (rmse0 + rmse1) / 2.0)


def test_add_horizon_axis_dnn_h3():
    y = np.arange(12, dtype=float).reshape(2, 3, 2)
    yh, h = add_horizon_axis(y, "dnn")
    assert h == 3
    assert yh.shape == (2, 3, 2)


def test_banded_pools_horizon_per_sample_not_globally():
    """H=3: per-sample RMSE uses all 3 steps; global flatten would differ."""
    y_true = np.array([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
                       [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]], dtype=float)
    y_pred = np.zeros_like(y_true)
    banded = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    # Sample 0: slopes err [1,2,3] -> rmse = sqrt(14/3); sample 1 -> 0
    rmse_s0 = float(np.sqrt(np.mean([1.0, 4.0, 9.0])))
    rmse_s1 = 0.0
    assert np.isclose(banded["slope"]["rmse"]["mean"], (rmse_s0 + rmse_s1) / 2.0)
    # Global flatten over 6 slope values would give sqrt(mean([1,4,9,0,0,0])) != above
    global_rmse = float(np.sqrt(np.mean((y_true[..., 0] - y_pred[..., 0]) ** 2)))
    assert not np.isclose(banded["slope"]["rmse"]["mean"], global_rmse)


def test_epoch_scalar_matches_banded_mean():
    y_true = np.random.randn(5, 4, 2).astype(float)
    y_pred = y_true + 0.1 * np.random.randn(5, 4, 2)
    scalars = epoch_scalar_metrics(y_true, y_pred)
    banded = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    assert np.isclose(scalars["rmse_slope"], banded["slope"]["rmse"]["mean"])
    assert np.isclose(scalars["smape_duration"], banded["duration"]["smape"]["mean"])


def test_stgnn_shape_pools_nodes_and_horizon_per_sample():
    """[S, N, H, C]: each sample pools N*H elements."""
    y_true = np.ones((2, 3, 2, 2), dtype=float)
    y_pred = np.zeros((2, 3, 2, 2), dtype=float)
    banded = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    # 3 nodes * 2 horizons = 6 unit errors per sample -> rmse = 1.0
    assert np.isclose(banded["slope"]["rmse"]["mean"], 1.0)
    assert np.isclose(banded["slope"]["rmse"]["min"], 1.0)


def test_epoch_slope_duration_vectors_h1_backward_compatible():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.1, 2.1], [2.9, 4.2]])
    rs, rd, _, _, _, _ = epoch_slope_duration_vectors(y_true, y_pred)
    b = compute_banded_metrics(y_true, y_pred)
    assert np.isclose(rs, b["slope"]["rmse"]["mean"])


if __name__ == "__main__":
    test_unlabelled_nodes_are_excluded_from_rmse()
    test_add_horizon_axis_dnn_h3()
    test_banded_pools_horizon_per_sample_not_globally()
    test_epoch_scalar_matches_banded_mean()
    test_stgnn_shape_pools_nodes_and_horizon_per_sample()
    test_epoch_slope_duration_vectors_h1_backward_compatible()
    print("All horizon metric tests passed.")
