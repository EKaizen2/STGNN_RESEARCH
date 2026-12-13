"""Left-pad zeros must not enter z-score stats or survive as pseudo-tokens."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from preprocessing.calendar_dataset import collate_line_sequences
from stgnn.evaluation.stgnn_metrics import compute_banded_metrics
from stgnn.utils.stgnn_utils import (
    apply_window_normalization,
    compute_window_normalization_stats,
    valid_feature_mask,
)


def test_zscore_ignores_left_pads_and_restores_them():
    X = np.zeros((2, 4, 2), dtype=np.float32)
    X[0, -2:] = [[10.0, 4.0], [12.0, 6.0]]
    X[1, -1:] = [[8.0, 2.0]]
    mean, std = compute_window_normalization_stats(X, 2, line_count=np.array([2, 1]))
    real = np.array([[10.0, 4.0], [12.0, 6.0], [8.0, 2.0]], dtype=np.float32)
    assert np.allclose(mean, real.mean(axis=0))
    assert np.allclose(std, real.std(axis=0))
    padded_mean, padded_std = compute_window_normalization_stats(
        X, 2, valid_mask=np.ones(X.shape[:2], dtype=bool),
    )
    assert not np.allclose(mean, padded_mean)

    out = apply_window_normalization(X, mean, std, 2, line_count=np.array([2, 1]))
    assert np.allclose(out[0, :2], 0.0)
    assert np.allclose(out[1, :3], 0.0)
    expected = (real - mean) / std
    assert np.allclose(out[0, -2:], expected[:2])
    assert np.allclose(out[1, -1:], expected[2:])


def test_energy_mask_matches_right_aligned_tokens():
    X = np.zeros((1, 5, 3), dtype=np.float32)
    X[0, -3:] = 1.0
    mask = valid_feature_mask(X, line_count=np.array([3]))
    assert mask.tolist() == [[False, False, True, True, True]]


def test_collate_crops_the_stacked_batch():
    long = torch.zeros(20, 3)
    long[-5:] = 1
    short = torch.zeros(20, 3)
    short[-2:] = 2
    y = torch.zeros(2)
    xs, ys = collate_line_sequences([
        (long, y, torch.tensor(5)),
        (short, y, torch.tensor(2)),
    ])
    assert xs.shape == (2, 5, 3)
    assert torch.all(xs[0, -5:] == 1)
    assert torch.all(xs[1, :3] == 0)
    assert torch.all(xs[1, -2:] == 2)
    assert ys.shape == (2, 2)


def test_signed_rmse_is_mean_of_per_sample_sqrt_mse():
    y_true = np.array([[10.0, 4.0], [-20.0, 6.0]])
    y_pred = np.array([[7.0, 4.0], [-24.0, 8.0]])
    banded = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    slope_rmse = 0.5 * (3.0 + 4.0)
    dur_rmse = 0.5 * (0.0 + 2.0)
    assert np.isclose(banded["slope"]["rmse"]["mean"], slope_rmse)
    assert np.isclose(banded["duration"]["rmse"]["mean"], dur_rmse)
    assert np.isclose(banded["slope"]["mae"]["mean"], 3.5)


if __name__ == "__main__":
    test_zscore_ignores_left_pads_and_restores_them()
    test_energy_mask_matches_right_aligned_tokens()
    test_collate_crops_the_stacked_batch()
    test_signed_rmse_is_mean_of_per_sample_sqrt_mse()
    print("PASSED")


def test_trend_slope_and_duration_channels_are_zscored():
    X = np.zeros((3, 4, 5), dtype=np.float32)
    X[:, -2:, 0] = [[80.0, -80.0], [45.0, -10.0], [5.0, 60.0]]
    X[:, -2:, 1] = [[6.0, 12.0], [9.0, 14.0], [5.0, 7.0]]
    X[:, -2:, 2:] = 1.0
    mean, std = compute_window_normalization_stats(X, 5, line_count=np.array([2, 2, 2]))
    out = apply_window_normalization(X, mean, std, 5, line_count=np.array([2, 2, 2]))
    real = out[:, -2:, :2].reshape(-1, 2)
    assert np.allclose(real.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(real.std(axis=0), 1.0, atol=1e-4)
    assert np.allclose(out[:, :2], 0.0)
