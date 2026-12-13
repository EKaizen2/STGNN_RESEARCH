"""
Horizon-aware scalar metrics for training loops.

Held-out test reporting uses ``compute_banded_metrics`` (per test sample, pool
middle axes such as horizon H and STGNN nodes N, then summarize across samples).

Walk-forward / refit epoch logs must use the same pooling so H > 1 is not
collapsed into a single global RMSE over all (sample, h) pairs.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from stgnn.evaluation.stgnn_metrics import compute_banded_metrics


def epoch_scalar_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_names: Sequence[str] = ("slope", "duration"),
) -> Dict[str, float]:
    """
    Return scalar RMSE / MAE / sMAPE per output channel for one train or val pass.

    Each scalar is the *mean* of per-sample metric values, where sample s pools
    all axes between batch and channel (e.g. horizon steps, graph nodes).

    Accepts DNN shapes [B, C], [B, H, C] and STGNN [B, N, C], [B, N, H, C].
    """
    banded = compute_banded_metrics(y_true, y_pred, output_names)

    def _mean(name: str, metric: str) -> float:
        return float(banded.get(name, {}).get(metric, {}).get("mean", 0.0))

    out: Dict[str, float] = {}
    for name in output_names:
        out[f"rmse_{name}"] = _mean(name, "rmse")
        out[f"mae_{name}"] = _mean(name, "mae")
        out[f"smape_{name}"] = _mean(name, "smape")
    return out


def masked_pair(y_true, y_pred, mask):
    """Copy arrays and set unlabelled positions to NaN so metrics skip them."""
    y_np = np.asarray(y_true, dtype=np.float64).copy()
    p_np = np.asarray(y_pred, dtype=np.float64).copy()
    if mask is None:
        return y_np, p_np
    good = np.asarray(mask) > 0
    bad = ~good
    while bad.ndim < y_np.ndim:
        bad = np.expand_dims(bad, axis=-1)
    y_np[np.broadcast_to(bad, y_np.shape)] = np.nan
    p_np[np.broadcast_to(bad, p_np.shape)] = np.nan
    return y_np, p_np


def epoch_slope_duration_vectors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backward-compatible (rmse_slope, rmse_duration, mae_*, smape_*) for walk-forward.
    """
    m = epoch_scalar_metrics(y_true, y_pred, ("slope", "duration"))
    return (
        m["rmse_slope"],
        m["rmse_duration"],
        m["mae_slope"],
        m["mae_duration"],
        m["smape_slope"],
        m["smape_duration"],
    )
