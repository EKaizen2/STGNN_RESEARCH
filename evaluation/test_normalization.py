"""
Test-set input normalization aligned with walk-forward best-step training.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from stgnn.utils.stgnn_utils import apply_window_normalization, compute_window_normalization_stats


def normalization_stats_for_test(
    history: Optional[Sequence[Dict[str, Any]]],
    best_step: int,
    X_trainval: np.ndarray,
    norm_feature_dim: int,
    *,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Prefer train-only stats from the walk-forward step that produced best_model.

    Falls back to stats on all pre-test trainval samples if history lacks norm fields.
    """
    dim = int(norm_feature_dim or 0)
    if dim <= 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, 0

    if history and best_step >= 1:
        idx = int(best_step) - 1
        if 0 <= idx < len(history):
            entry = history[idx]
            mean = entry.get("norm_mean")
            std = entry.get("norm_std")
            step_dim = int(entry.get("norm_input_dim", dim) or 0)
            if mean is not None and std is not None:
                if verbose:
                    print(
                        f"[TEST NORM] Using walk-forward step {best_step} train-only "
                        f"normalization (train_size={entry.get('train_size', '?')})."
                    )
                return (
                    np.asarray(mean, dtype=np.float32),
                    np.asarray(std, dtype=np.float32),
                    step_dim,
                )

    if verbose:
        print(
            "[TEST NORM] Walk-forward norm stats unavailable; "
            "using full trainval slice (pre-test only)."
        )
    mean, std = compute_window_normalization_stats(X_trainval, dim)
    return mean, std, dim


def normalize_test_inputs(
    X_test: np.ndarray,
    history: Optional[Sequence[Dict[str, Any]]],
    best_step: int,
    X_trainval: np.ndarray,
    norm_feature_dim: int,
    *,
    refit_meta: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> np.ndarray:
    dim = int(norm_feature_dim or 0)
    if dim > 0 and refit_meta is not None:
        mean = refit_meta.get("norm_mean")
        std = refit_meta.get("norm_std")
        step_dim = int(refit_meta.get("norm_input_dim", dim) or 0)
        if mean is not None and std is not None:
            if verbose:
                print(
                    "[TEST NORM] Using trainval-refit train-only normalization "
                    f"(refit_train_size={refit_meta.get('refit_train_size', '?')})."
                )
            return apply_window_normalization(
                X_test,
                np.asarray(mean, dtype=np.float32),
                np.asarray(std, dtype=np.float32),
                step_dim,
            )

    mean, std, dim = normalization_stats_for_test(
        history,
        best_step,
        X_trainval,
        norm_feature_dim,
        verbose=verbose,
    )
    return apply_window_normalization(X_test, mean, std, dim)
