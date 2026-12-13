"""
Directory layout for plots, results, checkpoints, and processed-data caches.

  {plots|results|models/checkpoints}/{dnn|stgnn}/{slope_mode}/{algorithm}/{feature}/[ticker]/...
  Across-stock STGNN and multi-ticker DNN summaries live in .../{feature}/_ACROSS/

Feature types (CLI --feature): pointdata | trend | pointrend
Input modes (CLI --eng | --raw | --csv): eng | raw | csv
Processed-data caches are keyed by feature/ticker/segmentation/error/w/h/mode (not algorithm).
"""

from __future__ import annotations

import glob
import os
from typing import List, Optional

from preprocessing.feature_mode import feature_mode_suffix, normalize_feature_mode

FEATURE_TYPES = ("pointdata", "trend", "pointrend")
STGNN_SPATIAL_MODES = ("full", "temporal_only")


def normalize_feature(feature: str) -> str:
    f = str(feature).strip().lower()
    if f not in FEATURE_TYPES:
        raise ValueError(
            f"Unknown feature type '{feature}'. Expected one of: {', '.join(FEATURE_TYPES)}"
        )
    return f


def normalize_stgnn_spatial_mode(spatial_mode: str) -> str:
    """Validate the STGNN spatial ablation mode."""
    mode = str(spatial_mode).strip().lower()
    if mode not in STGNN_SPATIAL_MODES:
        raise ValueError(
            f"Unknown STGNN spatial mode '{spatial_mode}'. "
            f"Expected one of: {', '.join(STGNN_SPATIAL_MODES)}"
        )
    return mode


def stgnn_algorithm_label(algorithm: str, spatial_mode: str = "full") -> str:
    """Artifact label; full mode keeps the historical directory layout."""
    mode = normalize_stgnn_spatial_mode(spatial_mode)
    return str(algorithm) if mode == "full" else f"{algorithm}_{mode}"


def sanitize_ticker(name: str) -> str:
    try:
        return str(name).replace("/", "-").replace(" ", "_")
    except Exception:
        return str(name)


def wh_suffix(window_size: int, horizon: int) -> str:
    """Filename token for look-back window W and prediction horizon H."""
    return f"_w{int(window_size)}_h{int(max(1, horizon))}"


def experiment_stem(
    dataset: str,
    feature: str,
    segmentation_method: str,
    error_label: str,
    algorithm: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
    nruns: int,
    seed_label: str,
) -> str:
    """Shared filename stem: dataset, feature, segmentation, error, model, slope, mode, W, H, runs, seed."""
    suffix = feature_mode_suffix(feature_mode)
    wh = wh_suffix(window_size, horizon)
    return (
        f"{dataset}_{normalize_feature(feature)}_{segmentation_method}_err{error_label}"
        f"_{algorithm}_{slope_mode}{suffix}{wh}_nruns{int(nruns)}_seed{seed_label}"
    )


def checkpoint_filename(
    artifact_stem: Optional[str],
    run_tag: Optional[str],
    kind: str,
    error_label: Optional[str] = None,
) -> str:
    """Checkpoint name. `kind` is step3, best, or refit."""
    bits = [str(part) for part in (artifact_stem, run_tag, kind) if part]
    name = "_".join(bits) if bits else str(kind)
    if error_label and f"err{error_label}" not in name:
        name = f"{name}_err{error_label}"
    return f"{name}.pt"


# --- Processed data (no algorithm in path) ---

def dnn_processed_dir(feature: str) -> str:
    return os.path.join("processed_data", "dnn", normalize_feature(feature))


def dnn_processed_basename(
    ticker: str,
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> str:
    suffix = feature_mode_suffix(feature_mode)
    slope_suffix = f"_{slope_mode}"
    wh = wh_suffix(window_size, horizon)
    return (
        f"dnn_processed_data_{ticker}_{normalize_feature(feature)}_dynamic_"
        f"{segmentation_method}_err{error_label}{slope_suffix}{suffix}{wh}.pkl"
    )


def dnn_processed_path(
    ticker: str,
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> str:
    return os.path.join(
        dnn_processed_dir(feature),
        dnn_processed_basename(
            ticker, feature, segmentation_method, error_label,
            slope_mode, feature_mode, window_size, horizon,
        ),
    )


def find_dnn_processed_pickle(
    ticker: str,
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> Optional[str]:
    mode = normalize_feature_mode(feature_mode)
    exact = dnn_processed_path(
        ticker, feature, segmentation_method, error_label,
        slope_mode, mode, window_size, horizon,
    )
    if os.path.exists(exact):
        return exact
    wh = wh_suffix(window_size, horizon)
    mode_suffix = feature_mode_suffix(mode)
    legacy_exact = os.path.join(
        "processed_data",
        dnn_processed_basename(
            ticker, feature, segmentation_method, error_label,
            slope_mode, mode, window_size, horizon,
        ),
    )
    if os.path.exists(legacy_exact):
        return legacy_exact
    if mode == "eng":
        for base_dir in (dnn_processed_dir(feature), "processed_data"):
            legacy_path = os.path.join(
                base_dir,
                dnn_processed_basename(
                    ticker, feature, segmentation_method, error_label,
                    slope_mode, "eng", window_size, horizon,
                ),
            )
            if os.path.exists(legacy_path):
                return legacy_path
    pattern_new = os.path.join(
        dnn_processed_dir(feature),
        f"dnn_processed_data_{ticker}_{normalize_feature(feature)}_dynamic_"
        f"{segmentation_method}_err{error_label}_{slope_mode}*{wh}.pkl",
    )
    pattern_legacy = os.path.join(
        "processed_data",
        f"dnn_processed_data_{ticker}_{normalize_feature(feature)}_dynamic_"
        f"{segmentation_method}_err{error_label}_{slope_mode}*{wh}.pkl",
    )
    matches: List[str] = []
    for pat in (pattern_new, pattern_legacy):
        matches.extend(
            f for f in glob.glob(pat)
            if f.endswith(f"{mode_suffix}{wh}.pkl")
            or (mode == "eng" and f.endswith(f"_eng{wh}.pkl"))
        )
    if matches:
        return max(matches, key=os.path.getctime)
    return None


def stgnn_processed_dir(feature: str) -> str:
    return os.path.join("stgnn", "processed_data", normalize_feature(feature))


def stgnn_processed_basename(
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> str:
    suffix = feature_mode_suffix(feature_mode)
    slope_suffix = f"_{slope_mode}"
    wh = wh_suffix(window_size, horizon)
    return (
        f"stgnn_processed_data_{normalize_feature(feature)}_dynamic_"
        f"{segmentation_method}_err{error_label}{slope_suffix}{suffix}{wh}.pkl"
    )


def stgnn_processed_path(
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> str:
    return os.path.join(
        stgnn_processed_dir(feature),
        stgnn_processed_basename(
            feature, segmentation_method, error_label,
            slope_mode, feature_mode, window_size, horizon,
        ),
    )


def find_stgnn_processed_pickle(
    feature: str,
    segmentation_method: str,
    error_label: str,
    slope_mode: str,
    feature_mode: str,
    window_size: int,
    horizon: int,
) -> Optional[str]:
    mode = normalize_feature_mode(feature_mode)
    exact = stgnn_processed_path(
        feature, segmentation_method, error_label,
        slope_mode, mode, window_size, horizon,
    )
    if os.path.exists(exact):
        return exact
    legacy = os.path.join(
        "stgnn", "processed_data",
        stgnn_processed_basename(
            feature, segmentation_method, error_label,
            slope_mode, mode, window_size, horizon,
        ),
    )
    if os.path.exists(legacy):
        return legacy
    if mode == "eng":
        legacy_eng = os.path.join(
            stgnn_processed_dir(feature),
            stgnn_processed_basename(
                feature, segmentation_method, error_label,
                slope_mode, "eng", window_size, horizon,
            ),
        )
        if os.path.exists(legacy_eng):
            return legacy_eng
    return None


# --- Plot / result roots: {pipeline}/{slope_mode}/{algorithm}/... ---

def _dnn_algo_root(slope_mode: str, algorithm: str) -> str:
    return os.path.join("plots", "dnn", slope_mode, algorithm)


def _results_dnn_algo_root(slope_mode: str, algorithm: str) -> str:
    return os.path.join("results", "dnn", slope_mode, algorithm)


def dnn_plot_root(slope_mode: str, algorithm: str, feature: str, ticker: str) -> str:
    return os.path.join(
        _dnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
        sanitize_ticker(ticker),
    )


def dnn_train_val_plot_dir(slope_mode: str, algorithm: str, feature: str, ticker: str) -> str:
    return os.path.join(dnn_plot_root(slope_mode, algorithm, feature, ticker), "train_val")


def dnn_forecast_plot_dir(slope_mode: str, algorithm: str, feature: str, ticker: str) -> str:
    return os.path.join(dnn_plot_root(slope_mode, algorithm, feature, ticker), "targets")


def dnn_results_dir(
    slope_mode: str,
    algorithm: str,
    feature: str,
    ticker: str,
    output: Optional[str] = None,
) -> str:
    if output is not None:
        return os.path.join(output, sanitize_ticker(ticker))
    return os.path.join(
        _results_dnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
        sanitize_ticker(ticker),
    )


def dnn_prediction_dir(slope_mode: str, algorithm: str, feature: str, ticker: str) -> str:
    return os.path.join(
        _results_dnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
        sanitize_ticker(ticker),
        "prediction",
    )


def dnn_combined_results_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(
        _results_dnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
        "_ACROSS",
    )


def dnn_checkpoint_dir(slope_mode: str, algorithm: str, feature: str, ticker: str) -> str:
    return os.path.join(
        "models", "checkpoints", "dnn", slope_mode, algorithm,
        normalize_feature(feature), sanitize_ticker(ticker),
    )


def _stgnn_algo_root(slope_mode: str, algorithm: str) -> str:
    return os.path.join("plots", "stgnn", slope_mode, algorithm)


def _results_stgnn_algo_root(slope_mode: str, algorithm: str) -> str:
    return os.path.join("results", "stgnn", slope_mode, algorithm)


def stgnn_feature_plot_root(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(_stgnn_algo_root(slope_mode, algorithm), normalize_feature(feature))


def stgnn_train_val_plot_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(stgnn_feature_plot_root(slope_mode, algorithm, feature), "train_val")


def stgnn_forecast_plot_root(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(stgnn_feature_plot_root(slope_mode, algorithm, feature), "targets")


def stgnn_adj_plot_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(stgnn_feature_plot_root(slope_mode, algorithm, feature), "adj_matrix")


def stgnn_centrality_plot_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(stgnn_feature_plot_root(slope_mode, algorithm, feature), "centrality")


def stgnn_results_dir(
    slope_mode: str,
    algorithm: str,
    feature: str,
    ticker: Optional[str] = None,
    output: Optional[str] = None,
) -> str:
    if output is not None:
        if ticker is not None:
            return os.path.join(output, sanitize_ticker(ticker))
        return os.path.join(output, "_ACROSS")
    base = os.path.join(
        _results_stgnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
    )
    if ticker is not None:
        return os.path.join(base, sanitize_ticker(ticker))
    return base


def stgnn_prediction_dir(
    slope_mode: str,
    algorithm: str,
    feature: str,
    ticker: Optional[str] = None,
) -> str:
    return os.path.join(
        stgnn_results_dir(slope_mode, algorithm, feature, ticker=ticker),
        "prediction",
    )


def stgnn_combined_results_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(
        _results_stgnn_algo_root(slope_mode, algorithm),
        normalize_feature(feature),
        "_ACROSS",
    )


def stgnn_across_prediction_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(stgnn_combined_results_dir(slope_mode, algorithm, feature), "prediction")


def stgnn_checkpoint_dir(slope_mode: str, algorithm: str, feature: str) -> str:
    return os.path.join(
        "models", "checkpoints", "stgnn", slope_mode, algorithm, normalize_feature(feature),
    )
