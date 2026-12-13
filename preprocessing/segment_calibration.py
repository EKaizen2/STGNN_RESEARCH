"""
Per-ticker PLA error calibration and segment manifest for aligned STGNN/DNN preprocessing.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from stgnn.preprocessing.stgnn_segment import (
    stgnn_bottomup_segment,
    stgnn_create_segment,
    stgnn_topdown_segment,
    stgnn_slidingwindow_segment,
)

DEFAULT_MANIFEST_DIR = os.path.join("hyperparameters", "segmentation")
DEFAULT_TARGETS = {
    "segments_min": 1500,
    "segments_max": 2000,
    "median_duration_min": 3.0,
    "median_duration_max": 10.0,
    "s_min_floor": 1000,
}
ERROR_SEARCH_MIN = 1e2
ERROR_SEARCH_MAX = 1e8


def default_manifest_path(
    dataset: str = "jse_data",
    segmentation_method: str = "bottomup",
) -> str:
    return os.path.join(
        DEFAULT_MANIFEST_DIR,
        f"{dataset}_{segmentation_method}_segment_manifest.json",
    )


def _sanitize_close(series: np.ndarray) -> np.ndarray:
    node = np.asarray(series, dtype=np.float64).reshape(-1)
    bad = np.isnan(node) | np.isinf(node)
    if np.any(bad):
        node = pd.Series(node).replace([np.inf, -np.inf], np.nan).ffill().bfill().values
    return node.astype(np.float64)


def segment_close_series(
    close: np.ndarray,
    error_threshold: float,
    method: str = "bottomup",
) -> List[Tuple[float, float, float, float]]:
    """Bottom-up (etc.) PLA segments for one close series."""
    close = np.asarray(close, dtype=np.float64).reshape(-1)
    if close.size == 0:
        return []
    if not np.isfinite(close).all():
        close = _sanitize_close(close)
    if method == "bottomup":
        segments = stgnn_bottomup_segment(close, stgnn_create_segment, float(error_threshold))
    elif method == "topdown":
        segments = stgnn_topdown_segment(close, stgnn_create_segment, float(error_threshold))
    elif method == "slidingwindow":
        segments = stgnn_slidingwindow_segment(close, stgnn_create_segment, float(error_threshold))
    else:
        raise ValueError(f"Unknown segmentation method: {method}")
    return [tuple(seg) for seg in segments if seg[2] > seg[0]]


def segment_metrics_from_segments(
    segments: List[Tuple[float, float, float, float]],
) -> Dict[str, float]:
    if not segments:
        return {
            "segments": 0,
            "median_duration": 0.0,
            "mean_duration": 0.0,
            "median_abs_slope_deg": 0.0,
        }
    durations = []
    slopes = []
    for x0, y0, x1, y1 in segments:
        dx = x1 - x0
        grad = (y1 - y0) / dx if dx != 0 else 0.0
        slopes.append(float(np.degrees(np.arctan(grad))))
        durations.append(float(abs(x1 - x0 + 1)))
    abs_slopes = np.abs(np.asarray(slopes, dtype=np.float64))
    return {
        "segments": int(len(segments)),
        "median_duration": float(np.median(durations)),
        "mean_duration": float(np.mean(durations)),
        "median_abs_slope_deg": float(np.median(abs_slopes)),
    }


def analyze_close_series(close: np.ndarray) -> Dict[str, float]:
    close = _sanitize_close(close)
    rets = np.diff(close) / np.maximum(close[:-1], 1e-12) * 100.0
    return {
        "calendar_length": int(len(close)),
        "close_min": float(np.min(close)),
        "close_max": float(np.max(close)),
        "close_mean": float(np.mean(close)),
        "daily_return_std_pct": float(np.std(rets)) if len(rets) else 0.0,
        "daily_return_abs_mean_pct": float(np.mean(np.abs(rets))) if len(rets) else 0.0,
    }


def _in_target_band(metrics: Dict[str, float], targets: Dict[str, Any]) -> bool:
    n = metrics["segments"]
    md = metrics["median_duration"]
    return (
        targets["segments_min"] <= n <= targets["segments_max"]
        and targets["median_duration_min"] <= md <= targets["median_duration_max"]
    )


def _score_metrics(metrics: Dict[str, float], targets: Dict[str, Any]) -> float:
    """Lower is better. Penalize violations of segment count and duration bands."""
    n = metrics["segments"]
    md = metrics["median_duration"]
    score = 0.0
    if n < targets["segments_min"]:
        score += (targets["segments_min"] - n) * 10.0
    elif n > targets["segments_max"]:
        score += (n - targets["segments_max"]) * 10.0
    if md < targets["median_duration_min"]:
        score += (targets["median_duration_min"] - md) * 50.0
    elif md > targets["median_duration_max"]:
        score += (md - targets["median_duration_max"]) * 50.0
    seg_mid = 0.5 * (targets["segments_min"] + targets["segments_max"])
    dur_mid = 0.5 * (targets["median_duration_min"] + targets["median_duration_max"])
    score += abs(n - seg_mid) * 0.01
    score += abs(md - dur_mid) * 0.1
    return float(score)


def calibrate_error_for_ticker(
    close: np.ndarray,
    method: str = "bottomup",
    targets: Optional[Dict[str, Any]] = None,
    error_bounds: Tuple[float, float] = (ERROR_SEARCH_MIN, ERROR_SEARCH_MAX),
    num_samples: int = 24,
) -> Dict[str, Any]:
    """
    Search error threshold so segment count and median duration land in target bands.
    """
    targets = dict(DEFAULT_TARGETS if targets is None else targets)
    close = _sanitize_close(close)
    analysis = analyze_close_series(close)

    lo, hi = float(error_bounds[0]), float(error_bounds[1])
    candidates = np.logspace(np.log10(lo), np.log10(hi), int(num_samples))
    best: Optional[Dict[str, Any]] = None
    best_score = float("inf")

    for err in candidates:
        segs = segment_close_series(close, float(err), method=method)
        metrics = segment_metrics_from_segments(segs)
        metrics["error"] = float(err)
        score = _score_metrics(metrics, targets)
        if score < best_score:
            best_score = score
            best = {
                **analysis,
                **metrics,
                "error": float(err),
                "in_target_band": _in_target_band(metrics, targets),
            }

    if best is None:
        raise RuntimeError("Calibration failed: no candidate error evaluated.")

    # Refine around best with a narrower log search
    center = float(best["error"])
    refine = np.logspace(np.log10(center * 0.2), np.log10(center * 5.0), 16)
    for err in refine:
        segs = segment_close_series(close, float(err), method=method)
        metrics = segment_metrics_from_segments(segs)
        score = _score_metrics(metrics, targets)
        if score < best_score:
            best_score = score
            best = {
                **analysis,
                **metrics,
                "error": float(err),
                "in_target_band": _in_target_band(metrics, targets),
            }

    return best


def build_segment_manifest(
    ticker_to_close: Dict[str, np.ndarray],
    segmentation_method: str = "bottomup",
    targets: Optional[Dict[str, Any]] = None,
    dataset: str = "jse_data",
) -> Dict[str, Any]:
    """
    Calibrate every ticker, compute S_common, and record kept/dropped tickers.
    """
    targets = dict(DEFAULT_TARGETS if targets is None else targets)
    ticker_entries: Dict[str, Dict[str, Any]] = {}
    dropped: List[str] = []
    kept: List[str] = []

    for ticker in sorted(ticker_to_close.keys()):
        close = ticker_to_close[ticker]
        try:
            entry = calibrate_error_for_ticker(close, method=segmentation_method, targets=targets)
            ticker_entries[ticker] = entry
            if entry["segments"] >= targets["s_min_floor"]:
                kept.append(ticker)
            else:
                dropped.append(ticker)
        except Exception as exc:
            dropped.append(ticker)
            ticker_entries[ticker] = {
                "error": None,
                "segments": 0,
                "median_duration": 0.0,
                "calibration_error": str(exc),
            }

    if not kept:
        raise ValueError(
            f"No tickers met s_min_floor={targets['s_min_floor']}. "
            f"Dropped {len(dropped)} ticker(s). Relax targets or fix data."
        )

    s_common = int(min(ticker_entries[t]["segments"] for t in kept))
    manifest = {
        "version": 1,
        "dataset": dataset,
        "segmentation_method": segmentation_method,
        "trim_policy": "last",
        "alignment_mode": "manifest",
        "targets": targets,
        "s_common": s_common,
        "kept_tickers": kept,
        "dropped_tickers": dropped,
        "tickers": ticker_entries,
    }
    return manifest


def save_segment_manifest(manifest: Dict[str, Any], path: str) -> str:
    manifest["manifest_name"] = manifest_label(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def load_segment_manifest(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if "s_common" not in manifest or "tickers" not in manifest:
        raise ValueError(f"Invalid segment manifest: {path}")
    manifest.setdefault("manifest_name", manifest_label(path))
    return manifest


def manifest_label(path_or_name: str) -> str:
    """Short manifest id for results/plots (filename stem, no directory or .json)."""
    base = os.path.basename(str(path_or_name))
    if base.endswith(".json"):
        return base[:-5]
    return base


def manifest_labels_match(stored: Optional[str], current: str) -> bool:
    """True if stored metadata label matches the current manifest path or name."""
    if not stored:
        return False
    return manifest_label(stored) == manifest_label(current)


def align_manifest_with_method(
    dataset: str,
    segmentation_method: str,
    segment_manifest: str,
    default_manifest: str,
) -> str:
    """Keep --segmentation-method and --segment-manifest on the same PLA method.

    The default manifest follows the method flag. An explicit manifest that
    names a different method is rejected instead of silently replacing the flag.
    """
    method = str(segmentation_method).strip().lower()
    if os.path.abspath(segment_manifest) == os.path.abspath(default_manifest):
        chosen = default_manifest_path(dataset, method)
        if not os.path.exists(chosen):
            raise ValueError(
                f"No segment manifest for --segmentation-method {method}: {chosen}"
            )
        return chosen
    stored = load_segment_manifest(segment_manifest).get("segmentation_method")
    if stored and str(stored).strip().lower() != method:
        raise ValueError(
            f"--segmentation-method {method} does not match manifest method "
            f"{stored} ({segment_manifest})"
        )
    return segment_manifest


def resolve_segment_manifest(
    segment_manifest: Optional[Union[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """
    Load manifest dict and return (manifest, path_used, label_for_artifacts).

    Uses DEFAULT path from default_manifest_path() when segment_manifest is None.
    """
    if segment_manifest is None:
        path = default_manifest_path()
        return load_segment_manifest(path), path, manifest_label(path)
    if isinstance(segment_manifest, dict):
        path = segment_manifest.get("_source_path", default_manifest_path())
        label = segment_manifest.get("manifest_name") or manifest_label(path)
        return segment_manifest, path, label
    path = str(segment_manifest)
    return load_segment_manifest(path), path, manifest_label(path)


def manifest_cache_tag(manifest: Dict[str, Any]) -> str:
    return f"sc{int(manifest['s_common'])}"


def format_error_label(error_value: float) -> str:
    s = f"{float(error_value):.8f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def stgnn_manifest_error_label(manifest: Dict[str, Any], manifest_path: Optional[str] = None) -> str:
    name = manifest.get("manifest_name") or manifest_label(manifest_path or default_manifest_path())
    return f"{name}_{manifest_cache_tag(manifest)}"


def dnn_manifest_error_label(
    manifest: Dict[str, Any],
    ticker: str,
    manifest_path: Optional[str] = None,
) -> str:
    err = get_ticker_error(manifest, ticker)
    name = manifest.get("manifest_name") or manifest_label(manifest_path or default_manifest_path())
    return f"{name}_{manifest_cache_tag(manifest)}_err{format_error_label(err)}"


def get_ticker_error(manifest: Dict[str, Any], ticker: str) -> float:
    tickers = manifest.get("tickers", {})
    if ticker not in tickers:
        raise KeyError(f"Ticker '{ticker}' not in segment manifest.")
    entry = tickers[ticker]
    if entry.get("error") is None:
        raise ValueError(f"Ticker '{ticker}' has no calibrated error in manifest.")
    return float(entry["error"])


def build_manifest_from_raw_dict(
    raw_data: Dict[str, pd.DataFrame],
    segmentation_method: str = "bottomup",
    targets: Optional[Dict[str, Any]] = None,
    dataset: str = "jse_data",
) -> Dict[str, Any]:
    ticker_to_close = {}
    for ticker, df in raw_data.items():
        df_l = df.rename(columns=str.lower)
        if "close" not in df_l.columns:
            raise KeyError(f"Ticker '{ticker}' missing 'close' column.")
        ticker_to_close[str(ticker)] = df_l["close"].values
    return build_segment_manifest(
        ticker_to_close,
        segmentation_method=segmentation_method,
        targets=targets,
        dataset=dataset,
    )


def calibrate_manifest_from_csv(
    csv_path: str,
    segmentation_method: str = "bottomup",
    targets: Optional[Dict[str, Any]] = None,
    dataset: str = "jse_data",
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    from datasets.loader import load_multi_stock_features_csv

    raw, _ = load_multi_stock_features_csv(csv_path, date_col="Date", ticker_col="Ticker")
    manifest = build_manifest_from_raw_dict(
        raw,
        segmentation_method=segmentation_method,
        targets=targets,
        dataset=dataset,
    )
    if save_path is None:
        save_path = default_manifest_path(dataset, segmentation_method)
    save_segment_manifest(manifest, save_path)
    return manifest
