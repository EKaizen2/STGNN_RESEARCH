"""Calendar-anchored STGNN preprocessing. Replaces event-rank s_common windows."""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, Optional, Union

from datasets.loader import CAUSAL_FILL_VERSION
from evaluation.path_layout import stgnn_processed_basename
from preprocessing.calendar_dataset import build_calendar_supervised
from preprocessing.feature_mode import normalize_feature_mode
from preprocessing.segment_calibration import resolve_segment_manifest, stgnn_manifest_error_label


def to_stgnn_supervise(
    raw_data=None,
    feature_type="trend",
    window_size=21,
    save_dir="stgnn/processed_data",
    segmentation_method="bottomup",
    feature_mode: str = "eng",
    slope_mode: str = "signed",
    uniform_threshold_deg: float = 1.0,
    horizon: int = 1,
    engineered_only: Optional[bool] = None,
    segment_manifest: Optional[Union[str, Dict[str, Any]]] = None,
    train_percent=None,
    val_percent=None,
):
    """
    Build calendar-anchored samples.

    Targets are always built as signed slope + duration. For slope_mode
    'dir_mag' the training entry points convert them after the split.
    `segment_manifest` is used only to read the study-panel tickers, not its
    full-history epsilon or s_common.
    """
    if raw_data is None or not isinstance(raw_data, dict):
        raise ValueError("raw_data must be a dict of per-ticker DataFrames")
    if engineered_only is not None:
        feature_mode = "eng" if engineered_only else "csv"
    feature_mode = normalize_feature_mode(feature_mode)
    if slope_mode not in ("signed", "dir_mag"):
        raise ValueError(f"Unsupported slope_mode={slope_mode!r}")
    manifest, _path, manifest_name = resolve_segment_manifest(segment_manifest)
    if manifest.get("segmentation_method"):
        segmentation_method = manifest["segmentation_method"]

    # A loaded manifest dict has no path. The panel list still comes from the
    # default manifest file (same 36 study-panel tickers as DNN).
    manifest_path = _path if isinstance(_path, str) else None
    build_kwargs = {}
    if manifest_path:
        build_kwargs["manifest_path"] = manifest_path
    X, Y, extras = build_calendar_supervised(
        raw_data,
        feature_type=feature_type,
        window_size=int(window_size),
        horizon=int(horizon),
        feature_mode=feature_mode,
        segmentation_method=segmentation_method,
        train_percent=train_percent,
        val_percent=val_percent,
        **build_kwargs,
    )
    extras["segment_manifest"] = manifest_name
    extras["feature_type"] = feature_type
    extras["feature_mode"] = feature_mode
    extras["slope_mode"] = slope_mode

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        err = stgnn_manifest_error_label(manifest, _path)
        path = os.path.join(
            save_dir,
            stgnn_processed_basename(
                feature_type, segmentation_method, err, slope_mode,
                feature_mode, int(window_size), int(horizon),
            ),
        )
        with open(path, "wb") as f:
            pickle.dump({"X": X, "Y": Y, "extras": extras, "metadata": {
                "alignment": "calendar_anchor",
                "feature_type": feature_type,
                "feature_mode": feature_mode,
                "slope_mode": slope_mode,
                "window_size": int(window_size),
                "horizon": int(horizon),
                "num_samples": int(X.shape[0]),
                "num_nodes": int(X.shape[1]),
                "tickers": extras["tickers"],
                "panel_size": int(extras.get("panel_size", X.shape[1])),
                "normalization_info": extras["normalization_info"],
                "segment_manifest": manifest_name,
                "holdout_fraction": extras["holdout_fraction"],
                "time_axis": extras["time_axis"],
                "epsilon_scope": extras.get("epsilon_scope"),
                "epsilon_fit_percent": extras.get("epsilon_fit_percent"),
                "epsilon_duration_band": extras.get("epsilon_duration_band"),
                "causal_fill_version": CAUSAL_FILL_VERSION,
                "target_rebuild_version": extras.get("target_rebuild_version"),
            }}, f)
        print(f"[STGNN PREPROCESS] Saved calendar cache: {path}")
    return X, Y, extras
