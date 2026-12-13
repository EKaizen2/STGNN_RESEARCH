"""Save hyperparameter grid-search results (config only, no final training)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from evaluation.path_layout import normalize_feature, sanitize_ticker


def dnn_grid_config_path(
    algorithm: str,
    feature: str,
    ticker: str,
    slope_mode: str = "signed",
    base_dir: str = "hyperparameters/grid",
) -> str:
    return os.path.join(
        base_dir, "dnn", slope_mode, algorithm, normalize_feature(feature),
        f"{sanitize_ticker(ticker)}.json",
    )


def stgnn_grid_config_path(
    algorithm: str,
    feature: str,
    slope_mode: str = "signed",
    base_dir: str = "hyperparameters/grid",
) -> str:
    return os.path.join(
        base_dir, "stgnn", slope_mode, algorithm, normalize_feature(feature), "grid.json",
    )


def format_grid_trial(trial: Dict[str, Any]) -> str:
    """One-line description of a grid configuration."""
    return " | ".join(f"{key}={value}" for key, value in trial.items())


def save_grid_config(path: str, payload: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    return path
