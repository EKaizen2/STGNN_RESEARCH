"""Artifact-label tests for STGNN spatial ablations."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.grid_config import dnn_grid_config_path, stgnn_grid_config_path
from evaluation.path_layout import (
    checkpoint_filename,
    dnn_checkpoint_dir,
    dnn_combined_results_dir,
    dnn_prediction_dir,
    experiment_stem,
    normalize_stgnn_spatial_mode,
    stgnn_across_prediction_dir,
    stgnn_algorithm_label,
    stgnn_checkpoint_dir,
    stgnn_combined_results_dir,
    stgnn_prediction_dir,
)


def test_full_mode_preserves_historical_algorithm_label():
    assert normalize_stgnn_spatial_mode(" FULL ") == "full"
    assert stgnn_algorithm_label("gwn", "full") == "gwn"


def test_temporal_only_artifacts_are_isolated():
    label = stgnn_algorithm_label("gwn", "temporal_only")
    assert label == "gwn_temporal_only"
    full = stgnn_prediction_dir("signed", "gwn", "trend", ticker="AAA")
    temporal = stgnn_prediction_dir("signed", label, "trend", ticker="AAA")
    assert full != temporal
    assert "gwn_temporal_only" in temporal


def test_artifact_tree_names_the_run():
    stem = experiment_stem(
        "jse_data", "trend", "bottomup", "1500", "lstm",
        "signed", "eng", 21, 1, 3, "7",
    )
    assert stem == (
        "jse_data_trend_bottomup_err1500_lstm_signed_eng_w21_h1_nruns3_seed7"
    )
    dnn_ckpt = dnn_checkpoint_dir("signed", "lstm", "trend", "ABG.J")
    assert dnn_ckpt == os.path.join(
        "models", "checkpoints", "dnn", "signed", "lstm", "trend", "ABG.J",
    )
    assert dnn_prediction_dir("signed", "lstm", "trend", "ABG.J").endswith(
        os.path.join("results", "dnn", "signed", "lstm", "trend", "ABG.J", "prediction")
    )
    assert dnn_combined_results_dir("signed", "lstm", "trend").endswith("_ACROSS")
    stgnn_ckpt = stgnn_checkpoint_dir("signed", "gwn_temporal_only", "pointrend")
    assert "gwn_temporal_only" in stgnn_ckpt
    assert stgnn_ckpt.startswith(os.path.join("models", "checkpoints", "stgnn"))
    across = stgnn_combined_results_dir("signed", "gwn", "trend")
    assert across.endswith(os.path.join("gwn", "trend", "_ACROSS"))
    assert stgnn_across_prediction_dir("signed", "gwn", "trend") == os.path.join(
        across, "prediction",
    )
    assert checkpoint_filename(stem, "run1", "best", "1500") == f"{stem}_run1_best.pt"
    assert dnn_grid_config_path("tcn", "trend", "ABG.J", slope_mode="signed").endswith(
        os.path.join("dnn", "signed", "tcn", "trend", "ABG.J.json")
    )
    assert stgnn_grid_config_path("gwn_temporal_only", "trend", slope_mode="signed").endswith(
        os.path.join("stgnn", "signed", "gwn_temporal_only", "trend", "grid.json")
    )


def test_invalid_spatial_mode_is_rejected():
    try:
        normalize_stgnn_spatial_mode("identity")
    except ValueError:
        return
    raise AssertionError("invalid spatial mode was accepted")


if __name__ == "__main__":
    test_full_mode_preserves_historical_algorithm_label()
    test_temporal_only_artifacts_are_isolated()
    test_artifact_tree_names_the_run()
    test_invalid_spatial_mode_is_rejected()
    print("Spatial-mode path tests passed.")
