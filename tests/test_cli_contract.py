"""CLI registration and shared flag semantics."""

import os
import sys

import click
from click.testing import CliRunner

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dnn_main import main as dnn_command
from preprocessing.feature_mode import resolve_feature_mode_flags
from stgnn.run.stgnn_main import main as stgnn_command


def _params(command):
    return {parameter.name: parameter for parameter in command.params}


def test_dnn_cli_exposes_the_full_experiment_contract():
    params = _params(dnn_command)
    expected = {
        "dataset", "feature", "algorithm", "nruns", "verbose", "save", "output",
        "segmentation_method", "segment_manifest", "node", "nodes",
        "eng", "raw", "csv", "grid", "grid_max", "slope_mode",
        "window", "horizon", "seed", "deterministic",
    }
    assert expected <= set(params)
    assert isinstance(params["slope_mode"].type, click.Choice)
    assert set(params["slope_mode"].type.choices) == {"signed", "dir_mag"}


def test_stgnn_cli_exposes_spatial_and_experiment_controls():
    params = _params(stgnn_command)
    expected = {
        "dataset", "feature", "algorithm", "nruns", "verbose", "save", "output",
        "segmentation_method", "segment_manifest", "eng", "raw", "csv",
        "grid", "grid_max", "slope_mode", "window", "horizon", "seed",
        "deterministic", "spatial_mode", "eval_only",
    }
    assert expected <= set(params)
    assert isinstance(params["spatial_mode"].type, click.Choice)
    assert set(params["spatial_mode"].type.choices) == {"full", "temporal_only"}


def test_feature_mode_flags_are_mutually_exclusive_and_default_to_eng():
    assert resolve_feature_mode_flags(False, False, False) == "eng"
    assert resolve_feature_mode_flags(True, False, False) == "eng"
    assert resolve_feature_mode_flags(False, True, False) == "raw"
    assert resolve_feature_mode_flags(False, False, True) == "csv"
    try:
        resolve_feature_mode_flags(True, True, False)
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("Conflicting feature flags must be rejected.")


def test_window_below_two_days_is_rejected_before_data_loading():
    runner = CliRunner()
    for command in (dnn_command, stgnn_command):
        result = runner.invoke(command, ["--window", "1"])
        assert result.exit_code != 0
        assert "--window must be >=" in result.output


def test_invalid_run_counts_and_grid_multi_run_are_rejected_before_data_loading():
    runner = CliRunner()
    for command in (dnn_command, stgnn_command):
        result = runner.invoke(command, ["--nruns", "0"])
        assert result.exit_code != 0
        assert "--nruns must be >= 1" in result.output
        result = runner.invoke(command, ["--grid", "--nruns", "2"])
        assert result.exit_code != 0
        assert "--grid evaluates each configuration once" in result.output
    result = runner.invoke(stgnn_command, ["--eval-only", "--grid"])
    assert result.exit_code != 0
    assert "--eval-only cannot be combined with --grid" in result.output
