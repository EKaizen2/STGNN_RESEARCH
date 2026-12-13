"""Tests for shared scalar run-level test metrics."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stgnn.evaluation.stgnn_metrics import (
    aggregate_run_metrics,
    combine_ticker_run_metrics,
    compute_banded_metrics,
    compute_run_test_metrics,
    slope_variance_ratio,
    total_variation_ratio,
)


def test_tvr_h1_uses_chronological_sample_differences():
    true = np.array([0.0, 1.0, 3.0, 2.0])
    pred = np.array([0.0, 2.0, 4.0, 4.0])
    expected = (2.0 + 2.0 + 0.0) / (1.0 + 2.0 + 1.0 + 1e-8)
    assert np.isclose(total_variation_ratio(true, pred), expected)


def test_tvr_higher_horizon_differences_each_horizon_separately():
    true = np.array([[0.0, 10.0], [1.0, 12.0], [3.0, 11.0]])
    pred = np.array([[0.0, 20.0], [2.0, 23.0], [6.0, 21.0]])
    # Numerator: horizon 0 => 2 + 4; horizon 1 => 3 + 2.
    # Denominator: horizon 0 => 1 + 2; horizon 1 => 2 + 1.
    expected = 11.0 / (6.0 + 1e-8)
    assert np.isclose(total_variation_ratio(true, pred), expected)


def test_variation_ratios_perfect_flat_and_zero_denominator_are_finite():
    varying = np.array([[0.0], [1.0], [3.0]])
    assert np.isclose(total_variation_ratio(varying, varying), 3.0 / (3.0 + 1e-8))
    assert np.isclose(slope_variance_ratio(varying, varying),
                      np.var(varying) / (np.var(varying) + 1e-8))

    flat_true = np.ones((4, 2))
    flat_pred = np.full((4, 2), 7.0)
    tvr = total_variation_ratio(flat_true, flat_pred)
    svr = slope_variance_ratio(flat_true, flat_pred)
    assert np.isfinite(tvr) and tvr == 0.0
    assert np.isfinite(svr) and svr == 0.0

    changing_pred = np.arange(8.0).reshape(4, 2)
    assert np.isfinite(total_variation_ratio(flat_true, changing_pred))
    assert np.isfinite(slope_variance_ratio(flat_true, changing_pred))


def test_svr_flattens_all_samples_and_horizons():
    true = np.array([[0.0, 1.0], [2.0, 3.0]])
    pred = true * 2.0
    expected = np.var(pred) / (np.var(true) + 1e-8)
    assert np.isclose(slope_variance_ratio(true, pred), expected)


def test_run_scalars_match_existing_banded_central_values():
    rng = np.random.default_rng(42)
    y_true = rng.normal(size=(5, 3, 2))
    y_pred = y_true + rng.normal(scale=0.2, size=y_true.shape)

    run = compute_run_test_metrics(y_true, y_pred, ("slope", "duration"))
    old = compute_banded_metrics(y_true, y_pred, ("slope", "duration"))
    for output in ("slope", "duration"):
        for metric in ("rmse", "mae", "smape"):
            assert np.isclose(run[output][metric], old[output][metric]["mean"])
    assert {"tvr", "svr"} <= set(run["slope"])
    assert "tvr" not in run["duration"]


def test_node_sliced_higher_horizon_and_signed_slope_name():
    y_true = np.array(
        [[[[0.0, 1.0], [10.0, 2.0]]],
         [[[1.0, 3.0], [12.0, 4.0]]],
         [[[3.0, 5.0], [11.0, 6.0]]]]
    )
    y_pred = y_true.copy()
    run = compute_run_test_metrics(
        y_true,
        y_pred,
        ("signed_slope", "duration"),
        slope_metric_name="signed_slope",
    )
    assert run["signed_slope"]["rmse"] == 0.0
    expected_slopes = y_true[..., 0].reshape(3, 2)
    assert np.isclose(
        run["signed_slope"]["tvr"],
        total_variation_ratio(expected_slopes, expected_slopes),
    )


def test_aggregate_one_run_has_exact_zero_std_and_generic_metrics():
    run = {
        "direction": {
            "accuracy": 0.8,
            "precision": 0.75,
            "recall": 0.7,
            "f1": 0.72,
        }
    }
    result = aggregate_run_metrics([run])
    assert result["direction"]["accuracy"] == {"mean": 0.8, "std": 0.0}
    assert result["direction"]["f1"]["std"] == 0.0


def test_aggregate_multiple_runs_uses_population_std():
    runs = [
        {"slope": {"rmse": 1.0, "tvr": 0.5}},
        {"slope": {"rmse": 3.0, "tvr": 1.5}},
        {"slope": {"rmse": 5.0, "tvr": 1.0}},
    ]
    result = aggregate_run_metrics(runs)
    assert result["slope"]["rmse"]["mean"] == 3.0
    assert np.isclose(result["slope"]["rmse"]["std"], np.std([1.0, 3.0, 5.0]))
    assert result["slope"]["tvr"]["mean"] == 1.0


def test_combine_tickers_averages_within_aligned_run_first():
    ticker_runs = {
        "AAA": [
            {"slope": {"rmse": 1.0}},
            {"slope": {"rmse": 10.0}},
        ],
        "BBB": [
            {"slope": {"rmse": 3.0}},
            {"slope": {"rmse": 20.0}},
        ],
    }
    result = combine_ticker_run_metrics(ticker_runs)
    # Aligned combined runs are (1+3)/2=2 and (10+20)/2=15.
    assert result["slope"]["rmse"]["mean"] == 8.5
    assert result["slope"]["rmse"]["std"] == 6.5

