"""Calendar-anchor sample rules: padding, next-trend labels, fold walls."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from preprocessing.calendar_dataset import (
    COVERAGE_MIN,
    development_sample_count,
    embargo_days,
    fold_keep_mask,
    _input_tokens,
    _next_trends,
)


def test_input_tokens_are_left_padded_and_not_repeated():
    prices = np.linspace(100, 130, 21)
    tokens, mask, end_idx, start_px, end_px = _input_tokens(prices, eps=1e6, method="bottomup")
    assert tokens.shape == (20, 5)
    assert mask.sum() >= 1
    assert mask[0] == 0 or mask.sum() == 20
    assert np.all(tokens[mask == 0] == 0)
    assert np.all(end_idx[mask == 0] == -1)
    assert np.all(start_px[mask == 0] == 0)
    assert np.all(end_px[mask > 0] != 0)


def test_bottomup_matches_original_first_min_merges():
    """Faster bottom-up must keep the same first-minimum merge order."""
    from stgnn.preprocessing.stgnn_segment import (
        stgnn_bottomup_segment,
        stgnn_create_segment,
    )

    def original(sequence, max_error):
        segments = []
        for x0, x1 in zip(range(len(sequence))[:-1], range(len(sequence))[1:]):
            if x1 > x0:
                segments.append(stgnn_create_segment(sequence, (x0, x1)))
        if max_error == 0:
            return segments
        mergesegments, mergecosts = [], []
        for seg1, seg2 in zip(segments[:-1], segments[1:]):
            if seg2[2] > seg1[0]:
                mergesegments.append(stgnn_create_segment(sequence, (seg1[0], seg2[2])))
                mergecosts.append(np.sum(
                    (sequence[seg1[0]:seg2[2] + 1]
                     - np.linspace(seg1[1], seg2[3], seg2[2] - seg1[0] + 1)) ** 2
                ))
            else:
                mergesegments.append(seg1)
                mergecosts.append(np.inf)
        while mergecosts and min(mergecosts) < max_error:
            idx = mergecosts.index(min(mergecosts))
            segments[idx] = mergesegments[idx]
            del segments[idx + 1]
            if idx > 0:
                if segments[idx][2] > segments[idx - 1][0]:
                    mergesegments[idx - 1] = stgnn_create_segment(
                        sequence, (segments[idx - 1][0], segments[idx][2])
                    )
                    mergecosts[idx - 1] = np.sum(
                        (sequence[segments[idx - 1][0]:segments[idx][2] + 1]
                         - np.linspace(
                             segments[idx - 1][1], segments[idx][3],
                             segments[idx][2] - segments[idx - 1][0] + 1,
                         )) ** 2
                    )
                else:
                    mergesegments[idx - 1] = segments[idx - 1]
                    mergecosts[idx - 1] = np.inf
            if idx + 1 < len(mergecosts):
                if segments[idx + 1][2] > segments[idx][0]:
                    mergesegments[idx + 1] = stgnn_create_segment(
                        sequence, (segments[idx][0], segments[idx + 1][2])
                    )
                    mergecosts[idx + 1] = np.sum(
                        (sequence[segments[idx][0]:segments[idx + 1][2] + 1]
                         - np.linspace(
                             segments[idx][1], segments[idx + 1][3],
                             segments[idx + 1][2] - segments[idx][0] + 1,
                         )) ** 2
                    )
                else:
                    mergesegments[idx + 1] = segments[idx + 1]
                    mergecosts[idx + 1] = np.inf
            del mergesegments[idx]
            del mergecosts[idx]
        return [seg for seg in segments if seg[2] > seg[0]]

    rng = np.random.RandomState(0)
    for n, err in ((20, 1.0), (80, 10.0), (120, 50.0)):
        seq = np.cumsum(rng.randn(n))
        left = original(seq, err)
        right = stgnn_bottomup_segment(seq, stgnn_create_segment, err)
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert tuple(a) == tuple(b)


def test_next_trend_uses_future_prices_only():
    future = np.array([0.0, 1.0, 2.0, 3.0, 1.0, 0.0, -1.0], dtype=float)
    trends = _next_trends(future, eps=1.0, horizon=1, method="bottomup")
    assert len(trends) == 1
    _slope, duration, end_off = trends[0]
    assert duration >= 2
    assert end_off > 0


def test_fold_target_rebuild_cannot_read_prices_after_its_wall():
    from preprocessing.calendar_dataset import rebuild_targets_for_wall

    closes = np.array(
        [10, 11, 12, 13, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4],
        dtype=np.float64,
    )
    changed_after_wall = closes.copy()
    changed_after_wall[10:] = np.array([100, 1, 120, 2, 140], dtype=np.float64)
    kwargs = dict(
        epsilon=np.array([1.0]),
        anchor_idx=np.array([3, 4]),
        wall_idx=9,
        horizon=1,
        segmentation_method="bottomup",
    )
    first = rebuild_targets_for_wall(closes, **kwargs)
    second = rebuild_targets_for_wall(changed_after_wall, **kwargs)
    for left, right in zip(first, second):
        assert np.array_equal(left, right)

    dir_mag, _, dir_mask = rebuild_targets_for_wall(
        closes,
        slope_mode="dir_mag",
        **kwargs,
    )
    assert dir_mag.shape == (2, 3)
    assert dir_mask.shape == (2,)


def test_feature_mode_and_dir_mag_targets():
    from preprocessing.calendar_dataset import label_duration, signed_targets_to_dir_mag
    signed = np.array([[-30.0, 4.0], [12.0, 6.0]], dtype=np.float32)
    converted = signed_targets_to_dir_mag(signed)
    assert converted.shape == (2, 3)
    assert converted[0, 0] == 0 and converted[1, 0] == 1
    assert converted[0, 1] == 30 and converted[1, 2] == 6
    assert label_duration(converted).tolist() == [4.0, 6.0]
    assert label_duration(signed).tolist() == [4.0, 6.0]


def test_holdout_follows_the_calendar_not_the_sample_count():
    # Three development dates were dropped, so 80% of the remaining rows
    # would include the first holdout anchor. The calendar cut must not.
    anchors = np.array([20, 21, 22, 800, 801])
    assert development_sample_count(anchors, 800) == 3


def test_higher_horizon_masks_align_with_single_final_target_end():
    from preprocessing.calendar_dataset import finished_target_mask

    anchors = np.array([10, 11, 12])
    # DNN: one final target end per sample, one mask entry per horizon.
    ends_dnn = np.array([12, 14, 15])
    mask_dnn = np.ones((3, 3), dtype=np.float32)
    finished_dnn = finished_target_mask(ends_dnn, mask_dnn, wall_idx=14)
    assert finished_dnn.shape == (3, 3)
    assert finished_dnn.sum(axis=1).tolist() == [3, 3, 0]
    keep_dnn = fold_keep_mask(
        anchors, ends_dnn, mask_dnn, wall_idx=14, embargo=1,
        listed_count=np.ones(3, dtype=int),
    )
    assert keep_dnn.tolist() == [True, True, False]

    # STGNN: one final target end per node and a horizon mask per node.
    ends_graph = np.array([[[12, 13], [14, 15], [15, 16]]]).reshape(3, 2)
    mask_graph = np.ones((3, 2, 3), dtype=np.float32)
    finished_graph = finished_target_mask(ends_graph, mask_graph, wall_idx=15)
    assert finished_graph.shape == (3, 2, 3)


def test_epsilon_uses_each_stocks_own_development_prints():
    from preprocessing.calendar_dataset import (
        EPSILON_FIT_PERCENT,
        development_fit_closes,
        calibrate_epsilon,
        epsilon_cache_is_current,
    )
    close = np.full(220, np.nan)
    close[50:170] = np.linspace(20.0, 80.0, 120)
    close[170:] = 5000.0
    fit = development_fit_closes(close, holdout_start=170)
    finite = fit[np.isfinite(fit)]
    assert EPSILON_FIT_PERCENT == 50
    assert finite.size == max(21, int(np.floor(120 * 0.5)))
    assert finite.max() < 5000.0
    assert np.isnan(calibrate_epsilon(np.full(10, np.nan), method="bottomup"))
    assert epsilon_cache_is_current(
        {
            "epsilon_scope": "per_stock_own_development",
            "epsilon_fit_percent": 50,
            "epsilon_duration_band": [5.0, 15.0],
        },
        None,
    )
    assert not epsilon_cache_is_current(
        {
            "epsilon_scope": "per_stock_own_development",
            "epsilon_fit_percent": 50,
            "epsilon_duration_band": [3.0, 10.0],
        },
        None,
    )
    assert not epsilon_cache_is_current(
        {"epsilon_scope": "per_stock_own_development"},
        None,
    )


def test_low_priced_series_searches_epsilon_below_100():
    """RMHJ-scale prices oversmooth on logspace(2, 8, 20); keep the duration score."""
    import pandas as pd
    from preprocessing.calendar_dataset import (
        EPSILON_SEARCH_PRIMARY,
        build_calendar_supervised,
        calibrate_epsilon,
        panel_tickers,
    )

    rng = np.random.RandomState(0)
    low = 2.2 * np.exp(np.cumsum(rng.normal(0.0, 0.02, 800)))
    eps_low = calibrate_epsilon(low, method="bottomup", window_size=300)
    assert np.isfinite(eps_low)
    assert eps_low < float(EPSILON_SEARCH_PRIMARY[0])

    high = 12000.0 + 2500.0 * np.sin(np.arange(800) / 2.5)
    eps_high = calibrate_epsilon(high, method="bottomup", window_size=21)
    assert np.isfinite(eps_high)
    assert eps_high >= float(EPSILON_SEARCH_PRIMARY[0])

    ticker = panel_tickers()[0]
    n_days = 500
    index = pd.bdate_range("2010-01-04", periods=n_days)
    price = 2.2 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n_days)))
    raw = {ticker: pd.DataFrame({"close": price}, index=index)}
    X, _Y, extras = build_calendar_supervised(
        raw, feature_type="trend", window_size=21,
    )
    assert X.shape[0] > 0
    assert extras["anchor_idx"].size > 0
    assert np.isfinite(extras["epsilon"][0])
    assert extras["epsilon"][0] < float(EPSILON_SEARCH_PRIMARY[0])


def test_listed_stocks_must_all_have_a_finished_label():
    anchors = np.array([10, 11, 12])
    ends = np.array([
        [12, 13],
        [20, -1],
        [15, 16],
    ])
    mask = np.array([[1, 1], [1, 0], [1, 1]], dtype=np.float32)
    listed = np.array([2, 2, 1])
    keep = fold_keep_mask(
        anchors, ends, mask, wall_idx=30, embargo=1, coverage_min=32, listed_count=listed,
    )
    assert keep.tolist() == [True, False, True]


def test_fold_wall_drops_late_anchors_and_thin_coverage():
    anchors = np.array([10, 11, 12, 40])
    # wall at 40, embargo 5 -> anchors <= 35 survive the date rule
    ends = np.array([
        [12, 13, 14],
        [20, 21, 22],
        [39, 50, 41],  # only one stock finishes by 40
        [41, 42, 43],
    ])
    mask = np.ones_like(ends, dtype=np.float32)
    keep = fold_keep_mask(anchors, ends, mask, wall_idx=40, embargo=5, coverage_min=2)
    assert keep.tolist() == [True, True, False, False]
    assert embargo_days(np.array([2, 3, 4, 10])) >= 1
    assert COVERAGE_MIN == 32


def test_study_panel_matches_dnn_and_excludes_short_listings():
    from dnn_main import TICKERS, resolve_dnn_ticker_list
    from preprocessing.calendar_dataset import (
        PANEL_SIZE,
        STUDY_PANEL_EXCLUDED,
        panel_tickers,
    )

    tickers = panel_tickers()
    assert tickers == sorted(tickers)
    assert len(tickers) == PANEL_SIZE == 36
    assert "RMHJ.J" in tickers
    for name in STUDY_PANEL_EXCLUDED:
        assert name not in tickers
    assert tuple(STUDY_PANEL_EXCLUDED) == ("BHGJ.J", "MCGJ.J", "NRPJ.J", "PRXJn.J")
    assert set(TICKERS) <= set(tickers)

    kept, skipped, panel = resolve_dnn_ticker_list(
        ["MRPJ.J", "BHGJ.J", "MRPJ.J"], node=None, nodes=None,
    )
    assert panel == tickers
    assert kept == ["MRPJ.J"]
    assert skipped == ["BHGJ.J"]
    kept_all, skipped_all, _ = resolve_dnn_ticker_list([], node=None, nodes=None)
    assert kept_all == tickers
    assert skipped_all == []
    kept_cli, skipped_cli, _ = resolve_dnn_ticker_list(
        ["ABGJ.J"], node=None, nodes="VALJ.J,WHLJ.J",
    )
    assert kept_cli == ["VALJ.J", "WHLJ.J"]
    assert skipped_cli == []


def test_signals_do_not_read_the_future():
    from preprocessing.calendar_dataset import causal_trend_signals
    close = np.linspace(50, 80, 60) + np.sin(np.arange(60))
    changed = close.copy()
    changed[-8:] = 1.0
    original = causal_trend_signals(close)
    later = causal_trend_signals(changed)
    assert original.shape[1] == 6
    assert np.allclose(original[:-8], later[:-8])


def test_feature_layouts_pad_missing_trend_lines():
    import pandas as pd
    from preprocessing.calendar_dataset import (
        POINT_DIM,
        POINTRREND_DIM,
        TREND_DIM,
        W,
        build_calendar_supervised,
        crop_line_time,
        panel_tickers,
    )
    ticker = panel_tickers()[0]
    n_days = 400
    index = pd.bdate_range("2010-01-04", periods=n_days)
    close = 100 + 3000 * np.sin(np.arange(n_days) / 2.0)
    raw = {ticker: pd.DataFrame({"close": close}, index=index)}
    expected = {
        "pointdata": (W, POINT_DIM, "calendar_days"),
        "trend": (20, TREND_DIM, "trend_lines"),
        "pointrend": (20, POINTRREND_DIM, "trend_lines"),
    }
    for kind, (time, feat, axis) in expected.items():
        X, _Y, extras = build_calendar_supervised(raw, feature_type=kind)
        assert X.shape[1:] == (1, time, feat)
        assert extras["time_axis"] == axis
        mask = extras["trend_mask"][:, 0] > 0
        if kind == "pointdata":
            continue
        assert np.all(X[:, 0][~mask] == 0)
        assert int(extras["line_count"].max()) > 1
        k = int(extras["line_count"][0])
        cropped = crop_line_time(X[0], k)
        assert cropped.shape[1] == k
        assert cropped.shape[1] != W


def test_cli_window_changes_sample_and_pla_shapes():
    import pandas as pd
    from preprocessing.calendar_dataset import (
        POINT_DIM,
        TREND_DIM,
        build_calendar_supervised,
        line_capacity,
        panel_tickers,
        resolve_window_size,
        select_window_size,
    )

    assert resolve_window_size(100) == 100
    assert select_window_size(None, 21) == 21
    assert select_window_size(None, 300) == 300
    assert select_window_size(40, 21) == 40
    try:
        resolve_window_size(1)
    except ValueError as exc:
        assert ">= 2" in str(exc)
    else:
        raise AssertionError("window=1 must be rejected")

    from preprocessing.calendar_dataset import (
        apply_json_window_and_split,
        resolve_train_percent,
        resolve_walkforward_split,
    )
    assert resolve_train_percent(50) == 50.0
    assert resolve_train_percent(12.5) == 12.5
    try:
        resolve_train_percent(0)
    except ValueError as exc:
        assert "train_percent" in str(exc)
    else:
        raise AssertionError("train_percent=0 must be rejected")
    try:
        resolve_walkforward_split(90, 20)
    except ValueError as exc:
        assert "cannot exceed 100" in str(exc)
    else:
        raise AssertionError("train+val > 100 must be rejected")
    params = {"window_size": 21, "train_percent": 40, "val_percent": 10}
    win_json, tr_json, va_json = apply_json_window_and_split(params, None, 300)
    assert win_json == 300
    assert tr_json == 40.0
    assert va_json == 10.0
    assert params["window_size"] == 300
    win_cli, _, _ = apply_json_window_and_split(
        {"window_size": 21, "train_percent": 20, "val_percent": 10}, 80, 300,
    )
    assert win_cli == 80

    ticker = panel_tickers()[0]
    n_days = 400
    index = pd.bdate_range("2010-01-04", periods=n_days)
    close = 100 + 3000 * np.sin(np.arange(n_days) / 2.0)
    raw = {ticker: pd.DataFrame({"close": close}, index=index)}
    x_point_21, _, extra_21 = build_calendar_supervised(
        raw, feature_type="pointdata", window_size=21,
    )
    x_point_8, _, extra_8 = build_calendar_supervised(
        raw, feature_type="pointdata", window_size=8,
    )
    assert x_point_21.shape[2] == 21
    assert x_point_8.shape[2] == 8
    assert extra_8["window_size"] == 8
    assert extra_8["input_window_days"] == 8
    assert extra_21["window_size"] == 21
    assert x_point_8.shape[0] > x_point_21.shape[0]

    x_trend_8, _, extra_tr = build_calendar_supervised(
        raw, feature_type="trend", window_size=8, train_percent=40, val_percent=10,
    )
    assert x_trend_8.shape[2] == line_capacity(8)
    assert extra_tr["line_capacity"] == line_capacity(8)
    assert extra_tr["train_percent"] == 40.0
    assert extra_tr["val_percent"] == 10.0
    assert x_trend_8.shape[-1] == TREND_DIM
    assert extra_8["normalization_info"]["input_feature_dim"] == POINT_DIM


def test_sequence_loader_pins_host_memory_for_cuda_copies():
    import torch
    from common.cuda_device import cuda_loader_kwargs
    from preprocessing.calendar_dataset import make_sequence_loader

    x = torch.zeros(4, 3, 2)
    y = torch.zeros(4, 2)
    kwargs = cuda_loader_kwargs(x)
    assert kwargs["pin_memory"] == torch.cuda.is_available()
    loader = make_sequence_loader(x, y, None, None, 2, False, None)
    batch = next(iter(loader))
    assert batch[0].shape[0] == 2


def test_batch_uses_the_longest_line_sequence():
    import torch
    from preprocessing.calendar_dataset import collate_line_sequences

    # Sample 0 has 5 lines, sample 1 has 2. Stored length is 20, lines on the right.
    long = torch.zeros(2, 20, 3)
    long[0, -5:] = 1
    long[1, -2:] = 2
    short = torch.zeros(2, 20, 3)
    short[0, -2:] = 3
    y = torch.zeros(2, 2)
    xs, _ys = collate_line_sequences([
        (long, y, torch.tensor(5)),
        (short, y, torch.tensor(2)),
    ])
    assert xs.shape == (2, 2, 5, 3)
    assert torch.all(xs[0, 0] == 1)
    assert torch.all(xs[0, 1, :3] == 0)
    assert torch.all(xs[0, 1, 3:] == 2)
    assert torch.all(xs[1, :, :3] == 0)
    assert torch.all(xs[1, 0, 3:] == 3)
