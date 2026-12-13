"""
Calendar-anchored supervised samples.

One sample per trading day. All stocks share that anchor. Inputs use only the
W trading days ending at the anchor (default 21, set by --window). Targets
are the next full PLA trend line(s) after the anchor. See calendar_anchor.md.

Holdout is the latest 20% of the calendar. Walk-forward on the earlier 80%
uses the train_percent / val_percent shares from hyperparameters.json. Those
shares are applied by the training loop; this module builds the panel and the
per-fold row mask. Inputs are stored raw and are z-scored per stage with
statistics fitted on that stage's training slice only.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from preprocessing.feature_mode import normalize_feature_mode
from preprocessing.segment_calibration import segment_close_series

DEFAULT_WINDOW = 21
MIN_WINDOW = 2
# Rolling-slope --eng features stay 21-day local signals on the full series.
# The look-back W only changes which prices enter each sample.
SIGNAL_ROLL = 21
W = DEFAULT_WINDOW
N_SIGNALS = 6


def resolve_window_size(window_size, default: int = DEFAULT_WINDOW) -> int:
    """CLI/JSON look-back in trading days. Must be an integer >= 2."""
    if window_size is None:
        value = int(default)
    else:
        try:
            value = int(window_size)
        except (TypeError, ValueError):
            raise ValueError(
                f"--window must be an integer number of trading days, got {window_size!r}"
            )
    if value < MIN_WINDOW:
        raise ValueError(
            f"--window must be >= {MIN_WINDOW} trading days, got {value}"
        )
    return value


def line_capacity(window_size: int = DEFAULT_WINDOW) -> int:
    """Stored PLA-line slots for a W-day window. At most one new line per extra day."""
    return max(1, resolve_window_size(window_size) - 1)


def select_window_size(cli_window, config_window=None) -> int:
    """CLI --window overrides hyperparameters.json; omit the flag to use JSON."""
    if cli_window is not None:
        return resolve_window_size(cli_window)
    if config_window is not None:
        return resolve_window_size(config_window)
    return DEFAULT_WINDOW


def resolve_percent(name: str, value, default: float) -> float:
    """A walk-forward share in (0, 100). JSON integers and floats are both allowed."""
    if value is None:
        value = default
    try:
        pct = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not (0.0 < pct < 100.0):
        raise ValueError(f"{name} must be in (0, 100), got {pct}")
    return pct


def resolve_train_percent(value, default=None) -> float:
    if default is None:
        default = TRAIN_PERCENT
    return resolve_percent("train_percent", value, default)


def resolve_val_percent(value, default=None) -> float:
    if default is None:
        default = VAL_PERCENT
    return resolve_percent("val_percent", value, default)


def resolve_walkforward_split(train_percent, val_percent, train_default=None, val_default=None):
    """JSON walk-forward shares. `train_percent + val_percent` must be <= 100."""
    train_pct = resolve_train_percent(
        train_percent, TRAIN_PERCENT if train_default is None else train_default,
    )
    val_pct = resolve_val_percent(
        val_percent, VAL_PERCENT if val_default is None else val_default,
    )
    if train_pct + val_pct > 100.0:
        raise ValueError(
            f"train_percent ({train_pct}) + val_percent ({val_pct}) cannot exceed 100"
        )
    return train_pct, val_pct


def apply_json_window_and_split(params: dict, cli_window=None, dataset_window=None):
    """Write resolved JSON/CLI window and walk-forward shares back onto `params`."""
    if dataset_window is None:
        dataset_window = params.get("window_size")
    win = select_window_size(cli_window, dataset_window)
    train_pct, val_pct = resolve_walkforward_split(
        params.get("train_percent"), params.get("val_percent"),
    )
    params["window_size"] = int(win)
    params["train_percent"] = float(train_pct)
    params["val_percent"] = float(val_pct)
    return int(win), float(train_pct), float(val_pct)


K_MAX = line_capacity(DEFAULT_WINDOW)
POINT_DIM = 1 + N_SIGNALS  # close + six causal trend signals
TOKEN_DIM = 5
TREND_DIM = TOKEN_DIM + N_SIGNALS
# Geometry, the line's start and end close, and the six signals at the line's end.
POINTRREND_DIM = TOKEN_DIM + 2 + N_SIGNALS
SIGNAL_NAMES = (
    "roll_slope_deg_w21",
    "roll_slope_bin_w21",
    "move_up_d1",
    "move_up_d2",
    "move_up_d5",
    "move_dir_3cls_w21",
)
HOLDOUT_FRACTION = 0.20
TRAIN_PERCENT = 30
VAL_PERCENT = 10
COVERAGE_MIN = 32
# Frozen epsilon uses the first 50% of each stock's own development prints.
# Walk-forward train/val shares come from hyperparameters.json; these are defaults.
EPSILON_FIT_PERCENT = 50
EPSILON_SCOPE = "per_stock_own_development"
TARGET_LOOKAHEAD = 100
TARGET_REBUILD_VERSION = 1
PANEL_MANIFEST = os.path.join(
    "hyperparameters", "segmentation", "jse_data_bottomup_segment_manifest.json"
)
# Calendar-anchor study panel. Same names for DNN and STGNN.
# Dropped names cannot form a W=300 first train fold on their own dates
# (init_train_end <= W+5), or have no development prints on the shared calendar.
# Do not put already-trained DNN tickers here. Resume by editing TICKERS in dnn_main.py.
STUDY_PANEL_EXCLUDED = ("BHGJ.J", "MCGJ.J", "NRPJ.J", "PRXJn.J")
PANEL_SIZE = 36


def panel_tickers(manifest_path: str = PANEL_MANIFEST) -> List[str]:
    """Sorted study-panel tickers. DNN and STGNN both train this exact set."""
    if not manifest_path:
        manifest_path = PANEL_MANIFEST
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tickers = sorted(manifest["kept_tickers"])
    dropped = tuple(sorted(manifest.get("dropped_tickers", [])))
    expected_dropped = tuple(sorted(STUDY_PANEL_EXCLUDED))
    if dropped != expected_dropped:
        raise ValueError(
            f"Manifest dropped_tickers {dropped} must equal study exclusions "
            f"{expected_dropped}"
        )
    if len(tickers) != PANEL_SIZE:
        raise ValueError(
            f"Expected {PANEL_SIZE} study-panel tickers, found {len(tickers)}"
        )
    if "RMHJ.J" not in tickers:
        raise ValueError("Study panel must include RMHJ.J")
    banned = sorted(set(STUDY_PANEL_EXCLUDED).intersection(tickers))
    if banned:
        raise ValueError(f"Study panel still contains excluded tickers: {banned}")
    return tickers


def ticker_in_study_panel(ticker: str, manifest_path: str = PANEL_MANIFEST) -> bool:
    if not manifest_path:
        manifest_path = PANEL_MANIFEST
    return str(ticker) in panel_tickers(manifest_path)


def close_matrix_from_frames(
    raw: Dict[str, pd.DataFrame],
    tickers: Sequence[str],
) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """Align closes on the union of dates. Missing prints stay NaN (no future fill)."""
    series = []
    for ticker in tickers:
        if ticker not in raw:
            raise KeyError(f"Ticker {ticker} missing from raw data")
        df = raw[ticker].rename(columns=str.lower)
        close = df["close"].astype(np.float64).copy()
        close.index = pd.to_datetime(close.index)
        series.append(close.rename(ticker))
    panel = pd.concat(series, axis=1).sort_index()
    dates = pd.DatetimeIndex(panel.index)
    values = panel.to_numpy(dtype=np.float64)
    return dates, values


def _slope_duration(prices: np.ndarray, x0: int, x1: int) -> Optional[Tuple[float, float]]:
    if x1 <= x0:
        return None
    slope = float(np.degrees(np.arctan((prices[x1] - prices[x0]) / float(x1 - x0))))
    duration = float(x1 - x0 + 1)
    return slope, duration


def development_fit_closes(
    close: np.ndarray,
    holdout_start: int,
    window_size: int = DEFAULT_WINDOW,
) -> np.ndarray:
    """Closes used to freeze one stock's epsilon.

    Uses that stock's own finite prints before the holdout. The slice is the
    first `EPSILON_FIT_PERCENT` of those prints, and at least `window_size`
    prints when the stock has that many. Prices on or after the holdout are
    not included. A stock with fewer than `window_size` development prints
    returns an empty series.
    """
    w = resolve_window_size(window_size)
    dev = np.asarray(close[:int(holdout_start)], dtype=np.float64)
    finite_idx = np.flatnonzero(np.isfinite(dev))
    if finite_idx.size < w:
        return dev[:0]
    n_fit = int(np.floor(finite_idx.size * (EPSILON_FIT_PERCENT / 100.0)))
    n_fit = min(int(finite_idx.size), max(w, n_fit))
    end = int(finite_idx[n_fit - 1]) + 1
    return dev[:end]


def epsilon_cache_is_current(meta=None, extras=None) -> bool:
    """True when a processed cache used this development-only epsilon slice."""
    scope = None
    fit_percent = None
    band = None
    for src in (meta, extras):
        if not isinstance(src, dict):
            continue
        if src.get("epsilon_scope") is not None:
            scope = src.get("epsilon_scope")
        if src.get("epsilon_fit_percent") is not None:
            fit_percent = src.get("epsilon_fit_percent")
        if src.get("epsilon_duration_band") is not None:
            band = src.get("epsilon_duration_band")
    if scope != EPSILON_SCOPE:
        return False
    try:
        if int(fit_percent) != int(EPSILON_FIT_PERCENT):
            return False
        return [float(v) for v in band] == [float(v) for v in DURATION_BAND]
    except (TypeError, ValueError):
        return False


# Absolute SSE grid used by high-priced JSE names (cents). Low-priced names
# such as RMHJ.J oversmooth on every value here; see calibrate_epsilon.
EPSILON_SEARCH_PRIMARY = np.logspace(2, 8, 20)
EPSILON_SEARCH_LOW = np.logspace(-2, 2, 20, endpoint=False)
DURATION_BAND = (5.0, 15.0)
DURATION_TARGET = 11.0


def _pla_duration_score(close: np.ndarray, err: float, method: str):
    """Return (score, median_duration) or (None, None) if PLA is too coarse."""
    segs = segment_close_series(close, float(err), method=method)
    if len(segs) < 3:
        return None, None
    durs = np.array([s[2] - s[0] + 1 for s in segs], dtype=np.float64)
    med = float(np.median(durs))
    lo, hi = DURATION_BAND
    if lo <= med <= hi:
        return abs(med - DURATION_TARGET), med
    return 100.0 + abs(med - DURATION_TARGET), med


def _search_epsilon_grid(close: np.ndarray, method: str, grid) -> Tuple[Optional[float], float, Optional[float]]:
    best_err = None
    best_score = float("inf")
    best_med = None
    for err in grid:
        score, med = _pla_duration_score(close, float(err), method)
        if score is None:
            continue
        if score < best_score:
            best_score = float(score)
            best_err = float(err)
            best_med = float(med)
    return best_err, best_score, best_med


def calibrate_epsilon(
    close: np.ndarray,
    method: str = "bottomup",
    window_size: int = DEFAULT_WINDOW,
    ticker: Optional[str] = None,
) -> float:
    """
    Per-stock PLA error on one training close series.
    Score median duration into DURATION_BAND days, closest to DURATION_TARGET.
    Ignore the old full-history segment-count target.

    The primary grid is logspace(2, 8, 20). If that grid oversmooths a
    low-priced series (no candidate, or median duration still above the band),
    continue the same score on values below 100. Do not default to 10000.
    """
    w = resolve_window_size(window_size)
    valid = close[np.isfinite(close)]
    if valid.size < w:
        return float("nan")
    best_err, best_score, best_med = _search_epsilon_grid(
        valid, method, EPSILON_SEARCH_PRIMARY,
    )
    in_band = best_err is not None and best_score < 100.0
    oversmoothed = (best_err is None) or (
        (not in_band) and best_med is not None and best_med > DURATION_BAND[1]
    )
    if oversmoothed:
        label = str(ticker) if ticker else "this series"
        print(
            f"[PLA] {label}: standard ε grid [100, 1e8] oversmoothed this "
            "series; searching below 100 on the same duration score"
        )
        low_err, low_score, low_med = _search_epsilon_grid(
            valid, method, EPSILON_SEARCH_LOW,
        )
        if low_err is not None and (best_err is None or low_score < best_score):
            best_err, best_score, best_med = low_err, low_score, low_med
        if best_err is not None:
            print(
                f"[PLA] {label}: using ε={best_err:.6g} "
                f"(median duration={best_med:.2f} days)"
            )
    if best_err is None:
        return float("nan")
    return float(best_err)


def _blank_tokens(k_max: int):
    k_max = max(1, int(k_max))
    tokens = np.zeros((k_max, TOKEN_DIM), dtype=np.float32)
    mask = np.zeros(k_max, dtype=np.float32)
    end_idx = np.full(k_max, -1, dtype=np.int32)
    start_px = np.zeros(k_max, dtype=np.float32)
    end_px = np.zeros(k_max, dtype=np.float32)
    return tokens, mask, end_idx, start_px, end_px


def _input_tokens(prices: np.ndarray, eps: float, method: str, window_size: Optional[int] = None):
    """
    Left-padded causal PLA tokens for one W-day window.

    The time axis is the line count, not the W calendar days. Real lines sit
    on the right. `end_idx` is the window day where that line ends, or -1 on a pad.
    """
    prices = np.asarray(prices)
    w = int(prices.shape[0])
    if window_size is not None and resolve_window_size(window_size) != w:
        raise ValueError(
            f"PLA window length {w} does not match window_size={window_size}"
        )
    k_max = line_capacity(w)
    tokens, mask, end_idx, start_px, end_px = _blank_tokens(k_max)
    finite = np.isfinite(prices)
    if int(finite.sum()) < 2 or not np.isfinite(eps):
        return tokens, mask, end_idx, start_px, end_px
    # PLA cannot take NaN. Fill only interior gaps from the previous observation.
    if bool(finite.all()):
        filled = np.asarray(prices, dtype=np.float64)
    else:
        filled = pd.Series(prices.copy()).ffill().to_numpy(dtype=np.float64)
        if not np.isfinite(filled).all():
            return tokens, mask, end_idx, start_px, end_px
    segs = segment_close_series(filled, float(eps), method=method)
    last = w - 1
    kept = []
    for x0, _y0, x1, _y1 in segs:
        x0i, x1i = int(x0), int(x1)
        x0i = max(0, x0i)
        x1i = min(last, x1i)
        geo = _slope_duration(filled, x0i, x1i)
        if geo is None:
            continue
        slope, dur = geo
        clipped = 1.0 if (x0i == 0 or x1i == last) else 0.0
        start_off = float(x0i - last)
        end_off = float(x1i - last)
        kept.append((slope, dur, start_off, end_off, clipped, float(filled[x0i]), float(filled[x1i]), x1i))
    if len(kept) > k_max:
        kept = kept[-k_max:]
    m = len(kept)
    if m == 0:
        return tokens, mask, end_idx, start_px, end_px
    rows = np.asarray(kept, dtype=np.float64)
    tokens[k_max - m :] = rows[:, :TOKEN_DIM].astype(np.float32)
    mask[k_max - m :] = 1.0
    start_px[k_max - m :] = rows[:, 5].astype(np.float32)
    end_px[k_max - m :] = rows[:, 6].astype(np.float32)
    end_idx[k_max - m :] = rows[:, 7].astype(np.int32)
    return tokens, mask, end_idx, start_px, end_px


def crop_line_time(x, k: int):
    """Keep the last k steps. Real lines are right-aligned; leading steps are pads."""
    k = max(int(k), 1)
    ndim = int(x.ndim)
    t_axis = 0 if ndim == 2 else (1 if ndim == 3 else 2)
    length = int(x.shape[t_axis])
    if k >= length:
        return x
    sl = [slice(None)] * ndim
    sl[t_axis] = slice(length - k, length)
    return x[tuple(sl)]


def collate_line_sequences(batch):
    """
    Crop a batch to the most lines any sample in the batch contains.

    Each item is (x, y), (x, y, mask), plus a trailing line count that is not
    returned. Stocks with fewer lines stay zero on the left of that length.
    """
    import torch

    k = max(int(item[-1]) for item in batch)
    xs = crop_line_time(torch.stack([item[0] for item in batch], dim=0), k)
    ys = torch.stack([item[1] for item in batch], dim=0)
    if len(batch[0]) == 4:
        masks = torch.stack([item[2] for item in batch], dim=0)
        return xs, ys, masks
    return xs, ys


def make_sequence_loader(x, y, mask, line_count, batch_size, shuffle, generator=None):
    """DataLoader. `line_count` crops trend/pointrend batches onto the line axis."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from common.cuda_device import cuda_loader_kwargs

    loader_kwargs = cuda_loader_kwargs(x)
    if line_count is None:
        dataset = TensorDataset(x, y) if mask is None else TensorDataset(x, y, mask)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            **loader_kwargs,
        )
    counts = torch.as_tensor(np.asarray(line_count), dtype=torch.int64)
    if hasattr(x, "device"):
        counts = counts.to(x.device)
    if mask is None:
        dataset = TensorDataset(x, y, counts)
    else:
        dataset = TensorDataset(x, y, mask, counts)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=collate_line_sequences,
        **loader_kwargs,
    )


def forward_line_batches(model, x, line_count, batch_size: int = 32):
    """Run `model` on batches cropped to each batch's max line count."""
    import torch

    counts = np.asarray(line_count)
    outputs = []
    step = max(int(batch_size), 1)
    n = int(x.shape[0])
    for start in range(0, n, step):
        end = min(n, start + step)
        k = int(counts[start:end].max()) if end > start else 1
        outputs.append(model(crop_line_time(x[start:end], k)))
    return torch.cat(outputs, dim=0)


def _csv_columns(raw: Dict[str, pd.DataFrame], tickers: Sequence[str], dates: pd.DatetimeIndex) -> np.ndarray:
    """Numeric CSV columns aligned to `dates`. Missing values stay 0. No future fill."""
    columns = None
    mats = []
    for ticker in tickers:
        df = raw[ticker].rename(columns=str.lower)
        df.index = pd.to_datetime(df.index)
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not cols:
            raise ValueError(f"{ticker} has no numeric columns for --csv")
        if columns is None:
            columns = cols
        elif list(cols) != list(columns):
            raise ValueError("Tickers do not share the same CSV feature columns")
        aligned = df.reindex(dates)[cols]
        mats.append(aligned.to_numpy(dtype=np.float64))
    panel = np.stack(mats, axis=1)
    return np.nan_to_num(panel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def signed_targets_to_dir_mag(y: np.ndarray) -> np.ndarray:
    """Map [slope_deg, duration] to [direction {0 down, 1 up}, magnitude_deg, duration]."""
    y = np.asarray(y, dtype=np.float32)
    if int(y.shape[-1]) == 3:
        return y
    if int(y.shape[-1]) != 2:
        raise ValueError(f"Expected signed targets with last dim 2, got {y.shape}")
    slope = y[..., 0]
    duration = y[..., 1]
    direction = (slope >= 0).astype(np.float32)
    magnitude = np.abs(slope).astype(np.float32)
    return np.stack([direction, magnitude, duration], axis=-1)


def label_duration(y: np.ndarray) -> np.ndarray:
    """Duration channel: index 1 for signed targets, index 2 for dir_mag targets."""
    y = np.asarray(y)
    return y[..., 2] if int(y.shape[-1]) == 3 else y[..., 1]


def causal_trend_signals(close: np.ndarray, window: int = SIGNAL_ROLL) -> np.ndarray:
    """
    Six trend-aware signals at each date, using only prices at or before that date.

    Columns: roll_slope_deg_w21, roll_slope_bin_w21, move_up_d1, move_up_d2,
    move_up_d5, move_dir_3cls_w21. The rolling slope uses `SIGNAL_ROLL` days
    on the full close series, not the sample look-back W. Early dates that do
    not yet have a full look-back stay 0. Nothing is filled from the future.
    """
    close = np.asarray(close, dtype=np.float64)
    n_time = int(close.shape[0])
    out = np.zeros((n_time, N_SIGNALS), dtype=np.float32)
    x = np.arange(window, dtype=np.float64)
    x_mean = float(x.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    for i in range(window - 1, n_time):
        y = close[i - window + 1:i + 1]
        if not np.isfinite(y).all() or denom == 0.0:
            continue
        slope = float(np.sum((x - x_mean) * (y - y.mean())) / denom)
        slope_deg = float(np.degrees(np.arctan(slope)))
        out[i, 0] = slope_deg
        bin_id = int(np.floor((np.clip(slope_deg, -90.0, 90.0) + 90.0) / 180.0 * 90.0))
        out[i, 1] = float(min(89, max(0, bin_id)))
        if slope_deg <= -0.5:
            out[i, 5] = 0.0
        elif slope_deg < 0.55:
            out[i, 5] = 1.0
        else:
            out[i, 5] = 2.0
    for lag, col in ((1, 2), (2, 3), (5, 4)):
        for i in range(lag, n_time):
            if np.isfinite(close[i]) and np.isfinite(close[i - lag]):
                out[i, col] = 1.0 if close[i] >= close[i - lag] else 0.0
    return out


def _next_trends(
    future: np.ndarray,
    eps: float,
    horizon: int,
    method: str,
) -> List[Tuple[float, float, int]]:
    """
    First `horizon` bottom-up segments on prices strictly after t.
    Each item is (slope, duration, end_offset_from_future_start).
    A segment that consumes the whole lookahead is treated as unfinished.
    """
    if future.size < 2 or not np.isfinite(eps):
        return []
    future = np.asarray(future, dtype=np.float64).reshape(-1)
    if np.isfinite(future).all():
        filled = future
    else:
        filled = pd.Series(future).ffill().to_numpy(dtype=np.float64)
        if not np.isfinite(filled).all():
            return []
    segs = segment_close_series(filled, float(eps), method=method)
    out = []
    for x0, _y0, x1, _y1 in segs[:horizon]:
        x0i, x1i = int(x0), int(x1)
        if x1i >= len(filled) - 1 and x1i - x0i + 1 >= len(filled):
            break
        geo = _slope_duration(filled, x0i, x1i)
        if geo is None:
            break
        out.append((geo[0], geo[1], x1i))
    return out


def rebuild_targets_for_wall(
    close_matrix: np.ndarray,
    epsilon: np.ndarray,
    anchor_idx: np.ndarray,
    wall_idx: int,
    horizon: int,
    segmentation_method: str,
    slope_mode: str = "signed",
    base_y=None,
    base_target_end=None,
    base_target_mask=None,
):
    """Re-segment future prices using only prices available before one fold wall.

    Bottom-up PLA boundaries can change when later prices are appended. Filtering
    a globally segmented target by its end date is therefore insufficient; each
    fold must construct Y from a future slice capped at that fold's own wall.
    """
    closes = np.asarray(close_matrix, dtype=np.float64)
    single_node = closes.ndim == 1
    if single_node:
        closes = closes[:, None]
    eps = np.asarray(epsilon, dtype=np.float64).reshape(-1)
    anchors = np.asarray(anchor_idx, dtype=np.int32).reshape(-1)
    h_count = int(max(1, horizon))
    n_samples, n_nodes = len(anchors), closes.shape[1]
    if eps.size != n_nodes:
        raise ValueError(f"epsilon has {eps.size} values for {n_nodes} close series")

    output_dim = 3 if str(slope_mode) == "dir_mag" else 2
    if base_y is None:
        y = np.zeros((n_samples, n_nodes, h_count, output_dim), dtype=np.float32)
        mask = np.zeros((n_samples, n_nodes, h_count), dtype=np.float32)
        target_end = np.full((n_samples, n_nodes), -1, dtype=np.int32)
    else:
        base = np.asarray(base_y, dtype=np.float32)
        base_mask = np.asarray(base_target_mask, dtype=np.float32)
        base_end = np.asarray(base_target_end, dtype=np.int32)
        if single_node:
            y = base[:, None, None, :].copy() if h_count == 1 else base[:, None, :, :].copy()
            mask = (
                base_mask.reshape(n_samples, 1, 1).copy()
                if h_count == 1
                else base_mask[:, None, :].copy()
            )
            target_end = base_end.reshape(n_samples, 1).copy()
        else:
            y = base[:, :, None, :].copy() if h_count == 1 else base.copy()
            mask = base_mask[:, :, None].copy() if h_count == 1 else base_mask.copy()
            target_end = base_end.copy()

    wall = min(int(wall_idx), int(closes.shape[0] - 1))
    for s, q in enumerate(anchors):
        # The globally cached label already used only q+1:q+1+TARGET_LOOKAHEAD.
        # Re-segment only anchors whose cached lookahead crossed this fold wall.
        if base_y is not None and int(q) + TARGET_LOOKAHEAD <= wall:
            continue
        y[s] = 0.0
        mask[s] = 0.0
        target_end[s] = -1
        future_stop = min(wall + 1, int(q) + 1 + TARGET_LOOKAHEAD)
        if future_stop <= int(q) + 1:
            continue
        for n in range(n_nodes):
            trends = _next_trends(
                closes[int(q) + 1:future_stop, n],
                eps[n],
                h_count,
                segmentation_method,
            )
            if len(trends) < h_count:
                continue
            for h, (slope, duration, end_offset) in enumerate(trends):
                if str(slope_mode) == "dir_mag":
                    y[s, n, h, 0] = 1.0 if slope >= 0 else 0.0
                    y[s, n, h, 1] = abs(slope)
                    y[s, n, h, 2] = duration
                else:
                    y[s, n, h, 0] = slope
                    y[s, n, h, 1] = duration
                mask[s, n, h] = 1.0
                target_end[s, n] = int(q) + 1 + int(end_offset)

    if h_count == 1:
        y = y[:, :, 0, :]
        mask = mask[:, :, 0]
    if single_node:
        y = y[:, 0]
        mask = mask[:, 0]
        target_end = target_end[:, 0]
    return y, target_end, mask


def build_calendar_supervised(
    raw: Dict[str, pd.DataFrame],
    feature_type: str = "trend",
    window_size: int = W,
    horizon: int = 1,
    feature_mode: str = "eng",
    segmentation_method: str = "bottomup",
    holdout_fraction: float = HOLDOUT_FRACTION,
    manifest_path: str = PANEL_MANIFEST,
    train_percent=None,
    val_percent=None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Build development+holdout samples.

    Epsilon is fit on the first 50% of each stock's own development prints,
    then frozen. The holdout is not part of that fit. The training loop drops
    anchors in the last D days before a wall, and dates where a stock that
    has already started trading has no finished label (see fold_keep_mask).
    """
    win = resolve_window_size(window_size)
    train_pct, val_pct = resolve_walkforward_split(train_percent, val_percent)
    k_max = line_capacity(win)
    feature_type = str(feature_type).strip().lower()
    if feature_type not in ("trend", "pointdata", "pointrend"):
        raise ValueError(feature_type)
    horizon = int(max(1, horizon))
    feature_mode = normalize_feature_mode(feature_mode)
    panel = panel_tickers(manifest_path)
    tickers = [t for t in panel if t in raw]
    if len(tickers) not in (1, PANEL_SIZE):
        raise ValueError(
            f"Pass the full {PANEL_SIZE}-stock study panel or exactly one panel "
            f"ticker, found {len(tickers)}"
        )
    dates, closes = close_matrix_from_frames(raw, tickers)
    n_time, n_nodes = closes.shape
    holdout_start = int(round(n_time * (1.0 - holdout_fraction)))
    dev_end = holdout_start  # exclusive
    init_train_end = int(dev_end * train_pct / 100.0)
    if init_train_end <= win + 5:
        raise ValueError(
            "Development region is too short for the first walk-forward train "
            f"fold ({train_pct:g}% of development, W={win})"
        )

    # Each stock is calibrated on the first 50% of its own development prints.
    # A name that lists after 2008 still gets an epsilon. The holdout is not
    # in the slice.
    eps = np.array(
        [
            calibrate_epsilon(
                development_fit_closes(closes[:, n], dev_end, window_size=win),
                segmentation_method,
                window_size=win,
                ticker=tickers[n],
            )
            for n in range(n_nodes)
        ],
        dtype=np.float64,
    )
    print(
        f"[PLA] Fitted per-stock epsilon for {n_nodes} ticker(s); "
        f"{int(np.isfinite(eps).sum())} finite",
        flush=True,
    )

    signals = None
    csv_values = None
    if feature_mode == "eng":
        signals = np.stack(
            [causal_trend_signals(closes[:, n], window=SIGNAL_ROLL) for n in range(n_nodes)],
            axis=1,
        )  # [T, N, 6]
        side = N_SIGNALS
        print("[CALENDAR] Causal --eng signals done", flush=True)
    elif feature_mode == "raw":
        side = 0
    else:
        csv_values = _csv_columns(raw, tickers, dates)
        side = int(csv_values.shape[-1])

    anchors = list(range(win - 1, n_time - 2))
    n_samples = len(anchors)
    # Pointdata stays on the W-day calendar. Trend and point+trend use one
    # step per PLA line inside that window, stored right-aligned up to k_max.
    # eng adds the six causal signals. raw keeps close or the line geometry.
    # csv keeps the numeric CSV columns and, for trend/pointrend, the line geometry.
    if feature_type == "pointdata":
        point_dim = side if feature_mode == "csv" else 1 + side
        X = np.zeros((n_samples, n_nodes, win, point_dim), dtype=np.float32)
    elif feature_type == "trend":
        X = np.zeros((n_samples, n_nodes, k_max, TOKEN_DIM + side), dtype=np.float32)
    else:
        tail = side if feature_mode == "csv" else 2 + side
        X = np.zeros((n_samples, n_nodes, k_max, TOKEN_DIM + tail), dtype=np.float32)
    Y = np.zeros((n_samples, n_nodes, horizon, 2), dtype=np.float32)
    target_mask = np.zeros((n_samples, n_nodes, horizon), dtype=np.float32)
    node_mask = np.zeros((n_samples, n_nodes), dtype=np.float32)
    trend_mask = np.zeros((n_samples, n_nodes, k_max), dtype=np.float32)
    target_end = np.full((n_samples, n_nodes), -1, dtype=np.int32)
    anchor_idx = np.asarray(anchors, dtype=np.int32)

    print(
        f"[CALENDAR] Building {n_samples} samples × {n_nodes} stocks "
        f"(W={win}, {feature_type}). This is preprocessing.",
        flush=True,
    )
    pointdata = feature_type == "pointdata"
    progress_every = max(1, n_samples // 10)
    for s, q in enumerate(anchors):
        if s == 0 or (s + 1) % progress_every == 0 or s + 1 == n_samples:
            print(f"[CALENDAR] Sample {s + 1}/{n_samples}", flush=True)
        c0 = q - (win - 1)
        for n in range(n_nodes):
            window = closes[c0 : q + 1, n]
            daily = np.nan_to_num(window, nan=0.0).astype(np.float32)
            sig = None if signals is None else signals[c0:q + 1, n]
            csv_win = None if csv_values is None else csv_values[c0:q + 1, n]
            if pointdata:
                valid_input = bool(
                    np.isfinite(window[-1]) and int(np.isfinite(window).sum()) >= 2
                )
                node_mask[s, n] = 1.0 if valid_input else 0.0
                if feature_mode == "csv":
                    X[s, n] = csv_win
                else:
                    X[s, n, :, 0] = daily
                    if sig is not None:
                        X[s, n, :, 1:] = sig
            else:
                tokens, tmask, end_idx, start_px, end_px = _input_tokens(
                    window, eps[n], segmentation_method, window_size=win,
                )
                trend_mask[s, n] = tmask
                valid_input = bool(tmask.sum() > 0 and np.isfinite(window[-1]))
                node_mask[s, n] = 1.0 if valid_input else 0.0
                # One step per line. Extra channels belong to the day that line ends.
                # Point+trend in eng/raw also stores the closes at the line's two ends.
                X[s, n, :, :TOKEN_DIM] = tokens
                real = np.flatnonzero(tmask > 0)
                for k in real:
                    e = int(end_idx[k])
                    cursor = TOKEN_DIM
                    if feature_type == "pointrend" and feature_mode != "csv":
                        X[s, n, k, cursor] = start_px[k]
                        X[s, n, k, cursor + 1] = end_px[k]
                        cursor += 2
                    if sig is not None:
                        X[s, n, k, cursor:] = sig[e]
                    elif csv_win is not None:
                        X[s, n, k, cursor:] = csv_win[e]
            if not valid_input:
                continue
            fut_end = min(n_time, q + 1 + TARGET_LOOKAHEAD)
            # Do not let a development anchor's label read the holdout.
            if q < dev_end:
                fut_end = min(fut_end, dev_end)
            future = closes[q + 1 : fut_end, n]
            trends = _next_trends(future, eps[n], horizon, segmentation_method)
            if len(trends) < horizon:
                continue
            ok = True
            for h, (slope, dur, end_off) in enumerate(trends):
                end_i = (q + 1) + int(end_off)
                if q < dev_end and end_i >= dev_end:
                    ok = False
                    break
                Y[s, n, h, 0] = slope
                Y[s, n, h, 1] = dur
                target_mask[s, n, h] = 1.0
                target_end[s, n] = end_i
            if not ok:
                target_mask[s, n] = 0.0
                target_end[s, n] = -1

    # Per sample: the longest line sequence among the stocks in that window.
    if pointdata:
        line_count = np.full(n_samples, int(win), dtype=np.int32)
        time_axis = "calendar_days"
    else:
        line_count = trend_mask.sum(axis=-1).max(axis=1).astype(np.int32)
        time_axis = "trend_lines"

    # Drop dates that cannot support a graph sample.
    labelled = (target_mask[:, :, 0] > 0) & (node_mask > 0)
    keep = labelled.sum(axis=1) >= 1
    X, Y = X[keep], Y[keep]
    target_mask, node_mask = target_mask[keep], node_mask[keep]
    trend_mask, target_end = trend_mask[keep], target_end[keep]
    line_count = line_count[keep]
    anchor_idx = anchor_idx[keep]
    # A stock has started once it has a real close on or before the anchor.
    # Missing closes stay NaN. The count is how many stocks must have a label.
    seen = np.cumsum(np.isfinite(closes).astype(np.int32), axis=0) > 0
    listed_count = seen[np.asarray(anchors, dtype=np.int32)].sum(axis=1).astype(np.int16)
    listed_count = listed_count[keep]
    if int(np.sum(keep)) == 0:
        failed = [
            tickers[i]
            for i, value in enumerate(eps)
            if not np.isfinite(value)
        ]
        detail = (
            f" Non-finite PLA epsilon for {failed}."
            if failed
            else " PLA may have oversmoothed so no future trend finishes "
            f"inside TARGET_LOOKAHEAD={TARGET_LOOKAHEAD}."
        )
        raise ValueError(
            "No labelled calendar samples for "
            + ", ".join(tickers)
            + "."
            + detail
        )
    if horizon == 1:
        Y = Y[:, :, 0, :]
        target_mask_out = target_mask[:, :, 0]
    else:
        target_mask_out = target_mask

    extras = {
        "anchor_idx": anchor_idx,
        "anchor_dates": dates[anchor_idx].astype("datetime64[ns]"),
        "target_end_idx": target_end,
        "target_mask": target_mask_out,
        "node_mask": node_mask,
        "trend_mask": trend_mask,
        "line_count": line_count,
        "listed_count": listed_count,
        "time_axis": time_axis,
        "epsilon": eps,
        "epsilon_scope": EPSILON_SCOPE,
        "epsilon_fit_percent": int(EPSILON_FIT_PERCENT),
        "epsilon_duration_band": [float(v) for v in DURATION_BAND],
        "target_rebuild_version": TARGET_REBUILD_VERSION,
        "target_context": {
            "close_matrix": closes.astype(np.float32),
            "epsilon": eps.astype(np.float64),
            "segmentation_method": segmentation_method,
            "horizon": int(horizon),
        },
        "tickers": tickers,
        "panel_size": int(len(tickers)),
        "study_panel_excluded": list(STUDY_PANEL_EXCLUDED),
        "holdout_start_idx": int(dev_end),
        "calendar_end_idx": int(len(dates) - 1),
        "calendar_dates": dates.astype("datetime64[ns]"),
        "normalization_info": {
            "input_feature_dim": int(X.shape[-1]),
            "signal_names": list(SIGNAL_NAMES),
        },
        "feature_layout": feature_type,
        "feature_mode": feature_mode,
        "alignment": "calendar_anchor",
        "window_size": int(win),
        "line_capacity": int(k_max),
        "signal_roll": int(SIGNAL_ROLL),
        "input_window_days": int(win),
        "holdout_fraction": float(holdout_fraction),
        "train_percent": float(train_pct),
        "val_percent": float(val_pct),
        "coverage_min": COVERAGE_MIN,
    }
    return X.astype(np.float32), Y.astype(np.float32), extras


def embargo_from_labels(y, target_end, target_mask, holdout_start_idx: int) -> int:
    """D from development labels that finish before the holdout wall."""
    finished = finished_target_mask(
        target_end, target_mask, int(holdout_start_idx) - 1,
    )
    y = np.asarray(y)
    dur = label_duration(y)
    while dur.ndim > finished.ndim and dur.shape[-1] == 1:
        dur = dur[..., 0]
    if dur.shape != finished.shape:
        dur = np.broadcast_to(dur, finished.shape)
    return embargo_days(dur[finished])


def finished_target_mask(target_end, target_mask, wall_idx: int) -> np.ndarray:
    """Target-valid mask with end indices expanded across horizon when needed."""
    te = np.asarray(target_end)
    tm = np.asarray(target_mask)
    while te.ndim < tm.ndim:
        te = te[..., None]
    return (te >= 0) & (te <= int(wall_idx)) & (tm > 0)


def label_good(target_end, target_mask, wall_idx: int) -> np.ndarray:
    """Stocks whose target finishes on or before wall_idx."""
    te = np.asarray(target_end)
    tm = np.asarray(target_mask)
    while tm.ndim > te.ndim:
        tm = tm[..., 0]
    return (te >= 0) & (te <= int(wall_idx)) & (tm > 0)


def holdout_row_keep(
    anchor_idx,
    target_end,
    target_mask,
    y_development,
    dev_target_end,
    dev_target_mask,
    holdout_start_idx: int,
    calendar_end_idx: int,
    coverage_min: int,
    listed_count=None,
):
    """
    Drop holdout anchors in the last D days, and dates that do not cover
    every stock that has already started trading.
    `D` is the 99th percentile of development durations that finish before the holdout.
    """
    embargo = embargo_from_labels(
        y_development, dev_target_end, dev_target_mask, holdout_start_idx,
    )
    keep = fold_keep_mask(
        anchor_idx, target_end, target_mask, int(calendar_end_idx), embargo, coverage_min,
        listed_count=listed_count,
    )
    good = label_good(target_end, target_mask, int(calendar_end_idx))
    return keep, good, embargo


def development_sample_count(anchor_idx: np.ndarray, holdout_start_idx: int) -> int:
    """Leading samples whose anchor date is still inside the development calendar.

    The holdout is the latest 20% of calendar dates, not the last 20% of rows
    left after dropping unlabelled dates.
    """
    anchor_idx = np.asarray(anchor_idx)
    dev = anchor_idx < int(holdout_start_idx)
    if dev.size == 0 or not bool(np.any(dev)) or not bool(np.any(~dev)):
        raise ValueError("Calendar split needs both development and holdout anchors")
    cut = int(np.flatnonzero(~dev)[0])
    if bool(np.any(dev[cut:])):
        raise ValueError("Holdout anchors are not a suffix of the sample array")
    return cut


def embargo_days(durations: np.ndarray) -> int:
    """D = 99th percentile of finished training durations, at least 1 day."""
    d = np.asarray(durations, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return 1
    return int(max(1, np.ceil(np.percentile(d, 99))))


def fold_keep_mask(
    anchor_idx: np.ndarray,
    target_end_idx: np.ndarray,
    target_mask: np.ndarray,
    wall_idx: int,
    embargo: int,
    coverage_min: int = COVERAGE_MIN,
    listed_count=None,
) -> np.ndarray:
    """
    Keep anchors that are at least `embargo` trading-index steps before `wall_idx`.

    When `listed_count` is set, every stock that has already started trading
    must have a target that ends on or before the wall. A fixed `coverage_min`
    is used only when `listed_count` is absent.
    """
    anchor_idx = np.asarray(anchor_idx)
    target_end_idx = np.asarray(target_end_idx)
    target_mask = np.asarray(target_mask)
    while target_mask.ndim > target_end_idx.ndim:
        target_mask = target_mask[..., 0]
    if target_end_idx.ndim == 1:
        target_end_idx = target_end_idx.reshape(-1, 1)
    if target_mask.ndim == 1:
        target_mask = target_mask.reshape(-1, 1)
    labelled = target_mask > 0
    finished = labelled & (target_end_idx >= 0) & (target_end_idx <= wall_idx)
    coverage = finished.sum(axis=1)
    early_enough = anchor_idx <= (int(wall_idx) - int(embargo))
    if listed_count is None:
        needed = np.full(coverage.shape, int(coverage_min), dtype=np.int32)
    else:
        needed = np.asarray(listed_count).reshape(-1)
        if needed.shape[0] != coverage.shape[0]:
            raise ValueError(
                f"listed_count length {needed.shape[0]} != samples {coverage.shape[0]}"
            )
    return early_enough & (needed > 0) & (coverage >= needed)
