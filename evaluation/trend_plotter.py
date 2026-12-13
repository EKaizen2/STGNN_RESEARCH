"""
Unified trend-forecast plotting and artifact saving for DNN and STGNN pipelines.

Adapts to window size W and prediction horizon H:
  - Continuous diagnostic: chains the first horizon step (h=0) across test samples.
  - Prediction CSVs: one row per (sample[, node], horizon) with slope/duration.
  - STGNN graph diagnostics: learned adjacency + centrality (refreshed on test batch).
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from evaluation.path_layout import wh_suffix

Array = np.ndarray


def sanitize_name(name: str) -> str:
    try:
        return str(name).replace("/", "-").replace(" ", "_")
    except Exception:
        return str(name)


def add_horizon_axis(y: Array, pipeline: str) -> Tuple[Array, int]:
    """
    Ensure an explicit horizon axis on signed-slope/duration targets.

    DNN:  [S, C] -> [S, 1, C]  or  [S, H, C] unchanged
    STGNN: [S, N, C] -> [S, N, 1, C]  or  [S, N, H, C] unchanged
    """
    y = np.asarray(y)
    if pipeline == "dnn":
        if y.ndim == 2:
            return y[:, np.newaxis, :], 1
        if y.ndim == 3:
            return y, int(y.shape[1])
        raise ValueError(f"DNN y must be 2D or 3D, got shape {y.shape}")
    if pipeline == "stgnn":
        if y.ndim == 3:
            return y[:, :, np.newaxis, :], 1
        if y.ndim == 4:
            return y, int(y.shape[2])
        raise ValueError(f"STGNN y must be 3D or 4D, got shape {y.shape}")
    raise ValueError(f"Unknown pipeline: {pipeline}")


def trim_polyline_to_max_time(
    x_arr: Array,
    y_arr: Array,
    cp_x_arr: Array,
    cp_y_arr: Array,
    max_time: float,
) -> Tuple[Array, Array, Array, Array]:
    if len(x_arr) == 0:
        return x_arr, y_arr, cp_x_arr, cp_y_arr
    mask = x_arr <= max_time
    if mask[-1]:
        x_t, y_t = x_arr[mask], y_arr[mask]
    else:
        idx = int(np.argmax(~mask))
        x0, y0 = x_arr[idx - 1], y_arr[idx - 1]
        x1, y1 = x_arr[idx], y_arr[idx]
        if x1 == x0:
            y_at = y0
        else:
            ratio = (max_time - x0) / (x1 - x0)
            y_at = y0 + ratio * (y1 - y0)
        x_t = np.concatenate([x_arr[mask], np.array([max_time], dtype=np.float32)])
        y_t = np.concatenate([y_arr[mask], np.array([y_at], dtype=np.float32)])
    cp_mask = cp_x_arr <= max_time
    return x_t, y_t, cp_x_arr[cp_mask], cp_y_arr[cp_mask]


def reconstruct_continuous_rolling(
    start_val: float,
    slopes: Array,
    durations: Array,
    max_time: float = 100.0,
) -> Tuple[Array, Array, Array, Array]:
    """Chain segment predictions (typically h=0 per sample) up to max_time days."""
    x_vals = [0.0]
    y_vals = [float(start_val)]
    cx, cy = 0.0, float(start_val)
    cps_x, cps_y = [0.0], [float(start_val)]
    for s, d in zip(np.asarray(slopes).ravel(), np.asarray(durations).ravel()):
        d_i = int(max(1, np.rint(float(abs(d)))))
        s_use = float(np.clip(float(s), -89.9, 89.9))
        dy = math.tan(math.radians(s_use)) * d_i
        nx, ny = cx + d_i, cy + dy
        x_vals.append(nx)
        y_vals.append(ny)
        cps_x.append(nx)
        cps_y.append(ny)
        cx, cy = nx, ny
        if nx >= max_time:
            break
    x_a = np.array(x_vals, dtype=np.float32)
    y_a = np.array(y_vals, dtype=np.float32)
    cpx = np.array(cps_x, dtype=np.float32)
    cpy = np.array(cps_y, dtype=np.float32)
    if len(x_a) > 0 and x_a[-1] > max_time:
        x0, y0 = x_a[-2], y_a[-2]
        x1, y1 = x_a[-1], y_a[-1]
        ratio = (max_time - x0) / (x1 - x0) if x1 != x0 else 0.0
        y_a[-1] = y0 + ratio * (y1 - y0)
        x_a[-1] = max_time
    return x_a, y_a, cpx, cpy


def _robust_ylim(series_list: List[Array]) -> Optional[Tuple[float, float]]:
    parts = [s[np.isfinite(s)] for s in series_list if s is not None and len(s) > 0]
    if not parts:
        return None
    arr = np.concatenate(parts)
    if arr.size == 0:
        return None
    lo, hi = np.nanpercentile(arr, [1, 99])
    y_min = float(np.nanmin([lo, np.nanmin(arr)]))
    y_max = float(np.nanmax([hi, np.nanmax(arr)]))
    y_range = max(1.0, y_max - y_min)
    pad = min(100.0, max(50.0, 0.1 * y_range))
    return y_min - pad, y_max + pad


def _metric_axis_label(metric: str, output: str) -> str:
    """Human-readable y-axis label (sMAPE, not MAPE)."""
    name = "sMAPE" if metric == "smape" else metric.upper()
    return f"{name} - {output}"


def plot_avg_learning_curves(
    history: List[Dict],
    metrics: List[str],
    outputs: List[str],
    out_dir: str,
    fname_prefix: str,
    title_prefix: str,
    save: bool = True,
    key_template: Optional[Dict[str, Tuple[str, str]]] = None,
) -> None:
    """Average train/val metric curves across walk-forward steps."""
    if not save or not history:
        return
    if key_template is None:
        key_template = {
            "rmse": ("train_rmse_", "val_rmse_"),
            "mae": ("train_mae_", "val_mae_"),
            "smape": ("train_smape_", "val_smape_"),
        }
    os.makedirs(out_dir, exist_ok=True)
    for m in metrics:
        train_prefix, val_prefix = key_template[m]
        for o in outputs:
            train_key, val_key = train_prefix + o, val_prefix + o
            min_epochs = None
            for h in history:
                if train_key in h and isinstance(h[train_key], (list, tuple)) and len(h[train_key]) > 0:
                    min_epochs = len(h[train_key]) if min_epochs is None else min(min_epochs, len(h[train_key]))
            if not min_epochs:
                continue
            avg_train, avg_val = [], []
            for e in range(min_epochs):
                tvals, vvals = [], []
                for h in history:
                    if train_key in h and len(h[train_key]) > e:
                        tvals.append(h[train_key][e])
                    if val_key in h and len(h[val_key]) > e:
                        vvals.append(h[val_key][e])
                if tvals:
                    avg_train.append(float(np.mean(tvals)))
                if vvals:
                    avg_val.append(float(np.mean(vvals)))
            if not avg_train and not avg_val:
                continue
            fig, ax = plt.subplots()
            # A line needs two points. One epoch is still a real measurement, so it is drawn as a marker.
            if avg_train:
                ax.plot(
                    range(1, len(avg_train) + 1), avg_train,
                    label="Train (avg)", color="C0", marker="o", markersize=6, linewidth=1.8,
                )
            if avg_val:
                ax.plot(
                    range(1, len(avg_val) + 1), avg_val,
                    label="Val (avg)", color="C1", linestyle="--", marker="s", markersize=6, linewidth=1.8,
                )
            n_epochs = max(len(avg_train), len(avg_val))
            if n_epochs == 1:
                ax.set_xlim(0.5, 1.5)
                ax.set_xticks([1])
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel("Epoch")
            ax.set_ylabel(_metric_axis_label(m, o))
            title_metric = "sMAPE" if m == "smape" else m.upper()
            ax.set_title(f"{title_prefix} {title_metric} ({o}) (Avg Walk-Forward)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{fname_prefix}_{m}_{o}_train_val_avg.png"))
            plt.close(fig)


def save_prediction_csvs(
    pipeline: str,
    y_true: Array,
    y_pred: Array,
    out_dir: str,
    base_filename: str,
    slope_mode: str = "signed",
    dir_mag_extras: Optional[Dict[str, Array]] = None,
    ticker_labels: Optional[List[str]] = None,
    ticker_single: Optional[str] = None,
) -> None:
    """
    Save true/pred slope & duration CSVs with horizon_idx when H > 1.

    y_true/y_pred are signed-slope + duration (already reconstructed for dir_mag).
    """
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    dir_mag_extras = dir_mag_extras or {}

    if pipeline == "dnn":
        y_true_h, H = add_horizon_axis(y_true, "dnn")
        y_pred_h, _ = add_horizon_axis(y_pred, "dnn")
        n_s = y_true_h.shape[0]
        ticker = ticker_single or "node"
        if H > 1:
            sample_col = np.repeat(np.arange(n_s, dtype=int), H)
            horizon_col = np.tile(np.arange(H, dtype=int), n_s)
            tickers_col = [ticker] * (n_s * H)
        else:
            sample_col = np.arange(n_s, dtype=int)
            horizon_col = None
            tickers_col = [ticker] * n_s

        def _base_cols():
            cols = {"sample_idx": sample_col, "ticker": tickers_col}
            if horizon_col is not None:
                cols["horizon_idx"] = horizon_col
            return cols

        true_cols = _base_cols()
        true_cols["true_slope_deg"] = y_true_h[..., 0].reshape(-1).astype(float)
        true_cols["true_duration"] = y_true_h[..., 1].reshape(-1).astype(float)
        if slope_mode == "dir_mag":
            if "dir_true_idx" in dir_mag_extras:
                true_cols["dir_true_idx"] = np.asarray(dir_mag_extras["dir_true_idx"]).reshape(-1).astype(int)
            if "mag_true_deg" in dir_mag_extras:
                true_cols["mag_true_deg"] = np.asarray(dir_mag_extras["mag_true_deg"]).reshape(-1).astype(float)
            if "dur_true" in dir_mag_extras:
                true_cols["dur_true"] = np.asarray(dir_mag_extras["dur_true"]).reshape(-1).astype(float)

        pred_cols = _base_cols()
        pred_cols["pred_slope_deg"] = y_pred_h[..., 0].reshape(-1).astype(float)
        pred_cols["pred_duration"] = y_pred_h[..., 1].reshape(-1).astype(float)
        if slope_mode == "dir_mag":
            if "dir_pred_idx" in dir_mag_extras:
                pred_cols["dir_pred_idx"] = np.asarray(dir_mag_extras["dir_pred_idx"]).reshape(-1).astype(int)
            if "mag_pred_deg" in dir_mag_extras:
                pred_cols["mag_pred_deg"] = np.asarray(dir_mag_extras["mag_pred_deg"]).reshape(-1).astype(float)
            if "dur_pred" in dir_mag_extras:
                pred_cols["dur_pred"] = np.asarray(dir_mag_extras["dur_pred"]).reshape(-1).astype(float)

        pd.DataFrame(true_cols).to_csv(os.path.join(out_dir, f"{base_filename}_true_targets.csv"), index=False)
        pd.DataFrame(pred_cols).to_csv(os.path.join(out_dir, f"{base_filename}_pred_targets.csv"), index=False)
        return

    # STGNN
    y_true_h, H = add_horizon_axis(y_true, "stgnn")
    y_pred_h, _ = add_horizon_axis(y_pred, "stgnn")
    n_s, n_n = y_true_h.shape[0], y_true_h.shape[1]
    if ticker_labels is not None and len(ticker_labels) == n_n:
        labels_arr = np.array(ticker_labels, dtype=object)
    else:
        labels_arr = np.array([f"Node {i+1}" for i in range(n_n)], dtype=object)

    if H > 1:
        sample_col = np.repeat(np.arange(n_s, dtype=int), n_n * H)
        node_col = np.tile(np.repeat(np.arange(n_n, dtype=int), H), n_s)
        horizon_col = np.tile(np.arange(H, dtype=int), n_s * n_n)
        tickers_col = np.tile(np.repeat(labels_arr, H), n_s)
    else:
        sample_col = np.repeat(np.arange(n_s, dtype=int), n_n)
        node_col = np.tile(np.arange(n_n, dtype=int), n_s)
        horizon_col = None
        tickers_col = np.tile(labels_arr, n_s)

    def _base_cols():
        cols = {"sample_idx": sample_col, "ticker": tickers_col, "node_idx": node_col}
        if horizon_col is not None:
            cols["horizon_idx"] = horizon_col
        return cols

    true_cols = _base_cols()
    true_cols["true_slope_deg"] = y_true_h[..., 0].reshape(-1).astype(float)
    true_cols["true_duration"] = y_true_h[..., 1].reshape(-1).astype(float)
    if slope_mode == "dir_mag":
        if "dir_true_idx" in dir_mag_extras:
            true_cols["dir_true_idx"] = np.asarray(dir_mag_extras["dir_true_idx"]).reshape(-1).astype(int)
        if "mag_true_deg" in dir_mag_extras:
            true_cols["mag_true_deg"] = np.asarray(dir_mag_extras["mag_true_deg"]).reshape(-1).astype(float)
        if "dur_true" in dir_mag_extras:
            true_cols["dur_true"] = np.asarray(dir_mag_extras["dur_true"]).reshape(-1).astype(float)

    pred_cols = _base_cols()
    pred_cols["pred_slope_deg"] = y_pred_h[..., 0].reshape(-1).astype(float)
    pred_cols["pred_duration"] = y_pred_h[..., 1].reshape(-1).astype(float)
    if slope_mode == "dir_mag":
        if "dir_pred_idx" in dir_mag_extras:
            pred_cols["dir_pred_idx"] = np.asarray(dir_mag_extras["dir_pred_idx"]).reshape(-1).astype(int)
        if "mag_pred_deg" in dir_mag_extras:
            pred_cols["mag_pred_deg"] = np.asarray(dir_mag_extras["mag_pred_deg"]).reshape(-1).astype(float)
        if "dur_pred" in dir_mag_extras:
            pred_cols["dur_pred"] = np.asarray(dir_mag_extras["dur_pred"]).reshape(-1).astype(float)

    pd.DataFrame(true_cols).to_csv(os.path.join(out_dir, f"{base_filename}_true_targets.csv"), index=False)
    pd.DataFrame(pred_cols).to_csv(os.path.join(out_dir, f"{base_filename}_pred_targets.csv"), index=False)


def plot_continuous_trend_comparison(
    y_true: Array,
    y_pred: Array,
    pipeline: str,
    start_val: float,
    out_path: str,
    title: str,
    max_time: float = 100.0,
    max_samples: int = 1000,
    node_idx: int = 0,
) -> None:
    """
    Continuous true vs pred trends using the first horizon step (h=0) per test sample.
    When H>1, each sample contributes only its step-0 segment (rolling one-step-ahead view).
    """
    y_true_h, H = add_horizon_axis(y_true, pipeline)
    y_pred_h, _ = add_horizon_axis(y_pred, pipeline)
    K = min(y_true_h.shape[0], max_samples)
    if pipeline == "stgnn":
        true_slopes = y_true_h[:K, node_idx, 0, 0]
        true_durs = np.abs(np.rint(y_true_h[:K, node_idx, 0, 1])).astype(int)
        pred_slopes = y_pred_h[:K, node_idx, 0, 0]
        pred_durs = np.abs(np.rint(y_pred_h[:K, node_idx, 0, 1])).astype(int)
    else:
        true_slopes = y_true_h[:K, 0, 0]
        true_durs = np.abs(np.rint(y_true_h[:K, 0, 1])).astype(int)
        pred_slopes = y_pred_h[:K, 0, 0]
        pred_durs = np.abs(np.rint(y_pred_h[:K, 0, 1])).astype(int)

    xt, yt, cxt, cyt = reconstruct_continuous_rolling(start_val, true_slopes, true_durs, max_time)
    xp, yp, cxp, cyp = reconstruct_continuous_rolling(start_val, pred_slopes, pred_durs, max_time)
    xt, yt, cxt, cyt = trim_polyline_to_max_time(xt, yt, cxt, cyt, max_time)
    xp, yp, cxp, cyp = trim_polyline_to_max_time(xp, yp, cxp, cyp, max_time)

    from matplotlib.lines import Line2D  # type: ignore

    plt.figure(figsize=(24, 12))
    plt.plot(xt, yt, color="blue", linewidth=2.4, alpha=0.95)
    plt.plot(xp, yp, color="orange", linewidth=2.4, alpha=0.95)
    if len(cxt) > 1:
        plt.scatter(cxt[1:], cyt[1:], color="blue", s=36, alpha=0.9, marker="o")
    if len(cxp) > 1:
        plt.scatter(cxp[1:], cyp[1:], color="orange", s=36, alpha=0.9, marker="s")
    h_note = f" (h=0 per test sample)" if H > 1 else ""
    plt.xlabel("Time (days)")
    plt.ylabel("Price scale")
    plt.title(title + h_note)
    plt.legend(
        handles=[
            Line2D([0], [0], color="blue", lw=2.6, label="True trend"),
            Line2D([0], [0], color="orange", lw=2.6, label="Predicted trend"),
        ],
        loc="upper right",
    )
    plt.grid(True, alpha=0.3)
    lims = _robust_ylim([yt, yp])
    if lims is not None:
        plt.ylim(*lims)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def refresh_learned_adjacency(model: Any, X_batch: Optional[Array], device: Any) -> Array:
    """
    Run one forward pass so dynamic graphs (STGAT, DyGraphformer) reflect test inputs.
    Falls back to get_learned_adjacency() without refresh if X_batch is None.
    """
    import torch  # type: ignore

    if X_batch is not None and device is not None:
        model.eval()
        with torch.no_grad():
            x = torch.tensor(X_batch, dtype=torch.float32, device=device)
            if x.ndim == 3:
                x = x.unsqueeze(0)
            _ = model(x)
    if not hasattr(model, "get_learned_adjacency"):
        raise AttributeError("Model does not expose get_learned_adjacency()")
    adj_raw = model.get_learned_adjacency()
    if adj_raw is None:
        raise ValueError("get_learned_adjacency() returned None; enable adaptive adjacency.")
    adj_np = np.asarray(adj_raw, dtype=np.float32)
    if adj_np.ndim != 2 or adj_np.shape[0] != adj_np.shape[1]:
        raise ValueError(f"Learned adjacency must be square 2D, got {adj_np.shape}")
    if not np.all(np.isfinite(adj_np)):
        raise ValueError("Learned adjacency contains NaN/Inf")
    return adj_np


def plot_stgnn_graph_diagnostics(
    adjacency: Array,
    labels: List[str],
    out_dir_adj: str,
    out_dir_cent: str,
    fname_adj: str,
    fname_cent: str,
    fname_cent_csv: str,
    title_adj: str,
    title_cent: str,
) -> None:
    """Heatmap of learned adjacency + weighted-degree centrality network."""
    A = np.asarray(adjacency, dtype=np.float32)
    num_nodes = A.shape[0]
    os.makedirs(out_dir_adj, exist_ok=True)
    os.makedirs(out_dir_cent, exist_ok=True)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(A, cmap="viridis")
    cbar = plt.colorbar(im, ax=plt.gca())
    try:
        cbar.set_label("Edge weight", rotation=90)
    except Exception:
        pass
    tick_positions = np.arange(num_nodes)
    plt.xticks(tick_positions, labels, rotation=90)
    plt.yticks(tick_positions, labels)
    plt.gca().set_xticks(np.arange(-0.5, num_nodes, 1), minor=True)
    plt.gca().set_yticks(np.arange(-0.5, num_nodes, 1), minor=True)
    plt.grid(which="minor", color="gray", linestyle="-", linewidth=0.7, alpha=0.7)
    plt.gca().tick_params(which="minor", bottom=False, left=False)
    plt.title(title_adj)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir_adj, fname_adj), dpi=300, bbox_inches="tight")
    plt.close()

    import networkx as nx  # type: ignore
    import matplotlib.cm as cm  # type: ignore
    import matplotlib.colors as mcolors  # type: ignore

    G = nx.from_numpy_array(A, create_using=nx.DiGraph)
    for i, j in G.edges():
        G[i][j]["weight"] = float(A[i, j])
    strength = dict(G.degree(weight="weight"))
    values = np.array([float(strength.get(i, 0.0)) for i in range(num_nodes)], dtype=np.float32)
    vmin, vmax = float(values.min()), float(values.max())
    vrange = (vmax - vmin) if vmax > vmin else 1.0
    norm_vals = (values - vmin) / vrange
    pos = nx.spring_layout(G, weight="weight", seed=42)
    cmap = cm.get_cmap("coolwarm")
    node_colors = [cmap(float(x)) for x in norm_vals]
    node_sizes = norm_vals * 900.0 + 300.0

    weights = np.array([float(G[u][v]["weight"]) for u, v in G.edges()], dtype=np.float32)
    if weights.size == 0:
        weights = np.array([0.0], dtype=np.float32)
    wmin, wmax = float(np.min(weights)), float(np.max(weights))
    wrange = (wmax - wmin) if wmax > wmin else 1.0
    wnorm = (weights - wmin) / wrange
    edge_widths = 0.6 + 3.0 * wnorm
    edge_cmap = cm.get_cmap("Blues")
    edge_colors = [edge_cmap(float(w)) for w in wnorm]

    plt.figure(figsize=(12, 8))
    nx.draw_networkx_edges(
        G, pos, width=edge_widths, alpha=0.6, edge_color=edge_colors, arrows=False
    )
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        linewidths=0.8,
        edgecolors="white",
    )
    nx.draw_networkx_labels(G, pos, {i: labels[i] for i in range(num_nodes)}, font_size=8)
    sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca(), shrink=0.8)
    try:
        cbar.set_label("Weighted degree centrality (normalized)")
    except Exception:
        pass
    plt.axis("off")
    plt.title(title_cent)
    plt.savefig(os.path.join(out_dir_cent, fname_cent), dpi=300, bbox_inches="tight")
    plt.close()

    pd.DataFrame({"ticker": labels, "weighted_degree": values}).to_csv(
        os.path.join(out_dir_cent, fname_cent_csv), index=False
    )


def run_all_trend_plots(
    pipeline: str,
    save: bool,
    y_true: Array,
    y_pred: Array,
    history: List[Dict],
    params: Dict,
    plot_cfg: Dict,
) -> None:
    """
    Single entry point for learning curves, continuous trend plots, and prediction CSVs.
    plot_cfg holds paths, labels, extras, etc.
    """
    if not save:
        return
    window_size = int(params.get("window_size", 21))
    horizon = int(params.get("horizon", 1))
    slope_mode = plot_cfg.get("slope_mode", "signed")
    wh = wh_suffix(window_size, horizon)
    learn_prefix = str(plot_cfg["learning_fname_prefix"])
    if wh not in learn_prefix:
        learn_prefix = learn_prefix + wh
    pred_prefix = str(plot_cfg.get("pred_base_filename", learn_prefix))
    if wh not in pred_prefix:
        pred_prefix = pred_prefix + wh

    metrics = ["rmse", "mae", "smape"]
    outputs = ["slope", "duration"]

    plot_avg_learning_curves(
        history,
        metrics,
        outputs,
        plot_cfg["learning_out_dir"],
        learn_prefix,
        plot_cfg.get("learning_title_prefix", ""),
        save=True,
        key_template=plot_cfg.get("learning_key_template"),
    )

    if plot_cfg.get("save_combined_prediction_csv", True):
        try:
            save_prediction_csvs(
                pipeline,
                y_true,
                y_pred,
                plot_cfg["pred_out_dir"],
                pred_prefix,
                slope_mode=slope_mode,
                dir_mag_extras=plot_cfg.get("dir_mag_extras"),
                ticker_labels=plot_cfg.get("ticker_labels"),
                ticker_single=plot_cfg.get("ticker_single"),
            )
            print(f"Saved prediction CSVs to: {plot_cfg['pred_out_dir']}")
        except Exception as e:
            print(f"[PRED SAVE] Warning: failed to save prediction CSVs: {e}")

    if plot_cfg.get("continuous_out_path"):
        start_val = float(plot_cfg.get("continuous_start_val", 0.0))
        plot_continuous_trend_comparison(
            y_true=y_true,
            y_pred=y_pred,
            pipeline=pipeline,
            start_val=start_val,
            out_path=plot_cfg["continuous_out_path"],
            title=plot_cfg.get("continuous_title", "Continuous trend"),
            node_idx=int(plot_cfg.get("continuous_node_idx", 0)),
        )
