import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_rmse(y_true, y_pred):
    """
    Calculate Root Mean Square Error for each output dimension.
    Args:
        y_true: [batch, num_nodes, output_dim] or [batch, num_nodes, horizon, output_dim]
        y_pred: [batch, num_nodes, output_dim] or [batch, num_nodes, horizon, output_dim]
    Returns:
        rmse: [output_dim] — pooled over batch, nodes, and horizon (if present).
    """
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"

    # ndim-agnostic: pool over ALL non-output axes (batch, nodes, and horizon if present).
    output_dim = y_true.shape[-1]
    rmse = np.zeros(output_dim)
    for o in range(output_dim):
        err = y_true[..., o] - y_pred[..., o]
        rmse[o] = np.sqrt(np.mean(err ** 2))
    return rmse

def calculate_mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error for each output dimension.
    Args:
        y_true: [batch, num_nodes, output_dim] or [batch, num_nodes, horizon, output_dim]
        y_pred: [batch, num_nodes, output_dim] or [batch, num_nodes, horizon, output_dim]
    Returns:
        mae: [output_dim] — pooled over batch, nodes, and horizon (if present).
    """
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"

    # ndim-agnostic: pool over ALL non-output axes (batch, nodes, and horizon if present).
    output_dim = y_true.shape[-1]
    mae = np.zeros(output_dim)
    for o in range(output_dim):
        err = np.abs(y_true[..., o] - y_pred[..., o])
        mae[o] = np.mean(err)
    return mae

def calculate_smape(y_true, y_pred):
    """
    Symmetric MAPE (sMAPE) per output. Uses denominator |y_true|+|y_pred| to
    avoid blow-ups near zero and produce interpretable percentages.
    Returns shape [output_dim] (pooled over batch, nodes, horizon).
    """
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"
    epsilon = 1e-8

    # ndim-agnostic: pool over ALL non-output axes (batch, nodes, and horizon if present).
    output_dim = y_true.shape[-1]
    smape_vals = np.zeros(output_dim)
    for o in range(output_dim):
        true_vals = y_true[..., o]
        pred_vals = y_pred[..., o]
        num = 2.0 * np.abs(true_vals - pred_vals)
        den = np.abs(true_vals) + np.abs(pred_vals) + epsilon
        smape_vals[o] = np.mean(num / den) * 100.0
    return smape_vals

def _finite_pooled(tt, pp, eps):
    """Per-sample RMSE/MAE/sMAPE, ignoring non-finite (unlabelled) pairs."""
    valid = np.isfinite(tt) & np.isfinite(pp)
    count = valid.sum(axis=1)
    denom = np.maximum(count, 1)
    err = np.where(valid, tt - pp, 0.0)
    rmse_s = np.sqrt((err ** 2).sum(axis=1) / denom)
    mae_s = np.abs(err).sum(axis=1) / denom
    sm_terms = np.where(
        valid,
        2.0 * np.abs(tt - pp) / (np.abs(tt) + np.abs(pp) + eps),
        0.0,
    )
    smape_s = sm_terms.sum(axis=1) / denom * 100.0
    keep = count > 0
    if not np.any(keep):
        z = np.zeros(1, dtype=np.float64)
        return z, z, z
    return rmse_s[keep], mae_s[keep], smape_s[keep]


def _band_from_values(values):
    """Summarize a 1D array of per-sample metric values into a band dict."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
    }


def compute_banded_metrics(y_true, y_pred, output_names=("slope", "duration")):
    """
    Per-sample banded error metrics for the held-out test set.

    Methodology (fixed for the dissertation):
      - Axis 0 indexes the TEST SAMPLES (each sample = one input window).
      - The LAST axis indexes the output channels named by `output_names`.
      - Any axes in between (e.g. nodes for STGNN, horizon steps) are POOLED
        per sample, so each metric stays a true aggregate (RMSE does NOT
        collapse to absolute error whenever there is more than one pooled
        element per sample).
      - For every test sample we compute RMSE/MAE/sMAPE over its pooled
        elements; then the distribution of those per-sample values is
        summarized across samples into mean/std/min/max. The reported central
        value is the mean of the per-sample metric values; lower band =
        mean - std, upper band = mean + std (min/max also stored).

    Accepts shapes such as [S, C], [S, H, C], [S, N, C], [S, N, H, C].
    No resampling is performed.

    Returns: {output_name: {'rmse': {mean,std,min,max},
                            'mae':  {mean,std,min,max},
                            'smape': {mean,std,min,max}}}
    where 'smape' is symmetric MAPE in percent.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert y_true.shape == y_pred.shape, f"Shape mismatch: {y_true.shape} vs {y_pred.shape}"

    num_samples = y_true.shape[0]
    num_outputs = y_true.shape[-1]
    # Collapse all middle axes (nodes, horizon, ...) into one pooling axis.
    t = y_true.reshape(num_samples, -1, num_outputs)
    p = y_pred.reshape(num_samples, -1, num_outputs)

    eps = 1e-8
    result = {}
    for ci, name in enumerate(output_names):
        if ci >= num_outputs:
            break
        tt = t[..., ci]  # [S, M]
        pp = p[..., ci]  # [S, M]
        rmse_s, mae_s, smape_s = _finite_pooled(tt, pp, eps)
        result[name] = {
            'rmse': _band_from_values(rmse_s),
            'mae': _band_from_values(mae_s),
            'smape': _band_from_values(smape_s),
        }
    return result


def _run_scalar_errors(y_true, y_pred, output_names):
    """Return central test metrics using the same semantics as banded means."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.ndim < 2:
        raise ValueError("Expected a sample axis and an output-channel axis")
    if y_true.shape[0] == 0:
        raise ValueError("Cannot compute run metrics for an empty test set")

    num_samples = y_true.shape[0]
    num_outputs = y_true.shape[-1]
    t = y_true.reshape(num_samples, -1, num_outputs)
    p = y_pred.reshape(num_samples, -1, num_outputs)
    eps = 1e-8

    result = {}
    for ci, name in enumerate(output_names):
        if ci >= num_outputs:
            break
        tt = t[..., ci]
        pp = p[..., ci]
        rmse_s, mae_s, smape_s = _finite_pooled(tt, pp, eps)
        result[name] = {
            "rmse": float(np.mean(rmse_s)),
            "mae": float(np.mean(mae_s)),
            "smape": float(np.mean(smape_s)),
        }
    return result


def _slopes_as_samples_horizons(slopes):
    """Normalize a node-sliced or DNN slope array to [samples, horizons]."""
    slopes = np.asarray(slopes, dtype=np.float64)
    if slopes.ndim == 0:
        raise ValueError("Slopes must include a sample axis")
    if slopes.shape[0] == 0:
        raise ValueError("Slopes must contain at least one sample")
    return slopes.reshape(slopes.shape[0], -1)


def total_variation_ratio(y_true_slope, y_pred_slope, epsilon=1e-8):
    """
    Ratio of predicted to true chronological total variation.

    Slopes are normalized to [samples, horizons]. Differences are taken down
    the sample axis independently for each horizon, then summed globally.
    This gives the chronological definition for H=1 without joining the end
    of one horizon sequence to the start of another.
    """
    true_slope = _slopes_as_samples_horizons(y_true_slope)
    pred_slope = _slopes_as_samples_horizons(y_pred_slope)
    if true_slope.shape != pred_slope.shape:
        raise ValueError(
            f"Shape mismatch after slope normalization: "
            f"{true_slope.shape} vs {pred_slope.shape}"
        )
    true_tv = np.sum(np.abs(np.diff(true_slope, axis=0)))
    pred_tv = np.sum(np.abs(np.diff(pred_slope, axis=0)))
    return float(pred_tv / (true_tv + epsilon))


def slope_variance_ratio(y_true_slope, y_pred_slope, epsilon=1e-8):
    """Ratio of predicted to true slope variance over samples x horizons."""
    true_slope = _slopes_as_samples_horizons(y_true_slope)
    pred_slope = _slopes_as_samples_horizons(y_pred_slope)
    if true_slope.shape != pred_slope.shape:
        raise ValueError(
            f"Shape mismatch after slope normalization: "
            f"{true_slope.shape} vs {pred_slope.shape}"
        )
    return float(np.var(pred_slope) / (np.var(true_slope) + epsilon))


def compute_run_test_metrics(
    y_true,
    y_pred,
    output_names=("slope", "duration"),
    slope_metric_name="slope",
):
    """
    Compute one scalar metric dictionary for a ticker in one test run.

    Error metrics first pool all middle axes per sample and then average over
    samples, matching ``compute_banded_metrics(...)[...][metric]["mean"]``.
    TVR and SVR are attached only to ``slope_metric_name`` when that output is
    present. Supported inputs include DNN [S,C]/[S,H,C] and node-sliced STGNN
    [S,1,C]/[S,1,H,C].
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    metrics = _run_scalar_errors(y_true, y_pred, output_names)

    names = list(output_names)
    if slope_metric_name in metrics:
        slope_idx = names.index(slope_metric_name)
        true_slope = y_true[..., slope_idx]
        pred_slope = y_pred[..., slope_idx]
        metrics[slope_metric_name]["tvr"] = total_variation_ratio(
            true_slope, pred_slope
        )
        metrics[slope_metric_name]["svr"] = slope_variance_ratio(
            true_slope, pred_slope
        )
    return metrics


def aggregate_run_metrics(run_metrics):
    """
    Aggregate scalar run dictionaries as {output: {metric: {mean, std}}}.

    Population standard deviation (ddof=0) is used. Missing outputs or metrics
    in individual runs are ignored, allowing the same structure to aggregate
    regression and direction metrics such as accuracy/precision/recall/f1.
    """
    run_metrics = [metrics for metrics in run_metrics if metrics]
    if not run_metrics:
        return {}

    output_names = []
    for run in run_metrics:
        for output_name in run:
            if output_name not in output_names:
                output_names.append(output_name)

    result = {}
    for output_name in output_names:
        metric_names = []
        for run in run_metrics:
            for metric_name in run.get(output_name, {}):
                if metric_name not in metric_names:
                    metric_names.append(metric_name)
        result[output_name] = {}
        for metric_name in metric_names:
            values = [
                float(run[output_name][metric_name])
                for run in run_metrics
                if output_name in run and metric_name in run[output_name]
            ]
            if not values:
                continue
            result[output_name][metric_name] = {
                "mean": float(np.mean(values)),
                "std": 0.0 if len(values) == 1 else float(np.std(values, ddof=0)),
            }
    return result


def combine_ticker_run_metrics(ticker_run_metrics):
    """
    Combine ticker metrics while preserving run alignment.

    ``ticker_run_metrics`` may be a mapping of ticker to a sequence of scalar
    run dictionaries, or a sequence of those sequences. For each run index,
    available ticker scalar values are averaged first; those combined-run
    dictionaries are then aggregated across runs.
    """
    if hasattr(ticker_run_metrics, "values"):
        ticker_runs = list(ticker_run_metrics.values())
    else:
        ticker_runs = list(ticker_run_metrics)
    ticker_runs = [list(runs) for runs in ticker_runs if runs is not None]
    if not ticker_runs:
        return {}

    combined_runs = []
    for run_idx in range(max(len(runs) for runs in ticker_runs)):
        aligned = [
            runs[run_idx]
            for runs in ticker_runs
            if run_idx < len(runs) and runs[run_idx]
        ]
        if not aligned:
            continue

        combined = {}
        output_names = {name for run in aligned for name in run}
        for output_name in output_names:
            metric_names = {
                metric
                for run in aligned
                for metric in run.get(output_name, {})
            }
            combined[output_name] = {}
            for metric_name in metric_names:
                values = [
                    float(run[output_name][metric_name])
                    for run in aligned
                    if output_name in run and metric_name in run[output_name]
                ]
                if values:
                    combined[output_name][metric_name] = float(np.mean(values))
        combined_runs.append(combined)

    return aggregate_run_metrics(combined_runs)


def compute_banded_direction_accuracy(true_dir_idx, pred_dir_idx):
    """
    Per-sample direction-classification accuracy band (dir_mag mode).
    Inputs index test samples on axis 0; remaining axes (nodes x horizon)
    are pooled per sample. Returns {'acc': {mean,std,min,max}} in [0, 1].
    """
    true_dir_idx = np.asarray(true_dir_idx)
    pred_dir_idx = np.asarray(pred_dir_idx)
    num_samples = true_dir_idx.shape[0]
    t = true_dir_idx.reshape(num_samples, -1)
    p = pred_dir_idx.reshape(num_samples, -1)
    acc_s = np.mean((t == p).astype(np.float64), axis=1)
    return {'acc': _band_from_values(acc_s)}


def average_banded_metrics(banded_list):
    """
    Element-wise average of several banded-metric dicts (each as returned by
    compute_banded_metrics). Averages mean/std/min/max independently.
    Used to combine across runs (nruns) and across entities (DNN multi-ticker
    combined report = average of the upper/lower bands across tickers).
    """
    banded_list = [b for b in banded_list if b]
    if not banded_list:
        return {}
    out = {}
    for name in banded_list[0].keys():
        out[name] = {}
        for metric in banded_list[0][name].keys():
            out[name][metric] = {}
            for stat in ('mean', 'std', 'min', 'max'):
                vals = [b[name][metric][stat] for b in banded_list
                        if name in b and metric in b[name] and stat in b[name][metric]]
                out[name][metric][stat] = float(np.mean(vals)) if vals else 0.0
    return out


def calculate_node_wise_metrics(y_true, y_pred):
    """
    Calculate metrics for each node separately.
    Handles both 3D and legacy 4D predictions (collapses any horizon by taking first slice).
    
    Args:
        y_true: True values of shape [batch_size, num_nodes, num_features]
        y_pred: Predicted values of shape [batch_size, num_nodes, num_features]
    """
    # Collapse any legacy horizon dimension
    if len(y_pred.shape) == 4:
        y_pred = y_pred[:, :, 0, :]
    
    num_nodes = y_true.shape[1]
    node_metrics = {}
    
    for node in range(num_nodes):
        node_true = y_true[:, node, :]
        node_pred = y_pred[:, node, :]
        
        node_metrics[f'node_{node}'] = {
            'rmse': calculate_rmse(node_true, node_pred),
            'mae': calculate_mae(node_true, node_pred),
            'smape': calculate_smape(node_true, node_pred)
        }
    
    return node_metrics 