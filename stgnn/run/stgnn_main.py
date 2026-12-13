import click
from os import path, makedirs
from datetime import datetime
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import json
import os
import time
import torch  # type: ignore

from stgnn.evaluation.stgnn_walkforward import (
    walk_forward_dual_output_validation,
    comprehensive_memory_cleanup,
    _state_dict_cpu,
    is_cuda_oom_error,
    is_cuda_recoverable_error,
    get_gpu_memory_usage,
)
from stgnn.evaluation.grid_trial_worker import spawn_grid_walkforward_trial
from stgnn.models.gwn_trend import GWNTrendPredictor
from stgnn.models.astgcn_trend import ASTGCNTrendPredictor
from stgnn.models.tcgpn_trend import TCGPNTrendPredictor
from stgnn.models.stgat_trend import STGATTrendPredictor
from stgnn.models.dygraphformer_trend import DyGraphformerTrendPredictor
from stgnn.models.magnet_trend import MaGNetTrendPredictor
from stgnn.preprocessing.stgnn_preprocessor import to_stgnn_supervise
from preprocessing.calendar_dataset import (
    TARGET_REBUILD_VERSION,
    PANEL_SIZE,
    STUDY_PANEL_EXCLUDED,
    apply_json_window_and_split,
    epsilon_cache_is_current,
    panel_tickers,
)
from datasets.loader import CAUSAL_FILL_VERSION, load_multi_stock_features_csv
from stgnn.evaluation.stgnn_metrics import (
    compute_run_test_metrics,
    aggregate_run_metrics,
    combine_ticker_run_metrics,
)
from evaluation.test_normalization import normalize_test_inputs
from evaluation.trainval_refit import refit_on_trainval
from evaluation.batched_predict import predict_in_batches, resolve_eval_batch_size
from common.seeding import seed_everything
from common.cuda_device import cuda_memory_mb, place_module_on_device, resolve_training_device
from evaluation.trend_plotter import (
    run_all_trend_plots,
    save_prediction_csvs,
    refresh_learned_adjacency,
    plot_stgnn_graph_diagnostics,
)
from preprocessing.feature_mode import (
    resolve_feature_mode_flags,
    meta_feature_mode,
)
from evaluation.grid_config import format_grid_trial, save_grid_config, stgnn_grid_config_path
from preprocessing.segment_calibration import (
    default_manifest_path,
    load_segment_manifest,
    stgnn_manifest_error_label,
    manifest_label,
    manifest_labels_match,
)

# Default per-ticker segmentation manifest (override with --segment-manifest).
DEFAULT_SEGMENT_MANIFEST = default_manifest_path("jse_data", "bottomup")
from evaluation.path_layout import (
    normalize_feature,
    normalize_stgnn_spatial_mode,
    stgnn_algorithm_label,
    find_stgnn_processed_pickle,
    stgnn_processed_dir,
    stgnn_train_val_plot_dir,
    stgnn_forecast_plot_root,
    stgnn_adj_plot_dir,
    stgnn_centrality_plot_dir,
    stgnn_results_dir,
    stgnn_prediction_dir,
    stgnn_combined_results_dir,
    stgnn_across_prediction_dir,
    stgnn_checkpoint_dir,
    experiment_stem,
    checkpoint_filename,
    sanitize_ticker as _sanitize_ticker,
)


def _stgnn_resolve_ticker_labels(num_nodes: int, tickers_for_labels) -> list:
    if tickers_for_labels is not None and len(tickers_for_labels) == num_nodes:
        return [str(t) for t in tickers_for_labels]
    return [f"Node {i+1}" for i in range(num_nodes)]


def _stgnn_slice_node(arr, node_idx: int):
    """Keep node axis (size 1) for metrics and prediction CSVs."""
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim >= 2 and arr.shape[1] > node_idx:
        return arr[:, node_idx:node_idx + 1, ...]
    return arr


def _stgnn_dir_mag_extras_for_node(extras: dict, node_idx: int) -> dict:
    out = {}
    for key in ('dir_pred_idx', 'dir_true_idx', 'mag_true_deg', 'dur_true', 'mag_pred_deg', 'dur_pred'):
        if key not in extras:
            continue
        v = np.asarray(extras[key])
        if v.ndim >= 2 and v.shape[1] > node_idx:
            out[key] = v[:, node_idx:node_idx + 1, ...]
        elif v.ndim == 1:
            out[key] = v
    return out


def _fmt_stgnn_run_stat(stat) -> str:
    stat = stat or {'mean': 0.0, 'std': 0.0}
    return f"{stat.get('mean', 0.0):.4f} ± {stat.get('std', 0.0):.4f}"


def _stgnn_metric(summary: dict, output: str, metric: str) -> dict:
    return summary.get(output, {}).get(metric, {'mean': 0.0, 'std': 0.0})


def _stgnn_run_scope_note(nruns: int, *, per_ticker: bool) -> str:
    scope = (
        "central test metrics preserve per-sample horizon pooling; "
        f"reported values are mean ± std across {nruns} training run(s)"
    )
    if not per_ticker:
        scope += "; ticker scalars are averaged within each aligned run before run aggregation"
    return scope + "."


def _stgnn_build_eval_summaries(per_ticker_run_metrics):
    """Aggregate ticker scalars across runs and combine tickers in aligned runs."""
    per_ticker = [
        {
            'ticker': ticker_name,
            'run_metrics': runs,
            'metrics': aggregate_run_metrics(runs),
        }
        for ticker_name, runs in sorted(per_ticker_run_metrics.items())
    ]
    return per_ticker, combine_ticker_run_metrics(per_ticker_run_metrics)


def _print_stgnn_ticker_metrics(
    ticker: str, metrics: dict, slope_mode: str, nruns: int,
) -> None:
    print("\n" + "=" * 80)
    print(f"STGNN TEST RESULTS — TICKER: {ticker}")
    print(_stgnn_run_scope_note(nruns, per_ticker=True))
    print("=" * 80)
    if slope_mode == 'dir_mag':
        print("\nDIRECTION:")
        for metric, label in (
            ('accuracy', 'Accuracy'),
            ('precision', 'Precision (macro)'),
            ('recall', 'Recall (macro)'),
            ('f1', 'F1 (macro)'),
        ):
            print(f"  {label}: {_fmt_stgnn_run_stat(_stgnn_metric(metrics, 'direction', metric))}")
        for key, label in (
            ('magnitude', 'MAGNITUDE'),
            ('duration', 'DURATION'),
            ('signed_slope', 'SIGNED SLOPE (RECONSTRUCTED)'),
        ):
            print(f"\n{label}:")
            print(f"  RMSE: {_fmt_stgnn_run_stat(_stgnn_metric(metrics, key, 'rmse'))}")
            print(f"  sMAPE (%): {_fmt_stgnn_run_stat(_stgnn_metric(metrics, key, 'smape'))}")
            print(f"  MAE:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, key, 'mae'))}")
            if key == 'signed_slope':
                print(f"  TVR:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, key, 'tvr'))}")
                print(f"  SVR:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, key, 'svr'))}")
    else:
        for o in ('slope', 'duration'):
            print(f"\n{o.upper()} TEST:")
            print(f"  RMSE: {_fmt_stgnn_run_stat(_stgnn_metric(metrics, o, 'rmse'))}")
            print(f"  sMAPE (%): {_fmt_stgnn_run_stat(_stgnn_metric(metrics, o, 'smape'))}")
            print(f"  MAE:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, o, 'mae'))}")
            if o == 'slope':
                print(f"  TVR:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, o, 'tvr'))}")
                print(f"  SVR:  {_fmt_stgnn_run_stat(_stgnn_metric(metrics, o, 'svr'))}")


def _stgnn_ticker_results_df(
    ticker: str,
    metrics: dict,
    slope_mode: str,
    spatial_mode: str,
    segmentation_method: str,
    manifest_name: str,
    s_common: int,
    elapsed_time: float,
) -> pd.DataFrame:
    def _reg_cols(output):
        r = _stgnn_metric(metrics, output, 'rmse')
        m = _stgnn_metric(metrics, output, 'mae')
        s = _stgnn_metric(metrics, output, 'smape')
        tvr = _stgnn_metric(metrics, output, 'tvr') if output in ('slope', 'signed_slope') else {}
        svr = _stgnn_metric(metrics, output, 'svr') if output in ('slope', 'signed_slope') else {}
        return [
            r['mean'], r['std'], s['mean'], s['std'], m['mean'], m['std'],
            tvr.get('mean'), tvr.get('std'), svr.get('mean'), svr.get('std'),
        ]

    reg_columns = [
        'ticker', 'spatial_mode', 'segmentation_method', 'segment_manifest', 's_common', 'Output',
        'Test RMSE mean', 'Test RMSE std',
        'Test sMAPE mean (%)', 'Test sMAPE std (%)',
        'Test MAE mean', 'Test MAE std',
        'Test TVR mean', 'Test TVR std', 'Test SVR mean', 'Test SVR std',
        'Elapsed Time (s)',
    ]
    data = []
    if slope_mode == 'dir_mag':
        for key, label in (
            ('magnitude', 'magnitude'),
            ('duration', 'duration'),
            ('signed_slope', 'signed_slope (reconstructed)'),
        ):
            data.append(
                [ticker, spatial_mode, segmentation_method, manifest_name, s_common, label]
                + _reg_cols(key)
                + [elapsed_time]
            )
        if 'direction' in metrics:
            dir_columns = [
                'ticker', 'spatial_mode', 'segmentation_method', 'segment_manifest', 's_common', 'Target',
                'Accuracy mean', 'Accuracy std', 'Precision mean', 'Precision std',
                'Recall mean', 'Recall std', 'F1 mean', 'F1 std',
                'Elapsed Time (s)',
            ]
            direction = metrics['direction']
            dir_df = pd.DataFrame([[
                ticker, spatial_mode, segmentation_method, manifest_name, s_common, 'direction',
                direction['accuracy']['mean'], direction['accuracy']['std'],
                direction['precision']['mean'], direction['precision']['std'],
                direction['recall']['mean'], direction['recall']['std'],
                direction['f1']['mean'], direction['f1']['std'], elapsed_time,
            ]], columns=dir_columns)
            return pd.DataFrame(data, columns=reg_columns), dir_df
        return pd.DataFrame(data, columns=reg_columns), None
    else:
        for o in ('slope', 'duration'):
            data.append(
                [ticker, spatial_mode, segmentation_method, manifest_name, s_common, o]
                + _reg_cols(o)
                + [elapsed_time]
            )
    return pd.DataFrame(data, columns=reg_columns), None


def _graph_trainval_results_df(
    slope_mode: str,
    combined_metrics: dict,
    train_stats_runs,
    val_stats_runs,
    spatial_mode: str,
    segmentation_method: str,
    manifest_name: str,
    s_common: int,
    total_time: float,
    nruns: int,
) -> pd.DataFrame:
    """Walk-forward train/val and aligned-run combined ticker test metrics."""
    train_summary = aggregate_run_metrics(train_stats_runs)
    val_summary = aggregate_run_metrics(val_stats_runs)

    if slope_mode == 'dir_mag':
        columns = [
            'spatial_mode', 'segmentation_method', 'segment_manifest', 's_common', 'Target',
            'Test RMSE mean', 'Test RMSE std',
            'Test sMAPE mean (%)', 'Test sMAPE std (%)',
            'Test MAE mean', 'Test MAE std',
            'Test TVR mean', 'Test TVR std', 'Test SVR mean', 'Test SVR std',
            'Accuracy mean', 'Accuracy std', 'Precision mean', 'Precision std',
            'Recall mean', 'Recall std', 'F1 mean', 'F1 std',
            'Mean Train RMSE', 'Std Train RMSE', 'Mean Train sMAPE (%)', 'Std Train sMAPE (%)', 'Mean Train MAE', 'Std Train MAE',
            'Mean Val RMSE', 'Std Val RMSE', 'Mean Val sMAPE (%)', 'Std Val sMAPE (%)', 'Mean Val MAE', 'Std Val MAE',
            'Elapsed Time (s)',
        ]
        rows = []
        for key, label in (
            ('magnitude', 'magnitude'),
            ('duration', 'duration'),
            ('signed_slope', 'signed_slope (reconstructed)'),
        ):
            r = _stgnn_metric(combined_metrics, key, 'rmse')
            m = _stgnn_metric(combined_metrics, key, 'mae')
            s = _stgnn_metric(combined_metrics, key, 'smape')
            tvr = _stgnn_metric(combined_metrics, key, 'tvr') if key == 'signed_slope' else {}
            svr = _stgnn_metric(combined_metrics, key, 'svr') if key == 'signed_slope' else {}
            train_output = 'slope' if key == 'signed_slope' else key if key == 'duration' else None
            train_row = (
                [
                    _stgnn_metric(train_summary, train_output, 'rmse')['mean'],
                    _stgnn_metric(train_summary, train_output, 'rmse')['std'],
                    _stgnn_metric(train_summary, train_output, 'smape')['mean'],
                    _stgnn_metric(train_summary, train_output, 'smape')['std'],
                    _stgnn_metric(train_summary, train_output, 'mae')['mean'],
                    _stgnn_metric(train_summary, train_output, 'mae')['std'],
                    _stgnn_metric(val_summary, train_output, 'rmse')['mean'],
                    _stgnn_metric(val_summary, train_output, 'rmse')['std'],
                    _stgnn_metric(val_summary, train_output, 'smape')['mean'],
                    _stgnn_metric(val_summary, train_output, 'smape')['std'],
                    _stgnn_metric(val_summary, train_output, 'mae')['mean'],
                    _stgnn_metric(val_summary, train_output, 'mae')['std'],
                ]
                if train_output is not None else [None] * 12
            )
            rows.append([
                spatial_mode, segmentation_method, manifest_name, s_common, label,
                r['mean'], r['std'], s['mean'], s['std'], m['mean'], m['std'],
                tvr.get('mean'), tvr.get('std'), svr.get('mean'), svr.get('std'),
                None, None, None, None, None, None, None, None,
            ] + train_row + [total_time])
        direction = combined_metrics.get('direction', {})
        rows.append([
            spatial_mode, segmentation_method, manifest_name, s_common, 'direction',
            None, None, None, None, None, None, None, None, None, None,
            direction.get('accuracy', {}).get('mean'), direction.get('accuracy', {}).get('std'),
            direction.get('precision', {}).get('mean'), direction.get('precision', {}).get('std'),
            direction.get('recall', {}).get('mean'), direction.get('recall', {}).get('std'),
            direction.get('f1', {}).get('mean'), direction.get('f1', {}).get('std'),
            None, None, None, None, None, None, None, None, None, None, None, None,
            total_time,
        ])
        return pd.DataFrame(rows, columns=columns)

    columns = [
        'spatial_mode', 'segmentation_method', 'segment_manifest', 's_common', 'Output',
        'Test RMSE mean', 'Test RMSE std',
        'Test sMAPE mean (%)', 'Test sMAPE std (%)',
        'Test MAE mean', 'Test MAE std',
        'Test TVR mean', 'Test TVR std', 'Test SVR mean', 'Test SVR std',
        'Mean Train RMSE', 'Std Train RMSE', 'Mean Train sMAPE (%)', 'Std Train sMAPE (%)', 'Mean Train MAE', 'Std Train MAE',
        'Mean Val RMSE', 'Std Val RMSE', 'Mean Val sMAPE (%)', 'Std Val sMAPE (%)', 'Mean Val MAE', 'Std Val MAE',
        'Elapsed Time (s)',
    ]
    rows = []
    for o in ('slope', 'duration'):
        rb = _stgnn_metric(combined_metrics, o, 'rmse')
        mb_ = _stgnn_metric(combined_metrics, o, 'mae')
        sb_ = _stgnn_metric(combined_metrics, o, 'smape')
        tvr = _stgnn_metric(combined_metrics, o, 'tvr') if o == 'slope' else {}
        svr = _stgnn_metric(combined_metrics, o, 'svr') if o == 'slope' else {}
        rows.append([
            spatial_mode, segmentation_method, manifest_name, s_common, o,
            rb['mean'], rb['std'], sb_['mean'], sb_['std'], mb_['mean'], mb_['std'],
            tvr.get('mean'), tvr.get('std'), svr.get('mean'), svr.get('std'),
            _stgnn_metric(train_summary, o, 'rmse')['mean'], _stgnn_metric(train_summary, o, 'rmse')['std'],
            _stgnn_metric(train_summary, o, 'smape')['mean'], _stgnn_metric(train_summary, o, 'smape')['std'],
            _stgnn_metric(train_summary, o, 'mae')['mean'], _stgnn_metric(train_summary, o, 'mae')['std'],
            _stgnn_metric(val_summary, o, 'rmse')['mean'], _stgnn_metric(val_summary, o, 'rmse')['std'],
            _stgnn_metric(val_summary, o, 'smape')['mean'], _stgnn_metric(val_summary, o, 'smape')['std'],
            _stgnn_metric(val_summary, o, 'mae')['mean'], _stgnn_metric(val_summary, o, 'mae')['std'],
            total_time,
        ])
    return pd.DataFrame(rows, columns=columns)


def _print_graph_trainval_summary(train_stats_runs, val_stats_runs, nruns: int) -> None:
    outputs = ['slope', 'duration']
    train_summary = aggregate_run_metrics(train_stats_runs)
    val_summary = aggregate_run_metrics(val_stats_runs)

    print("\n" + "=" * 80)
    print("STGNN WALK-FORWARD TRAIN / VAL (graph-wide, all nodes)")
    print(
        "Each run reduces final-epoch walk-forward step metrics to one mean scalar; "
        f"reported values are mean ± std across {nruns} training run(s)."
    )
    print("=" * 80)
    for o in outputs:
        print(f"\n{o.upper()}:")
        print("  TRAIN:")
        for metric, label in (('rmse', 'RMSE'), ('smape', 'sMAPE (%)'), ('mae', 'MAE')):
            print(f"    {label}: {_fmt_stgnn_run_stat(_stgnn_metric(train_summary, o, metric))}")
        print("  VAL:")
        for metric, label in (('rmse', 'RMSE'), ('smape', 'sMAPE (%)'), ('mae', 'MAE')):
            print(f"    {label}: {_fmt_stgnn_run_stat(_stgnn_metric(val_summary, o, metric))}")


def _report_stgnn_combined(
    per_ticker: list,
    slope_mode: str,
    spatial_mode: str,
    dataset: str,
    feature: str,
    segmentation_method: str,
    manifest_name: str,
    error_label: str,
    algorithm: str,
    feature_mode: str,
    nruns: int,
    seed_label: str,
    start_time: str,
    save: bool,
    output,
    window_size: int,
    horizon: int,
) -> None:
    if len(per_ticker) < 2:
        return
    tickers = [r['ticker'] for r in per_ticker]
    combined = combine_ticker_run_metrics({
        r['ticker']: r['run_metrics'] for r in per_ticker
    })

    if slope_mode == 'dir_mag':
        names = [
            ('signed_slope', 'SIGNED SLOPE (RECONSTRUCTED)'),
            ('magnitude', 'MAGNITUDE'),
            ('duration', 'DURATION'),
        ]
    else:
        names = [('slope', 'SLOPE'), ('duration', 'DURATION')]

    print("\n" + "=" * 80)
    print(f"COMBINED STGNN TEST RESULTS — {len(per_ticker)} TICKERS: {tickers}")
    print(_stgnn_run_scope_note(nruns, per_ticker=False))
    print("=" * 80)
    if 'direction' in combined:
        for metric, label in (
            ('accuracy', 'Accuracy'), ('precision', 'Precision (macro)'),
            ('recall', 'Recall (macro)'), ('f1', 'F1 (macro)'),
        ):
            print(f"DIRECTION {label}: {_fmt_stgnn_run_stat(_stgnn_metric(combined, 'direction', metric))}")
    for key, label in names:
        print(f"\n{label}:")
        print(f"  RMSE: {_fmt_stgnn_run_stat(_stgnn_metric(combined, key, 'rmse'))}")
        print(f"  sMAPE (%): {_fmt_stgnn_run_stat(_stgnn_metric(combined, key, 'smape'))}")
        print(f"  MAE:  {_fmt_stgnn_run_stat(_stgnn_metric(combined, key, 'mae'))}")
        if key in ('slope', 'signed_slope'):
            print(f"  TVR:  {_fmt_stgnn_run_stat(_stgnn_metric(combined, key, 'tvr'))}")
            print(f"  SVR:  {_fmt_stgnn_run_stat(_stgnn_metric(combined, key, 'svr'))}")

    if save and per_ticker:
        rows = []
        for key, _label in names:
            r = _stgnn_metric(combined, key, 'rmse')
            m = _stgnn_metric(combined, key, 'mae')
            s = _stgnn_metric(combined, key, 'smape')
            tvr = _stgnn_metric(combined, key, 'tvr') if key in ('slope', 'signed_slope') else {}
            svr = _stgnn_metric(combined, key, 'svr') if key in ('slope', 'signed_slope') else {}
            rows.append({
                'Output': key,
                'Test RMSE mean': r['mean'], 'Test RMSE std': r['std'],
                'Test sMAPE mean (%)': s['mean'], 'Test sMAPE std (%)': s['std'],
                'Test MAE mean': m['mean'], 'Test MAE std': m['std'],
                'Test TVR mean': tvr.get('mean'), 'Test TVR std': tvr.get('std'),
                'Test SVR mean': svr.get('mean'), 'Test SVR std': svr.get('std'),
            })
        if 'direction' in combined:
            d = combined['direction']
            rows.append({
                'Output': 'direction',
                'Accuracy mean': d['accuracy']['mean'], 'Accuracy std': d['accuracy']['std'],
                'Precision mean': d['precision']['mean'], 'Precision std': d['precision']['std'],
                'Recall mean': d['recall']['mean'], 'Recall std': d['recall']['std'],
                'F1 mean': d['f1']['mean'], 'F1 std': d['f1']['std'],
            })
        df = pd.DataFrame(rows)
        df.insert(0, 'tickers', ';'.join(str(t) for t in tickers))
        df.insert(1, 'spatial_mode', spatial_mode)
        stem = experiment_stem(
            dataset, feature, segmentation_method, error_label, algorithm,
            slope_mode, feature_mode, window_size, horizon, nruns, seed_label,
        )
        out_dir = (
            stgnn_combined_results_dir(slope_mode, algorithm, feature)
            if output is None else path.join(output, "_ACROSS")
        )
        makedirs(out_dir, exist_ok=True)
        fn = (
            f"stgnn_results_ACROSS_{stem}_ntickers{len(per_ticker)}_started_at_{start_time}.csv"
        )
        df.to_csv(path.join(out_dir, fn), index=False)
        print(f"\nCombined results saved to: {path.join(out_dir, fn)}")


def load_hyperparameters(model_type: str = 'gwn'):
    config_path = os.path.join('hyperparameters', 'hyperparameters.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config[model_type]


STGNN_ALGORITHMS = ('gwn', 'astgcn', 'tcgpn', 'stgat', 'dygraphformer', 'magnet')
STGNN_PREDICTORS = {
    'gwn': GWNTrendPredictor,
    'astgcn': ASTGCNTrendPredictor,
    'tcgpn': TCGPNTrendPredictor,
    'stgat': STGATTrendPredictor,
    'dygraphformer': DyGraphformerTrendPredictor,
    'magnet': MaGNetTrendPredictor,
}
# Optimizer / walk-forward keys searched in grid but not passed to model __init__.
STGNN_RUNTIME_GRID_KEYS = frozenset({'batch_size', 'n_epochs', 'learning_rate', 'weight_decay'})


def get_stgnn_grid_space(algorithm: str):
    """Grid search spaces for all STGNN models (source of truth for --grid runs)."""
    smoke_epochs = os.environ.get("TREND_SMOKE_EPOCHS", "").strip()
    epoch_grid = [int(smoke_epochs)] if smoke_epochs else [50]
    if algorithm == 'astgcn':
        return {
            'K': [2, 3],
            'num_of_chev_filters': [128, 256],
            'num_of_time_filters': [128, 256],
            'time_conv_strides': [1, 2],
            'end_channels': [128, 256],
            'dropout': [0.1, 0.2],
            'learning_rate': [1e-3, 1e-4],
            'weight_decay': [0.0, 1e-4],
            'batch_size': [128],
            'n_epochs': epoch_grid,
        }
    if algorithm == 'tcgpn':
        return {
            'input_embedding_temporal_hidden_dim': [64, 96],
            'input_embedding_temporal_out_dim': [64, 96],
            'gat_output_dim': [64, 96],
            'num_head': [2, 4],
            'transformer_encoder_hidden_dim': [64, 128],
            'transformer_encoder_output_dim': [64, 128],
            'transformer_encoder_head_num': [2, 4],
            'transformer_decoder_hidden_dim': [64, 128],
            'transformer_decoder_output_dim': [64, 128],
            'transformer_decoder_head_num': [2, 4],
            'dropout': [0.1, 0.2],
            'learning_rate': [1e-2, 1e-3],
            'weight_decay': [0.0, 1e-4],
            'batch_size': [128],
            'n_epochs': epoch_grid,
        }
    if algorithm == 'stgat':
        return {
            # Spatial-temporal capacity (trend slopes need depth + temporal context).
            'hidden_channels': [64, 128],
            'out_channels': [64, 128],
            'heads': [2, 4],
            'num_layers': [2, 3],
            'kernel_size': [2, 3],
            'dropout': [0.1, 0.2],
            # Learned graph + optional correlation prior blend.
            'adaptive_weight': [1.0],
            'graph_top_k': [8, 12],
            'industry_alpha': [0.0],
            'learning_rate': [3e-4, 1e-3],
            'weight_decay': [1e-5],
            'batch_size': [128],
            'n_epochs': epoch_grid,
        }
    if algorithm == 'dygraphformer':
        return {
            # DSW + hierarchical encoder; seg_len must divide window_size (21 -> 3 or 7).
            'embed_dim': [64, 96, 128],
            'num_layers': [2, 3],
            'num_heads': [4, 8],
            'seg_len': [3, 7],
            'num_subgraphs': [2, 4],
            'dropout': [0.05, 0.15],
            'learning_rate': [5e-4, 1e-3],
            'weight_decay': [1e-5],
            'batch_size': [128],
            'n_epochs': epoch_grid,
        }
    if algorithm == 'gwn':
        return {
            'residual_channels': [64, 128, 256],
            'dilation_channels': [64, 128],
            'skip_channels': [32, 64],
            'end_channels': [64, 128, 256],
            'kernel_size': [1, 2],
            'blocks': [1, 2],
            'layers': [1, 2],
            'dropout': [0.1],
            'learning_rate': [1e-2],
            'weight_decay': [1e-3],
            'batch_size': [500],
            'n_epochs': epoch_grid,
        }
    if algorithm == 'magnet':
        return {
            # Backbone capacity (MAGE + 2D attention + hypergraphs).
            'dim': [64, 96],
            'num_MAGE': [1, 2],
            'num_experts': [2, 4],
            'num_heads_mha': [2, 4],
            'num_channels': [4, 8],
            'num_heads_CausalMHA': [2, 4],
            'TopK': [16, 32],
            'M1': [32, 64],
            'M2': [16, 32],
            'dropout': [0.1, 0.15],
            'learning_rate': [5e-4, 1e-3],
            'weight_decay': [1e-5],
            'batch_size': [64],
            'n_epochs': epoch_grid,
        }
    raise ValueError(
        f"Unsupported STGNN algorithm for grid search: {algorithm!r}. "
        f"Supported: {', '.join(STGNN_ALGORITHMS)}"
    )


def validate_stgnn_grid_space(algorithm, grid_space, model_params):
    allowed = set(model_params.keys()) | STGNN_RUNTIME_GRID_KEYS
    unknown = [k for k in grid_space if k not in allowed]
    if unknown:
        raise ValueError(
            f"[GRID] {algorithm}: grid_space keys not consumed by model or runtime: {unknown}"
        )


def apply_grid_baseline(model_params, grid_space):
    baseline = {k: grid_space[k][0] for k in grid_space}
    updated = dict(model_params)
    updated.update({k: v for k, v in baseline.items() if k in updated})
    return updated


def apply_grid_trial(model_params, trial):
    trial_model_params = dict(model_params)
    trial_model_params.update({k: v for k, v in trial.items() if k in trial_model_params})
    return trial_model_params


def _load_stgnn_eval_only_run(
    *,
    model_class,
    checkpoint_dir,
    artifact_stem,
    run_tag,
    error_label,
    sample_shape,
    device,
    verbose=True,
):
    """Load a finished refit checkpoint (and walk-forward history if present)."""
    from stgnn.evaluation.stgnn_walkforward import _load_state_dict_to_model

    refit_path = os.path.join(
        checkpoint_dir,
        checkpoint_filename(artifact_stem, run_tag, "refit", error_label),
    )
    if not os.path.isfile(refit_path):
        raise click.ClickException(
            "--eval-only needs a saved refit checkpoint (training already wrote "
            f"this after refit):\n  {refit_path}"
        )
    blob = torch.load(refit_path, map_location="cpu")
    if not isinstance(blob, dict) or "model_state_dict" not in blob:
        raise click.ClickException(f"Checkpoint is missing model_state_dict: {refit_path}")
    refit_meta = blob.get("refit_meta") or {}
    history = []
    best_step = 0
    best_path = os.path.join(
        checkpoint_dir,
        checkpoint_filename(artifact_stem, run_tag, "best", error_label),
    )
    if os.path.isfile(best_path):
        best_blob = torch.load(best_path, map_location="cpu")
        if isinstance(best_blob, dict):
            history = list(best_blob.get("history") or [])
            best_step = int(best_blob.get("best_step") or 0)
    comprehensive_memory_cleanup(aggressive=True)
    model = model_class()
    _load_state_dict_to_model(model, blob["model_state_dict"], sample_shape=sample_shape)
    model = place_module_on_device(model, device)
    model.eval()
    if verbose:
        alloc_mb, reserved_mb = cuda_memory_mb()
        print(f"[STGNN] --eval-only loaded {refit_path}")
        if os.path.isfile(best_path):
            print(f"[STGNN] Walk-forward history from {best_path} (best_step={best_step})")
        print(
            f"  CUDA after load: allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"
        )
    return history, model, best_step, refit_meta


def build_stgnn_model_factory(algorithm, model_params):
    if algorithm not in STGNN_PREDICTORS:
        raise ValueError(f"Unsupported STGNN algorithm: {algorithm}")
    predictor_cls = STGNN_PREDICTORS[algorithm]
    mp = dict(model_params)
    mp.pop("pointrend_fusion", None)
    return lambda mp=mp: predictor_cls(**mp)


def probe_stgnn_grid_model(algorithm, trial_model_params):
    """
    Grid-only structural check: instantiate on CPU and reject invalid combos
    (e.g. DyGraphformer embed_dim not divisible by num_heads) before walk-forward.
    """
    if algorithm not in STGNN_PREDICTORS:
        return False, f"unsupported algorithm: {algorithm}"
    mp = dict(trial_model_params)
    mp.pop("pointrend_fusion", None)
    if str(mp.get('device', 'cpu')).startswith('cuda'):
        mp['device'] = 'cpu'
    if algorithm == 'dygraphformer':
        win = int(mp.get('window_size', mp.get('input_len', 21)))
        seg = int(mp.get('seg_len', 4))
        if seg <= 0:
            return False, f"seg_len {seg} must be >= 1"
        # Shorter batches are left-padded to a multiple of seg_len in the model.
        embed = int(mp.get('embed_dim', 64))
        heads = int(mp.get('num_heads', 4))
        if embed % heads != 0:
            return False, f"embed_dim {embed} must be divisible by num_heads {heads}"
    if algorithm == 'magnet':
        win = int(mp.get('window_size', 21))
        n_nodes = int(mp.get('num_nodes', PANEL_SIZE))
        tokens = max(1, win * n_nodes)
        top_k = int(mp.get('TopK', 32))
        if top_k <= 0 or top_k > tokens:
            return False, f"TopK {top_k} must be in [1, {tokens}]"
        dim = int(mp.get('dim', 64))
        for head_key in ('num_heads_mha', 'num_heads_CausalMHA'):
            heads = int(mp.get(head_key, 4))
            if dim % heads != 0:
                return False, f"dim {dim} must be divisible by {head_key} {heads}"
        m1 = int(mp.get('M1', 64))
        m2 = int(mp.get('M2', 32))
        if m1 <= 0 or m2 <= 0:
            return False, "M1 and M2 (hyperedge counts) must be positive"
    try:
        model = STGNN_PREDICTORS[algorithm](**mp)
        del model
        return True, None
    except (AssertionError, ValueError) as exc:
        return False, str(exc)


def filter_valid_grid_combos(algorithm, combos, keys, model_params):
    """Drop grid combinations that fail structural model init (grid-only)."""
    valid = []
    for values in combos:
        trial = dict(zip(keys, values))
        trial_mp = apply_grid_trial(model_params, trial)
        ok, _ = probe_stgnn_grid_model(algorithm, trial_mp)
        if ok:
            valid.append(values)
    return valid


@click.command()
@click.option('--dataset', default="jse_data", help='Dataset key for STGNN hyperparameters (e.g., jse_data)')
@click.option('--feature', default="trend", help='Feature type: pointdata | trend | pointrend')
@click.option('--algorithm', default="gwn", help='STGNN algorithm (gwn | astgcn | tcgpn | stgat | dygraphformer | magnet)')
@click.option('--nruns', default=1, type=int, help='Number of runs')
@click.option('--verbose/--silent', default=True, help='Print scores and training time per run')
@click.option('--save/--temporary', default=True, help='Save results/plots to disk (no display)')
@click.option('--output', default=None, help='CSV output directory when --save')
@click.option('--segmentation-method', default='bottomup', help='Segmentation method: bottomup | topdown | slidingwindow')
@click.option(
    '--segment-manifest',
    default=DEFAULT_SEGMENT_MANIFEST,
    type=str,
    show_default=True,
    help='Per-ticker segmentation manifest JSON (default: jse_data bottomup manifest)',
)
@click.option('--eng', is_flag=True, default=False, help='Close or PLA lines plus the six causal signals. Default when no mode flag is set.')
@click.option('--raw', is_flag=True, default=False, help='Close only (pointdata) or PLA-line geometry only (trend, pointrend). No signals and no extra CSV columns.')
@click.option('--csv', is_flag=True, default=False, help='Numeric CSV columns only. Trend and pointrend also keep the PLA-line geometry.')
@click.option('--slope-mode', default='signed', type=click.Choice(['signed', 'dir_mag']), help='Slope representation: signed | dir_mag')
@click.option('--window', default=None, type=int, help='Calendar look-back in trading days. Overrides dataset_params.window_size in hyperparameters.json. Omit to use the JSON value.')
@click.option('--horizon', default=1, type=int, help='Number of future trend lines to predict (H >= 1).')
@click.option('--grid/--no-grid', default=False, help='Grid search only: find best config and save JSON (no final training)')
@click.option('--grid-max', default=40, type=int, help='Maximum grid configurations. 0 tries every configuration.')
@click.option('--seed', default=42, type=int, help='Random seed for reproducibility (default: 42).')
@click.option('--deterministic/--non-deterministic', default=True, help='Enable deterministic execution for reproducibility.')
@click.option(
    '--spatial-mode',
    default='full',
    type=click.Choice(['full', 'temporal_only']),
    show_default=True,
    help='Use the full STGNN or disable all cross-node spatial message passing.',
)
@click.option(
    '--eval-only/--train',
    default=False,
    help=(
        "Load the saved refit checkpoint and evaluate the holdout. "
        "Skips walk-forward and refit. Use the same --window/--feature/--algorithm "
        "flags as the finished training run."
    ),
)
def main(dataset, feature, algorithm, nruns, verbose, save, output, segmentation_method, segment_manifest, eng, raw, csv, slope_mode, window, horizon, grid, grid_max, seed, deterministic, spatial_mode, eval_only):
    try:
        feature_mode = resolve_feature_mode_flags(eng, raw, csv)
        feature = normalize_feature(feature)
        spatial_mode = normalize_stgnn_spatial_mode(spatial_mode)
        from preprocessing.calendar_dataset import resolve_window_size
        if window is not None:
            resolve_window_size(window)
        if int(horizon) < 1:
            raise ValueError("--horizon must be an integer >= 1.")
        if int(grid_max) < 0:
            raise ValueError("--grid-max must be >= 0. Use 0 to try every configuration.")
        if int(nruns) < 1:
            raise ValueError("--nruns must be >= 1.")
        if grid and int(nruns) != 1:
            raise ValueError("--grid evaluates each configuration once; use --nruns 1.")
        if eval_only and grid:
            raise ValueError("--eval-only cannot be combined with --grid.")
        if str(algorithm).lower() not in (
            "gwn", "astgcn", "tcgpn", "stgat", "dygraphformer", "magnet",
        ):
            raise ValueError(
                "--algorithm must be one of gwn, astgcn, tcgpn, stgat, dygraphformer, magnet."
            )
        known = list(load_hyperparameters(algorithm).get("dataset_params", {}))
        if dataset not in known:
            raise ValueError(f"Unknown --dataset '{dataset}'. Available: {', '.join(known)}")
        from preprocessing.segment_calibration import align_manifest_with_method
        segment_manifest = align_manifest_with_method(
            dataset, segmentation_method, segment_manifest, DEFAULT_SEGMENT_MANIFEST,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc))
    artifact_algorithm = stgnn_algorithm_label(algorithm, spatial_mode)
    # STGAT (PyG GATConv + torch_scatter) has no deterministic scatter_add on CUDA in torch 1.9.x.
    strict_det = deterministic and algorithm != "stgat"
    if deterministic and not strict_det and verbose:
        print(
            "[SEED] STGAT uses torch_scatter CUDA ops without deterministic kernels; "
            "seeds and cudnn deterministic mode are still applied, but "
            "torch.use_deterministic_algorithms is disabled for this run."
        )
    seed_everything(
        seed,
        deterministic=deterministic,
        strict_torch_deterministic=strict_det,
        verbose=verbose,
    )
    start_time = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    manifest = load_segment_manifest(segment_manifest)
    manifest_name = manifest.get("manifest_name") or manifest_label(segment_manifest)
    error_label = stgnn_manifest_error_label(manifest, segment_manifest)
    study_panel = panel_tickers()
    print(
        f"[STGNN] Segment manifest: {manifest_name} | "
        f"study_panel={len(study_panel)} | excluded={list(STUDY_PANEL_EXCLUDED)}"
    )
    print(f"[STGNN] Spatial mode: {spatial_mode}")
    seed_label = str(seed) if seed is not None else "none"
    config = load_hyperparameters(algorithm)

    # Merge params. Grid search uses grid_space in this file, not hyperparameters.json
    # model/training sections. Non-grid runs are unchanged and still load JSON defaults.
    params = {}
    available_datasets = list(config.get('dataset_params', {}))
    if dataset not in available_datasets:
        raise click.ClickException(
            f"Unknown --dataset '{dataset}'. Available: {', '.join(available_datasets)}"
        )
    walkforward_params = config.get('walkforward_params')
    required_walkforward = {
        'train_percent', 'val_percent', 'slope_weight', 'duration_weight',
        'huber_delta_slope_deg', 'early_stopping_patience', 'min_delta',
    }
    if not isinstance(walkforward_params, dict):
        raise click.ClickException(
            f"Missing walkforward_params for STGNN algorithm '{algorithm}' in hyperparameters.json."
        )
    missing_walkforward = sorted(required_walkforward - set(walkforward_params))
    if missing_walkforward:
        raise click.ClickException(
            f"Missing STGNN walk-forward setting(s) for '{algorithm}': "
            f"{', '.join(missing_walkforward)}"
        )
    dataset_cfg = config['dataset_params'][dataset]
    params.update(dataset_cfg)
    params.update(walkforward_params)
    if not grid:
        # Architecture stays in model_params. Optimizer and epoch settings stay in
        # training_params. If a key appears in both, the model block wins.
        params.update(config.get('training_params', {}))
        params.update(config.get('model_params', {}))
    params['feature_type'] = feature

    feature = normalize_feature(feature)
    win, train_percent, val_percent = apply_json_window_and_split(
        params, window, dataset_window=dataset_cfg.get('window_size'),
    )
    horizon = int(horizon)
    params['horizon'] = horizon
    print(f"[STGNN] Input look-back window: {win} trading days")
    print(
        f"[STGNN] Walk-forward split from hyperparameters.json: "
        f"train_percent={train_percent:g} val_percent={val_percent:g}"
    )
    params['feature_type'] = feature
    smoke_epochs = os.environ.get("TREND_SMOKE_EPOCHS", "").strip()
    if smoke_epochs:
        params['n_epochs'] = int(smoke_epochs)
        params['early_stopping_patience'] = 1
        print(f"[SMOKE] n_epochs={params['n_epochs']} early_stopping_patience=1")
    print(
        "[STGNN] Dual-head loss weights (hyperparameters.json): "
        f"slope={params['slope_weight']} | duration={params['duration_weight']} | "
        f"Huber delta={params.get('huber_delta_slope_deg', 10)} degrees"
    )
    artifact_stem = experiment_stem(
        dataset, feature, segmentation_method, error_label, artifact_algorithm,
        slope_mode, feature_mode, win, horizon, nruns, seed_label,
    )
    checkpoints_dir = stgnn_checkpoint_dir(slope_mode, artifact_algorithm, feature)
    os.makedirs(checkpoints_dir, exist_ok=True)
    if eval_only:
        print(
            "[STGNN] --eval-only: skip walk-forward and refit; "
            f"load {checkpoints_dir} and score the holdout"
        )

    try:
        params['device'] = resolve_training_device(
            deterministic=deterministic, verbose=verbose,
        )
    except RuntimeError as exc:
        raise click.ClickException(str(exc))

    # Load or preprocess data
    import pickle
    processed_data_dir = stgnn_processed_dir(feature)
    makedirs(processed_data_dir, exist_ok=True)
    exact_candidate = find_stgnn_processed_pickle(
        feature, segmentation_method, error_label, slope_mode, feature_mode, win, horizon,
    )

    X, Y = None, None
    preprocess_extras = None
    tickers_for_labels = None
    normalization_info = {'input_feature_dim': 0}
    if exact_candidate and os.path.exists(exact_candidate):
        print(f"Loading preprocessed data from {exact_candidate}")
        with open(exact_candidate, 'rb') as f:
            processed = pickle.load(f)
            X = processed['X']
            Y = processed['Y']
            preprocess_extras = processed.get('extras', None)
            meta = processed.get('metadata', {})
            if meta.get('slope_mode', 'signed') != slope_mode:
                print(f"Processed slope_mode={meta.get('slope_mode')} != {slope_mode}; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if meta_feature_mode(meta) != feature_mode:
                print(f"Processed feature_mode mismatch; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if int(meta.get('horizon', 1)) != int(horizon):
                print(f"Processed horizon={meta.get('horizon')} != {horizon}; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if int(meta.get('window_size', win)) != int(win):
                print(f"Processed window_size={meta.get('window_size')} != {win}; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if meta.get('feature_type') and meta.get('feature_type') != feature:
                print(f"Processed feature_type={meta.get('feature_type')} != {feature}; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if X is not None and (
                not epsilon_cache_is_current(meta, preprocess_extras)
                or not isinstance(preprocess_extras, dict)
                or preprocess_extras.get("listed_count") is None
            ):
                print("Processed data used a different epsilon fit slice or is missing listed-stock counts; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if X is not None and int(meta.get("causal_fill_version", 0)) != CAUSAL_FILL_VERSION:
                print("Processed data predates causal-only missing-value filling; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if X is not None and (
                int(meta.get("target_rebuild_version", 0)) != TARGET_REBUILD_VERSION
                or not isinstance(preprocess_extras.get("target_context"), dict)
            ):
                print("Processed data cannot rebuild fold-local PLA targets; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            if feature in ("trend", "pointrend") and X is not None:
                axis = None
                if isinstance(preprocess_extras, dict):
                    axis = preprocess_extras.get("time_axis")
                axis = axis or meta.get("time_axis")
                if axis != "trend_lines":
                    print("Processed trend axis is not the per-sample line count; reprocessing...")
                    X, Y, preprocess_extras = None, None, None
            if meta.get('alignment') != 'calendar_anchor' and meta.get('engineered_anchor') != 'segment_end_x1':
                print(
                    f"Processed engineered_anchor={meta.get('engineered_anchor')!r} "
                    "!= segment_end_x1; reprocessing..."
                )
                X, Y, preprocess_extras = None, None, None
            if not manifest_labels_match(meta.get('segment_manifest'), segment_manifest):
                print("Processed segment_manifest mismatch; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            elif meta.get('alignment') != 'calendar_anchor':
                print("Processed data is not calendar-anchored; reprocessing...")
                X, Y, preprocess_extras = None, None, None
            tickers_for_labels = meta.get('tickers', None)
            normalization_info = meta.get('normalization_info', normalization_info) or normalization_info
            expected_panel = panel_tickers()
            cached_tickers = list(tickers_for_labels) if tickers_for_labels is not None else []
            if X is not None and (
                int(X.shape[1]) != PANEL_SIZE or cached_tickers != expected_panel
            ):
                print(
                    f"Processed panel ({len(cached_tickers)} node(s)) is not the "
                    f"{PANEL_SIZE}-ticker study panel; reprocessing..."
                )
                X, Y, preprocess_extras = None, None, None
            # If older processed data lacks ticker metadata, or used generic 'Node i' names, force reprocessing
            try:
                def _looks_like_generic(nodes):
                    try:
                        import re
                        return all(isinstance(n, str) and re.match(r'^Node\s+\d+$', n) for n in nodes)
                    except Exception:
                        return False
                if (tickers_for_labels is None) or (isinstance(tickers_for_labels, (list, tuple)) and (len(tickers_for_labels) == 0 or _looks_like_generic(tickers_for_labels))):
                    print("Processed data missing ticker labels; reprocessing to attach actual ticker names...")
                    X, Y, preprocess_extras = None, None, None
            except Exception:
                pass

    if X is None or Y is None:
        # Raw data
        raw_data_filename = params.get('raw_data_filename', 'datasets/jse_data.csv')
        raw_data, _ = load_multi_stock_features_csv(raw_data_filename, date_col='Date', ticker_col='Ticker')
        # Preprocess
        X, Y, preprocess_extras = to_stgnn_supervise(
            raw_data=raw_data,
            feature_type=feature,
            window_size=params['window_size'],
            save_dir=processed_data_dir,
            segmentation_method=segmentation_method,
            feature_mode=feature_mode,
            slope_mode=slope_mode,
            horizon=horizon,
            segment_manifest=segment_manifest,
            train_percent=params['train_percent'],
            val_percent=params['val_percent'],
        )
        exact_candidate = find_stgnn_processed_pickle(
            feature, segmentation_method, error_label, slope_mode, feature_mode, win, horizon,
        )
        # Reload to get metadata tickers
        if exact_candidate and os.path.exists(exact_candidate):
            try:
                with open(exact_candidate, 'rb') as f:
                    obj = pickle.load(f)
                    tickers_for_labels = obj.get('metadata', {}).get('tickers', None)
                    if preprocess_extras is None:
                        preprocess_extras = obj.get('extras', None)
                    normalization_info = obj.get('metadata', {}).get('normalization_info', normalization_info) or normalization_info
            except Exception:
                tickers_for_labels = None

    # Development is every anchor before the calendar holdout. The holdout is
    # the latest 20% of dates, not the last 20% of remaining samples.
    n_samples = len(X)
    if (
        isinstance(preprocess_extras, dict)
        and preprocess_extras.get("holdout_start_idx") is not None
        and preprocess_extras.get("anchor_idx") is not None
    ):
        from preprocessing.calendar_dataset import development_sample_count
        trainval_size = development_sample_count(
            preprocess_extras["anchor_idx"], preprocess_extras["holdout_start_idx"],
        )
        print(
            f"[CALENDAR] Development anchors before date index "
            f"{int(preprocess_extras['holdout_start_idx'])}: {trainval_size}/{n_samples}"
        )
    else:
        test_size = int(0.20 * n_samples)
        trainval_size = n_samples - test_size
    X_trainval = X[:trainval_size]
    Y_trainval = Y[:trainval_size]
    X_test = X[trainval_size:]
    Y_test = Y[trainval_size:]

    def _development_rows(name):
        if preprocess_extras is None:
            return None
        arr = preprocess_extras.get(name)
        if arr is None:
            return None
        return arr[:trainval_size]

    calendar_anchor_idx = _development_rows("anchor_idx")
    calendar_target_end = _development_rows("target_end_idx")
    calendar_target_mask = _development_rows("target_mask")
    calendar_listed_count = _development_rows("listed_count")
    calendar_target_context = (
        preprocess_extras.get("target_context")
        if isinstance(preprocess_extras, dict)
        else None
    )
    if calendar_target_context is not None:
        calendar_target_context = dict(calendar_target_context)
        calendar_target_context["slope_mode"] = slope_mode
    use_line_axis = (
        isinstance(preprocess_extras, dict)
        and preprocess_extras.get("time_axis") == "trend_lines"
    )
    calendar_line_count = _development_rows("line_count") if use_line_axis else None
    test_line_count = None
    if use_line_axis:
        test_line_count = np.asarray(preprocess_extras["line_count"][trainval_size:])
    test_label_good = None
    if calendar_anchor_idx is not None:
        from preprocessing.calendar_dataset import holdout_row_keep
        listed_te = None
        if preprocess_extras.get("listed_count") is not None:
            listed_te = preprocess_extras["listed_count"][trainval_size:]
        keep_te, good_te, embargo_te = holdout_row_keep(
            preprocess_extras["anchor_idx"][trainval_size:],
            preprocess_extras["target_end_idx"][trainval_size:],
            preprocess_extras["target_mask"][trainval_size:],
            Y_trainval,
            calendar_target_end,
            calendar_target_mask,
            int(preprocess_extras["holdout_start_idx"]),
            int(len(preprocess_extras["calendar_dates"]) - 1),
            32,
            listed_count=listed_te,
        )
        print(
            f"[CALENDAR] Holdout embargo D={embargo_te} | "
            f"kept {int(np.sum(keep_te))}/{len(keep_te)} test dates "
            f"(every listed stock must have a finished label)"
        )
        X_test = X_test[keep_te]
        Y_test = Y_test[keep_te]
        test_label_good = good_te[keep_te]
        if test_line_count is not None:
            test_line_count = test_line_count[keep_te]
    if slope_mode == "dir_mag":
        from preprocessing.calendar_dataset import signed_targets_to_dir_mag
        Y_trainval = signed_targets_to_dir_mag(Y_trainval)
        Y_test = signed_targets_to_dir_mag(Y_test)
        print("[CALENDAR] Slope mode dir_mag: targets are direction, magnitude, and duration")
    if preprocess_extras is not None:
        normalization_info = preprocess_extras.get('normalization_info', normalization_info) or normalization_info
    # Cached inputs are raw. Every channel is z-scored on each stage's own training slice.
    norm_feature_dim = int(normalization_info.get('input_feature_dim', 0) or 0) or int(X.shape[3])
    normalization_info = {'input_feature_dim': norm_feature_dim}
    stored_input_dim = int(X.shape[3])
    stored_seq_len = int(X.shape[2])
    input_dim = stored_input_dim
    params['num_nodes'] = X.shape[1]
    print(
        f"[STGNN] Look-back W={win} trading days | "
        f"tensor time axis={stored_seq_len} "
        f"({'calendar days' if feature == 'pointdata' else 'PLA lines'})"
    )
    output_dim = 2 if slope_mode == 'signed' else 4

    if algorithm == 'gwn':
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            dropout=params.get('dropout', 0.0),
            gcn_bool=params.get('gcn_bool', True),
            adapt_adj=params.get('adapt_adj', True),
            residual_channels=params.get('residual_channels', 64),
            dilation_channels=params.get('dilation_channels', 64),
            skip_channels=params.get('skip_channels', 64),
            end_channels=params.get('end_channels', 128),
            kernel_size=params.get('kernel_size', 2),
            blocks=params.get('blocks', 2),
            layers=params.get('layers', 2),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 256),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            spatial_mode=spatial_mode,
        )
    elif algorithm == 'astgcn':
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            dropout=params.get('dropout', 0.0),
            end_channels=params.get('end_channels', 128),
            K=params.get('K', 3),
            num_of_chev_filters=params.get('num_of_chev_filters', 64),
            num_of_time_filters=params.get('num_of_time_filters', 64),
            time_conv_strides=params.get('time_conv_strides', 1),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 256),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            spatial_mode=spatial_mode,
        )
    elif algorithm == 'tcgpn':
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            dropout=params.get('dropout', 0.0),
            end_channels=params.get('end_channels', 128),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 256),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            time_step=stored_seq_len,
            input_embedding_temporal_hidden_dim=params.get('input_embedding_temporal_hidden_dim', 64),
            input_embedding_temporal_out_dim=params.get('input_embedding_temporal_out_dim', 64),
            gat_output_dim=params.get('gat_output_dim', 64),
            num_head=params.get('num_head', 4),
            transformer_encoder_hidden_dim=params.get('transformer_encoder_hidden_dim', 64),
            transformer_encoder_output_dim=params.get('transformer_encoder_output_dim', 64),
            transformer_encoder_head_num=params.get('transformer_encoder_head_num', 4),
            transformer_encoder_use_mask=params.get('transformer_encoder_use_mask', False),
            transformer_decoder_hidden_dim=params.get('transformer_decoder_hidden_dim', 64),
            transformer_decoder_output_dim=params.get('transformer_decoder_output_dim', 64),
            transformer_decoder_head_num=params.get('transformer_decoder_head_num', 4),
            transformer_decoder_use_mask=params.get('transformer_decoder_use_mask', False),
            gen_graph_hidden_dim=params.get('gen_graph_hidden_dim', 64),
            output_hidden_dim=params.get('output_hidden_dim', 64),
            spatial_mode=spatial_mode,
        )
    elif algorithm == 'stgat':
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            window_size=stored_seq_len,
            hidden_channels=params.get('hidden_channels', 128),
            out_channels=params.get('out_channels', 128),
            heads=params.get('heads', 3),
            num_layers=params.get('num_layers', 2),
            kernel_size=params.get('kernel_size', 3),
            dropout=params.get('dropout', 0.5),
            industry_alpha=params.get('industry_alpha', 0.0),
            adapt_adj=params.get('adapt_adj', True),
            adaptive_weight=params.get('adaptive_weight', 1.0),
            graph_top_k=params.get('graph_top_k', 10),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 256),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            spatial_mode=spatial_mode,
        )
    elif algorithm == 'dygraphformer':
        seg_len = int(params.get('seg_len', 4))
        dy_len = int(stored_seq_len)
        if seg_len > 0 and dy_len % seg_len != 0:
            dy_len = dy_len + (seg_len - dy_len % seg_len) % seg_len
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            input_len=dy_len,
            embed_dim=params.get('embed_dim', 64),
            num_layers=params.get('num_layers', 3),
            num_heads=params.get('num_heads', 4),
            seg_len=params.get('seg_len', 4),
            num_subgraphs=params.get('num_subgraphs', 4),
            dropout=params.get('dropout', 0.1),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 256),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            spatial_mode=spatial_mode,
        )
    elif algorithm == 'magnet':
        model_params = dict(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=params['num_nodes'],
            horizon=horizon,
            window_size=stored_seq_len,
            dim=params.get('dim', 64),
            num_MAGE=params.get('num_MAGE', 2),
            num_experts=params.get('num_experts', 4),
            num_heads_mha=params.get('num_heads_mha', 4),
            num_F2DAttn=params.get('num_F2DAttn', 1),
            num_channels=params.get('num_channels', 8),
            num_heads_CausalMHA=params.get('num_heads_CausalMHA', 4),
            num_TCH=params.get('num_TCH', 1),
            TopK=params.get('TopK', 32),
            M1=params.get('M1', 64),
            num_S2DAttn=params.get('num_S2DAttn', 1),
            num_GPH=params.get('num_GPH', 1),
            M2=params.get('M2', 32),
            dropout=params.get('dropout', 0.1),
            learning_rate=params.get('learning_rate', 1e-3),
            device=params['device'],
            batch_size=params.get('batch_size', 128),
            n_epochs=params.get('n_epochs', 50),
            slope_mode=slope_mode,
            spatial_mode=spatial_mode,
        )
    else:
        raise ValueError(f"Unsupported STGNN algorithm: {algorithm}")

    print("\nFeature Configuration:")
    print(f"  Feature type: {feature}")
    print(f"  Look-back window (trading days): {win}")
    print(f"  Sequence length (time axis): {stored_seq_len}")
    print(f"  Stored channels: {stored_input_dim}")
    print(f"  Predictor input dimension: {input_dim}")
    print(f"  Num nodes: {params['num_nodes']}")
    print(f"  Data shape: X={X.shape}, Y={Y.shape}")

    # Grid search
    keys = None
    combos = None
    if grid:
        from itertools import product
        grid_space = get_stgnn_grid_space(algorithm)
        validate_stgnn_grid_space(algorithm, grid_space, model_params)
        model_params = apply_grid_baseline(model_params, grid_space)
        print("[GRID] Using grid_space from stgnn_main.py (hyperparameters.json model/training params ignored)", flush=True)
        print(
            f"[GRID] STGNN | algorithm={algorithm} | spatial_mode={spatial_mode} | "
            f"feature={feature} | slope={slope_mode} | window={win} | horizon={horizon}",
            flush=True,
        )
        print("[GRID] Search space:", flush=True)
        for k, vals in grid_space.items():
            print(f"  {k}: {vals}", flush=True)

        keys = list(grid_space.keys())
        combos = list(product(*[grid_space[k] for k in keys]))
        total_generated = len(combos)
        combos = filter_valid_grid_combos(algorithm, combos, keys, model_params)
        if len(combos) < total_generated:
            print(
                f"[GRID] Filtered to {len(combos)} structurally valid configuration(s) "
                f"(removed {total_generated - len(combos)} invalid combo(s))"
            )
        if not combos:
            raise click.ClickException(
                f"[GRID] No valid configurations for {algorithm}. "
                "Adjust grid_space (e.g. DyGraphformer requires embed_dim % num_heads == 0)."
            )
        valid_count = len(combos)
        if grid_max is not None and grid_max > 0 and len(combos) > grid_max:
            # Randomly sample unique configurations for fair coverage of large search spaces.
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(combos), size=grid_max, replace=False)
            combos = [combos[i] for i in indices]
        print(
            f"[GRID] Running {len(combos)} of {valid_count} valid configurations "
            f"({total_generated} generated) for {algorithm} | {feature} | "
            f"spatial_mode={spatial_mode} (grid_max={grid_max}, seed={seed})",
            flush=True,
        )
        for preview_idx, preview_values in enumerate(combos, 1):
            preview = dict(zip(keys, preview_values))
            print(f"  [{preview_idx}/{len(combos)}] {format_grid_trial(preview)}", flush=True)
        print("=" * 80, flush=True)

    print("\nModel parameters for initialization:")
    for k, v in model_params.items():
        print(f"  {k}: {v}")

    checkpoint_dir = checkpoints_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    def evaluate_config_and_score(build_model_class, tmp_params, trial_tag="grid"):
        """Grid-only walk-forward scorer. Does not alter training math; cleanup is grid-scoped."""
        seed_everything(
            seed,
            deterministic=deterministic,
            strict_torch_deterministic=strict_det,
            verbose=False,
        )
        history, _, _ = walk_forward_dual_output_validation(
            build_model_class,
            X_trainval,
            Y_trainval,
            train_percent=params['train_percent'],
            val_percent=params['val_percent'],
            batch_size=tmp_params.get('batch_size', params.get('batch_size', 256)),
            max_iters=None,
            save_path=(checkpoint_dir if save else None),
            device=params['device'],
            n_epochs=tmp_params.get('n_epochs', params.get('n_epochs', 50)),
            learning_rate=tmp_params.get('learning_rate', params.get('learning_rate', 1e-3)),
            slope_weight=params['slope_weight'],
            duration_weight=params['duration_weight'],
            huber_delta_slope_deg=params.get('huber_delta_slope_deg', 10),
            early_stopping_patience=params['early_stopping_patience'],
            min_delta=params['min_delta'],
            verbose=verbose,
            save_plots=False,
            weight_decay=tmp_params.get('weight_decay', params.get('weight_decay', 0.0)),
            plots_save_path=stgnn_train_val_plot_dir(slope_mode, artifact_algorithm, feature),
            normalization_info=normalization_info,
            error_label=error_label,
            seed=seed,
            run_tag=trial_tag,
            artifact_stem=artifact_stem,
            anchor_idx=calendar_anchor_idx,
            target_end_idx=calendar_target_end,
            target_mask=calendar_target_mask,
            coverage_min=32,
            line_count=calendar_line_count,
            listed_count=calendar_listed_count,
            target_context=calendar_target_context,
        )
        if len(history) == 0:
            return float('inf'), history
        avg_best = float(np.mean([h.get('best_val_loss', np.inf) for h in history]))
        return avg_best, history

    best_score = float('inf')
    best_combo = None

    if grid:
        # STGAT uses PyG scatter ops; isolate each trial so one CUDA fault cannot
        # poison the remaining grid run. Non-grid training stays in-process.
        grid_use_subprocess = (
            algorithm == 'stgat'
            and str(params.get('device', 'cpu')).startswith('cuda')
            and torch.cuda.is_available()
        )
        if grid_use_subprocess:
            print("[GRID] STGAT: running each trial in an isolated subprocess (fresh CUDA context).")
        grid_walkforward_base = {
            'algorithm': algorithm,
            'X_trainval': X_trainval,
            'Y_trainval': Y_trainval,
            'train_percent': params['train_percent'],
            'val_percent': params['val_percent'],
            'checkpoint_dir': checkpoint_dir if save else None,
            'device': params['device'],
            'batch_size': params.get('batch_size', 256),
            'n_epochs': params.get('n_epochs', 50),
            'learning_rate': params.get('learning_rate', 1e-3),
            'weight_decay': params.get('weight_decay', 0.0),
            'slope_weight': params['slope_weight'],
            'duration_weight': params['duration_weight'],
            'huber_delta_slope_deg': params.get('huber_delta_slope_deg', 10),
            'early_stopping_patience': params['early_stopping_patience'],
            'min_delta': params['min_delta'],
            'plots_save_path': stgnn_train_val_plot_dir(slope_mode, artifact_algorithm, feature),
            'normalization_info': normalization_info,
            'error_label': error_label,
            'seed': seed,
            'deterministic': deterministic,
            'strict_deterministic': strict_det,
            'artifact_stem': artifact_stem,
            'anchor_idx': calendar_anchor_idx,
            'target_end_idx': calendar_target_end,
            'target_mask': calendar_target_mask,
            'listed_count': calendar_listed_count,
            'line_count': calendar_line_count,
            'target_context': calendar_target_context,
            'verbose': verbose,
        }
        oom_skip_count = 0
        invalid_skip_count = 0
        for idx, values in enumerate(combos, 1):
            trial = dict(zip(keys, values))
            print("\n" + "-" * 80, flush=True)
            print(
                f"[GRID] START {idx}/{len(combos)} | {algorithm} | {feature} | spatial_mode={spatial_mode}",
                flush=True,
            )
            print(f"[GRID]   {format_grid_trial(trial)}", flush=True)
            trial_model_params = apply_grid_trial(model_params, trial)
            ok, invalid_reason = probe_stgnn_grid_model(algorithm, trial_model_params)
            if not ok:
                invalid_skip_count += 1
                score = float('inf')
                print(
                    f"[GRID] SKIP {idx}/{len(combos)} | {algorithm} | {feature} | "
                    f"invalid config | {invalid_reason}",
                    flush=True,
                )
                continue
            build_cls = build_stgnn_model_factory(algorithm, trial_model_params)
            oom_skipped = False
            trial_started = time.perf_counter()
            try:
                if grid_use_subprocess:
                    print(
                        f"[GRID] {algorithm} config {idx}/{len(combos)} is running in a fresh subprocess",
                        flush=True,
                    )
                    payload = dict(grid_walkforward_base)
                    payload['model_params'] = trial_model_params
                    payload['trial_params'] = trial
                    payload['run_tag'] = f"grid{idx}"
                    score, trial_exc = spawn_grid_walkforward_trial(payload)
                    if trial_exc is not None:
                        raise trial_exc
                    trial_steps = "subprocess"
                else:
                    score, trial_history = evaluate_config_and_score(build_cls, trial, trial_tag=f"grid{idx}")
                    trial_steps = len(trial_history)
            except Exception as exc:
                if not is_cuda_recoverable_error(exc):
                    raise
                oom_skipped = True
                oom_skip_count += 1
                err_kind = "OOM" if is_cuda_oom_error(exc) else "CUDA error"
                alloc_mb, reserved_mb = get_gpu_memory_usage()
                print(
                    f"[GRID] SKIP {idx}/{len(combos)} | {algorithm} | {feature} | {err_kind} | "
                    f"GPU alloc={alloc_mb:.0f}MB reserved={reserved_mb:.0f}MB | "
                    f"batch_size={trial.get('batch_size')} | {exc}",
                    flush=True,
                )
                score = float('inf')
                trial_steps = 0
            finally:
                build_cls = None
                comprehensive_memory_cleanup(aggressive=oom_skipped)
            elapsed_min = (time.perf_counter() - trial_started) / 60.0
            is_best = score < best_score
            best_note = "NEW BEST" if is_best else f"best so far={best_score:.6f}"
            print(
                f"[GRID] DONE {idx}/{len(combos)} | {algorithm} | {feature} | spatial_mode={spatial_mode} | "
                f"avg best val stop={float(score):.6f} | walk-forward steps={trial_steps} | "
                f"elapsed={elapsed_min:.1f} min | {best_note}",
                flush=True,
            )
            if is_best:
                best_score = score
                best_combo = trial
                model_params = trial_model_params

        comprehensive_memory_cleanup(aggressive=True)
        if invalid_skip_count:
            print(f"[GRID] Skipped {invalid_skip_count}/{len(combos)} trial(s) due to invalid configs.")
        if oom_skip_count:
            print(f"[GRID] Skipped {oom_skip_count}/{len(combos)} trial(s) due to CUDA OOM/errors.")

        if best_combo is not None:
            print(f"\n[GRID] Selected best configuration (avg best val stop {best_score:.6f}):")
            try:
                print(json.dumps(best_combo, indent=2))
            except Exception:
                print(best_combo)
            out_path = stgnn_grid_config_path(artifact_algorithm, feature, slope_mode=slope_mode)
            best_save = {
                "pipeline": "stgnn",
                "algorithm": algorithm,
                "artifact_algorithm": artifact_algorithm,
                "spatial_mode": spatial_mode,
                "feature": feature,
                "feature_mode": feature_mode,
                "dataset": dataset,
                "segmentation_method": segmentation_method,
                "segment_manifest": manifest_name,
                "s_common": int(manifest["s_common"]),
                "slope_mode": slope_mode,
                "window_size": int(win),
                "horizon": int(horizon),
                "seed": int(seed),
                "num_nodes": int(params.get("num_nodes", X.shape[1])),
                "tickers": list(tickers_for_labels) if tickers_for_labels else [],
                "selected_on": start_time,
                "best_combo": best_combo,
                "model_params": {**model_params, **best_combo},
                "best_avg_val_loss": float(best_score),
                "grid_trials": int(len(combos)),
            }
            try:
                save_grid_config(out_path, best_save)
                print(f"[GRID] Saved config to {out_path} (no final training in --grid mode).")
            except Exception as e:
                print(f"[GRID] Warning: Failed to save grid config: {e}")
                out_path = None
        else:
            print("[GRID] No valid configuration found.")
            out_path = None

        print("\n" + "=" * 80)
        print("STGNN GRID SEARCH COMPLETE")
        if out_path:
            print(f"  Config: {out_path}")
        print(
            "Grid configs are selection reports. Copy the chosen best_combo into "
            "hyperparameters.json before a non-grid training run."
        )
        print("=" * 80)
        comprehensive_memory_cleanup(aggressive=True)
        return

    # Walk-forward training with multi-run averaging
    checkpoint_dir = checkpoints_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    total_time = 0.0
    histories = []
    train_stats_runs = []
    val_stats_runs = []
    per_ticker_run_metrics = {}
    last_history = []
    last_best_model = None
    last_best_step = None
    y_pred_last = None
    y_true_last = None
    # dir_mag artifacts (last run)
    last_dir_logits = None
    last_dir_true_idx = None
    last_mag_true = None
    last_dur_true = None
    last_mag_pred = None
    last_dur_pred = None

    for run_idx in range(nruns):
        run_tag = f"run{run_idx+1}"
        wf_seed = None if seed is None else int(seed) + int(run_idx)
        if wf_seed is not None:
            seed_everything(
                wf_seed,
                deterministic=deterministic,
                strict_torch_deterministic=strict_det,
                verbose=False,
            )
        if algorithm not in STGNN_PREDICTORS:
            raise ValueError(f"Unsupported STGNN algorithm: {algorithm}")
        model_class = build_stgnn_model_factory(algorithm, model_params)
        start_t = time.time()
        if eval_only:
            history, best_model, best_step, refit_meta = _load_stgnn_eval_only_run(
                model_class=model_class,
                checkpoint_dir=checkpoint_dir,
                artifact_stem=artifact_stem,
                run_tag=run_tag,
                error_label=error_label,
                sample_shape=tuple(int(s) for s in X_trainval.shape[1:4]),
                device=params['device'],
                verbose=verbose,
            )
            wf_best_model = None
        else:
            history, wf_best_model, best_step = walk_forward_dual_output_validation(
                model_class,
                X_trainval,
                Y_trainval,
                train_percent=params['train_percent'],
                val_percent=params['val_percent'],
                batch_size=params['batch_size'],
                max_iters=None,
                save_path=(checkpoint_dir if save else None),
                device=params['device'],
                n_epochs=params['n_epochs'],
                learning_rate=params['learning_rate'],
                slope_weight=params['slope_weight'],
                duration_weight=params['duration_weight'],
                huber_delta_slope_deg=params.get('huber_delta_slope_deg', 10),
                early_stopping_patience=params['early_stopping_patience'],
                min_delta=params['min_delta'],
                verbose=verbose,
                save_plots=(save and run_idx == nruns - 1),
                weight_decay=params.get('weight_decay', 0.0),
                plots_save_path=stgnn_train_val_plot_dir(slope_mode, artifact_algorithm, feature),
                normalization_info=normalization_info,
                error_label=error_label,
                seed=wf_seed,
                run_tag=run_tag,
                artifact_stem=artifact_stem,
                anchor_idx=calendar_anchor_idx,
                target_end_idx=calendar_target_end,
                target_mask=calendar_target_mask,
                coverage_min=32,
                line_count=calendar_line_count,
                listed_count=calendar_listed_count,
                target_context=calendar_target_context,
            )
            refit_seed = None if seed is None else int(seed) + int(run_idx) + 1000
            if wf_best_model is not None:
                init_state = _state_dict_cpu(wf_best_model)
                del wf_best_model
                wf_best_model = None
            else:
                init_state = None
            comprehensive_memory_cleanup(aggressive=True)
            best_model, refit_meta = refit_on_trainval(
                model_class,
                X_trainval,
                Y_trainval,
                val_percent=params['val_percent'],
                batch_size=params['batch_size'],
                device=params['device'],
                n_epochs=params['n_epochs'],
                learning_rate=params['learning_rate'],
                slope_weight=params['slope_weight'],
                duration_weight=params['duration_weight'],
                huber_delta_slope_deg=params.get('huber_delta_slope_deg', 10),
                early_stopping_patience=params['early_stopping_patience'],
                min_delta=params['min_delta'],
                weight_decay=params.get('weight_decay', 0.0),
                normalization_info=normalization_info,
                init_state_dict=init_state,
                warm_start=True,
                seed=refit_seed,
                verbose=verbose,
                save_path=(checkpoint_dir if save else None),
                run_tag=run_tag,
                error_label=error_label,
                artifact_stem=artifact_stem,
                memory_cleanup=comprehensive_memory_cleanup,
                line_count=calendar_line_count,
                anchor_idx=calendar_anchor_idx,
                target_end_idx=calendar_target_end,
                target_mask=calendar_target_mask,
                listed_count=calendar_listed_count,
                coverage_min=32,
                target_context=calendar_target_context,
            )
        histories.append(history)
        last_history = history
        last_best_model = best_model
        last_best_step = best_step

        # Aggregate train/val metrics for this run
        metrics_keys = ['rmse', 'mae', 'smape']
        outputs = ['slope', 'duration']
        def _step_mean(arr_list):
            arr = np.array(arr_list, dtype=float)
            if arr.size == 0:
                return 0.0
            return float(np.mean(arr))
        train_metrics = {m: {o: [] for o in outputs} for m in metrics_keys}
        val_metrics = {m: {o: [] for o in outputs} for m in metrics_keys}
        # Each step reports the epoch whose weights were kept, not the last epoch run.
        for h in history:
            best_epoch = int(h.get('best_epoch', -1))
            for m in metrics_keys:
                for o in outputs:
                    tkey = f'train_{m}_{o}'
                    vkey = f'val_{m}_{o}'
                    if tkey in h and isinstance(h[tkey], (list, tuple)) and len(h[tkey]) > 0:
                        train_metrics[m][o].append(h[tkey][best_epoch])
                    if vkey in h and isinstance(h[vkey], (list, tuple)) and len(h[vkey]) > 0:
                        val_metrics[m][o].append(h[vkey][best_epoch])
        train_stats_runs.append({
            o: {m: _step_mean(train_metrics[m][o]) for m in metrics_keys}
            for o in outputs
        })
        val_stats_runs.append({
            o: {m: _step_mean(val_metrics[m][o]) for m in metrics_keys}
            for o in outputs
        })

        # Test evaluation for this run. The clock includes this forward pass.
        if best_model is None or X_test.shape[0] == 0:
            total_time += time.time() - start_t
            continue
        comprehensive_memory_cleanup(aggressive=True)
        alloc_mb, reserved_mb = cuda_memory_mb()
        if verbose:
            print(
                f"[STGNN] CUDA before holdout eval: "
                f"allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"
            )
        best_model = place_module_on_device(best_model, params['device'])
        best_model.eval()
        X_test_eval = normalize_test_inputs(
            X_test,
            history,
            best_step,
            X_trainval,
            norm_feature_dim,
            refit_meta=refit_meta,
        )
        eval_bs = resolve_eval_batch_size(
            X_test_eval, params.get("batch_size", 32), refit_meta=refit_meta,
        )
        if verbose:
            print(
                f"[STGNN] Holdout eval: {int(X_test_eval.shape[0])} samples, "
                f"micro-batch={eval_bs} (full test tensor stays on CPU)"
            )
        with torch.no_grad():
            y_pred_raw = predict_in_batches(
                best_model,
                X_test_eval,
                params['device'],
                eval_bs,
                line_count=test_line_count,
            )
            y_true_raw = np.asarray(Y_test, dtype=np.float32)
            if slope_mode == 'dir_mag':
                pred_mag = y_pred_raw[..., 0]
                pred_dur = y_pred_raw[..., 1]
                pred_dir_logits = y_pred_raw[..., 2:4]
                true_dir_idx = y_true_raw[..., 0]
                true_mag = y_true_raw[..., 1]
                true_dur = y_true_raw[..., 2]
                dir_idx = np.argmax(pred_dir_logits, axis=-1)
                dir_sign = (dir_idx.astype(np.float32) * 2.0) - 1.0
                slope_p = dir_sign * pred_mag
                y_pred_use = np.stack([slope_p, pred_dur], axis=-1)
                dir_true_sign = (true_dir_idx.astype(np.float32) * 2.0) - 1.0
                slope_t = dir_true_sign * true_mag
                y_true_use = np.stack([slope_t, true_dur], axis=-1)
            else:
                y_pred_use = y_pred_raw
                y_true_use = y_true_raw
            if test_label_good is not None:
                from evaluation.horizon_metrics import masked_pair
                y_true_use, y_pred_use = masked_pair(y_true_use, y_pred_use, test_label_good)
                if slope_mode == "dir_mag":
                    true_mag, pred_mag = masked_pair(true_mag, pred_mag, test_label_good)
                    true_dur, pred_dur = masked_pair(true_dur, pred_dur, test_label_good)
            if run_idx == nruns - 1:
                y_pred_last = y_pred_use
                y_true_last = y_true_use
                if slope_mode == 'dir_mag':
                    last_dir_logits = pred_dir_logits
                    last_dir_true_idx = true_dir_idx
                    last_mag_true = true_mag
                    last_dur_true = true_dur
                    last_mag_pred = pred_mag
                    last_dur_pred = pred_dur
        # Per-ticker scalar test metrics for this run (one node at a time).
        num_nodes_run = int(y_true_use.shape[1])
        labels_run = _stgnn_resolve_ticker_labels(num_nodes_run, tickers_for_labels)
        for node_idx, ticker_name in enumerate(labels_run):
            yt_n = _stgnn_slice_node(y_true_use, node_idx)
            yp_n = _stgnn_slice_node(y_pred_use, node_idx)
            if not np.isfinite(yt_n).any():
                continue
            if slope_mode == 'dir_mag':
                run_metrics = compute_run_test_metrics(
                    yt_n,
                    yp_n,
                    ("signed_slope", "duration"),
                    slope_metric_name="signed_slope",
                )
                run_metrics.update(compute_run_test_metrics(
                    _stgnn_slice_node(true_mag[..., None], node_idx),
                    _stgnn_slice_node(pred_mag[..., None], node_idx),
                    ("magnitude",),
                ))
                from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # type: ignore
                true_direction = _stgnn_slice_node(true_dir_idx, node_idx).reshape(-1)
                pred_direction = _stgnn_slice_node(dir_idx, node_idx).reshape(-1)
                if test_label_good is not None:
                    good = _stgnn_slice_node(np.asarray(test_label_good), node_idx).reshape(-1) > 0
                    if good.shape[0] == true_direction.shape[0]:
                        true_direction = true_direction[good]
                        pred_direction = pred_direction[good]
                precision, recall, f1, _ = precision_recall_fscore_support(
                    true_direction,
                    pred_direction,
                    average='macro',
                    zero_division=0,
                )
                run_metrics['direction'] = {
                    'accuracy': float(accuracy_score(true_direction, pred_direction)),
                    'precision': float(precision),
                    'recall': float(recall),
                    'f1': float(f1),
                }
            else:
                run_metrics = compute_run_test_metrics(
                    yt_n, yp_n, ("slope", "duration"), slope_metric_name="slope",
                )
            per_ticker_run_metrics.setdefault(ticker_name, []).append(run_metrics)
        total_time += time.time() - start_t

    # Use last run artifacts for plotting/curves
    history = last_history if last_history is not None else []
    best_model = last_best_model
    best_step = last_best_step

    if not per_ticker_run_metrics:
        print("No per-ticker test metrics were produced; aborting evaluation.")
        return
    per_ticker, combined_metrics = _stgnn_build_eval_summaries(per_ticker_run_metrics)

    print(f"\nTotal training and evaluation time (all runs): {total_time:.2f} seconds")

    labels_list = []
    if y_true_last is not None:
        labels_list = _stgnn_resolve_ticker_labels(int(y_true_last.shape[1]), tickers_for_labels)

    # Unified horizon-adaptive plots + prediction CSVs
    if save and y_true_last is not None and y_pred_last is not None:
        import pickle
        extras_plot = preprocess_extras
        if extras_plot is None and os.path.exists(exact_candidate):
            try:
                with open(exact_candidate, 'rb') as f:
                    obj = pickle.load(f)
                    extras_plot = obj.get('extras', None) if isinstance(obj, dict) else None
            except Exception:
                extras_plot = None

        dir_mag_extras = {}
        if slope_mode == 'dir_mag':
            if last_dir_logits is not None:
                dir_mag_extras['dir_pred_idx'] = np.argmax(last_dir_logits, axis=-1)
            if last_dir_true_idx is not None:
                dir_mag_extras['dir_true_idx'] = last_dir_true_idx
            if last_mag_true is not None:
                dir_mag_extras['mag_true_deg'] = last_mag_true
            if last_dur_true is not None:
                dir_mag_extras['dur_true'] = last_dur_true
            if last_mag_pred is not None:
                dir_mag_extras['mag_pred_deg'] = last_mag_pred
            if last_dur_pred is not None:
                dir_mag_extras['dur_pred'] = last_dur_pred

        plot_cfg = {
            'slope_mode': slope_mode,
            'extras': extras_plot,
            'ticker_labels': labels_list,
            'learning_out_dir': stgnn_train_val_plot_dir(slope_mode, artifact_algorithm, feature),
            'learning_fname_prefix': artifact_stem,
            'learning_title_prefix': f'{artifact_algorithm.upper()}',
            'learning_key_template': {
                'rmse': ('train_rmse_', 'val_rmse_'),
                'mae': ('train_mae_', 'val_mae_'),
                'smape': ('train_smape_', 'val_smape_'),
            },
            'dir_mag_extras': dir_mag_extras,
            'continuous_plot_dir': stgnn_forecast_plot_root(slope_mode, artifact_algorithm, feature),
            'pred_out_dir': (
                stgnn_across_prediction_dir(slope_mode, artifact_algorithm, feature)
                if output is None else path.join(output, "_ACROSS", "prediction")
            ),
            'pred_base_filename': f"{artifact_stem}_ACROSS",
            'save_combined_prediction_csv': True,
        }
        run_all_trend_plots('stgnn', save, y_true_last, y_pred_last, history, params, plot_cfg)

        # Per-ticker prediction CSVs (last run).
        for node_idx, ticker_name in enumerate(labels_list):
            ticker_safe = _sanitize_ticker(ticker_name)
            try:
                save_prediction_csvs(
                    'stgnn',
                    _stgnn_slice_node(y_true_last, node_idx),
                    _stgnn_slice_node(y_pred_last, node_idx),
                    stgnn_prediction_dir(slope_mode, artifact_algorithm, feature, ticker=ticker_name),
                    f"{artifact_stem}_{ticker_safe}",
                    slope_mode=slope_mode,
                    dir_mag_extras=_stgnn_dir_mag_extras_for_node(dir_mag_extras, node_idx),
                    ticker_labels=[ticker_name],
                )
                print(f"Saved prediction CSVs for {ticker_name}: "
                      f"{stgnn_prediction_dir(slope_mode, artifact_algorithm, feature, ticker=ticker_name)}")
            except Exception as e:
                print(f"[PRED SAVE] Warning: failed per-ticker CSV for {ticker_name}: {e}")

    manifest_name = manifest.get("manifest_name") or manifest_label(segment_manifest)
    print("\n" + "=" * 80)
    print("STGNN TEST METRICS BY TICKER (node)")
    print("=" * 80)
    for entry in per_ticker:
        _print_stgnn_ticker_metrics(
            entry['ticker'], entry['metrics'], slope_mode, nruns,
        )
        if y_true_last is not None and y_pred_last is not None and labels_list:
            try:
                node_idx = labels_list.index(entry['ticker'])
            except ValueError:
                node_idx = None
            if node_idx is not None:
                yt_h = y_true_last[:, node_idx, 0] if y_true_last.ndim == 3 else y_true_last[:, node_idx, 0, 0]
                yp_h = y_pred_last[:, node_idx, 0] if y_pred_last.ndim == 3 else y_pred_last[:, node_idx, 0, 0]
                print(f"  Sample h=0 slopes (first 3): true={yt_h[:3]}, pred={yp_h[:3]}")
        if save:
            reg_df, dir_df = _stgnn_ticker_results_df(
                entry['ticker'], entry['metrics'], slope_mode, spatial_mode,
                segmentation_method, manifest_name, int(manifest['s_common']), total_time,
            )
            t_out = stgnn_results_dir(slope_mode, artifact_algorithm, feature, ticker=entry['ticker'], output=output)
            makedirs(t_out, exist_ok=True)
            t_fn = (
                f"stgnn_results_{artifact_stem}_{_sanitize_ticker(entry['ticker'])}"
                f"_started_at_{start_time}.csv"
            )
            reg_df.to_csv(path.join(t_out, t_fn), index=False)
            print(f"Per-ticker results saved to: {path.join(t_out, t_fn)}")
            if dir_df is not None:
                d_fn = t_fn.replace('stgnn_results_', 'stgnn_results_dir_')
                dir_df.to_csv(path.join(t_out, d_fn), index=False)

    _report_stgnn_combined(
        per_ticker, slope_mode, spatial_mode, dataset, feature, segmentation_method,
        manifest_name, error_label, artifact_algorithm, feature_mode, nruns, seed_label,
        start_time, save, output, win, horizon,
    )

    _print_graph_trainval_summary(train_stats_runs, val_stats_runs, nruns)

    final_df = _graph_trainval_results_df(
        slope_mode, combined_metrics, train_stats_runs, val_stats_runs, spatial_mode,
        segmentation_method, manifest_name, int(manifest['s_common']), total_time, nruns,
    )
    print("\n" + "=" * 80)
    print("STGNN SUMMARY TABLE (test = aligned-run ticker means; train/val = graph-wide)")
    print("=" * 80)
    print(final_df.to_string(index=False))
    if save:
        out_dir = (
            stgnn_combined_results_dir(slope_mode, artifact_algorithm, feature)
            if output is None else path.join(output, "_ACROSS")
        )
        makedirs(out_dir, exist_ok=True)
        filename = f"stgnn_results_GRAPH_{artifact_stem}_started_at_{start_time}.csv"
        final_df.to_csv(path.join(out_dir, filename), index=False)
        print(f"\nGraph summary CSV saved to: {path.join(out_dir, filename)}")

    # Learned adjacency + centrality (refresh dynamic graphs on a test batch first)
    if save and best_model is not None and spatial_mode == 'full':
        graph_tag = artifact_stem
        x_refresh = X_test_eval[: min(8, len(X_test_eval))]
        A = refresh_learned_adjacency(best_model, x_refresh, params['device'])
        num_nodes = A.shape[0]
        try:
            graph_labels = (
                list(tickers_for_labels)
                if tickers_for_labels is not None and len(tickers_for_labels) == num_nodes
                else [f"Node {i+1}" for i in range(num_nodes)]
            )
        except Exception:
            graph_labels = [f"Node {i+1}" for i in range(num_nodes)]
        plot_stgnn_graph_diagnostics(
            A,
            graph_labels,
            out_dir_adj=stgnn_adj_plot_dir(slope_mode, artifact_algorithm, feature),
            out_dir_cent=stgnn_centrality_plot_dir(slope_mode, artifact_algorithm, feature),
            fname_adj=f"{graph_tag}_adj_matrix.png",
            fname_cent=f"{graph_tag}_centrality.png",
            fname_cent_csv=f"{graph_tag}_centrality.csv",
            title_adj=(
                f'Learned Adjacency (W={win}, H={horizon})\n{dataset} - {feature} - {artifact_algorithm.upper()}'
            ),
            title_cent=(
                f'Node Centrality (W={win}, H={horizon})\n{dataset} - {feature} - {artifact_algorithm.upper()}'
            ),
        )
    elif save and best_model is not None:
        print("[STGNN] Skipping adjacency/centrality plots for temporal_only mode.")

    # Memory cleanup
    print("\n" + "=" * 60)
    print("PERFORMING COMPREHENSIVE MEMORY CLEANUP")
    print("=" * 60)
    comprehensive_memory_cleanup()
    print("Memory cleanup completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    main() 


