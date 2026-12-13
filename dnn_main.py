import click
from os import path, makedirs
from datetime import datetime
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import json
import os
import torch  # type: ignore
import time

from evaluation.dnn_walkforward import walk_forward_dual_output_validation_dnn
from models.bohb_lstm_regressor import BOHBLSTMRegressor
from models.tcn import TCN
from preprocessing.dnn_preprocessor import to_dnn_supervise
from preprocessing.calendar_dataset import (
    TARGET_REBUILD_VERSION,
    apply_json_window_and_split,
    epsilon_cache_is_current,
    panel_tickers,
    ticker_in_study_panel,
)
from datasets.loader import CAUSAL_FILL_VERSION, load_multi_stock_features_csv
from metrics.regression import smape
from evaluation.test_normalization import normalize_test_inputs
from evaluation.trainval_refit import refit_on_trainval
from stgnn.evaluation.stgnn_metrics import (
    compute_run_test_metrics,
    aggregate_run_metrics,
    combine_ticker_run_metrics,
)
from common.seeding import seed_everything
from common.cuda_device import place_module_on_device, release_cuda_module, resolve_training_device
from evaluation.batched_predict import predict_in_batches, resolve_eval_batch_size
from evaluation.trend_plotter import run_all_trend_plots
from preprocessing.feature_mode import (
    resolve_feature_mode_flags,
    meta_feature_mode,
)
from evaluation.grid_config import dnn_grid_config_path, format_grid_trial, save_grid_config
from preprocessing.segment_calibration import (
    default_manifest_path,
    load_segment_manifest,
    get_ticker_error,
    dnn_manifest_error_label,
    manifest_label,
    manifest_labels_match,
    stgnn_manifest_error_label,
)

# Default per-ticker segmentation manifest (override with --segment-manifest).
DEFAULT_SEGMENT_MANIFEST = default_manifest_path("jse_data", "bottomup")
from evaluation.path_layout import (
    normalize_feature,
    find_dnn_processed_pickle,
    dnn_processed_dir,
    dnn_train_val_plot_dir,
    dnn_forecast_plot_dir,
    dnn_prediction_dir,
    dnn_results_dir,
    dnn_combined_results_dir,
    dnn_checkpoint_dir,
    experiment_stem,
    sanitize_ticker as _sanitize_ticker,
)


def load_hyperparameters(model_type='lstm'):
    config_path = os.path.join('hyperparameters', 'hyperparameters.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    # Map generic algorithm names to config keys
    key_map = {
        'lstm': 'bohb_lstm_regressor',
        'bohb_lstm_regressor': 'bohb_lstm_regressor',
        'tcn': 'tcn'
    }
    if model_type not in key_map and model_type in config:
        # If caller passed an exact key present in the file
        return config[model_type]
    mapped = key_map.get(model_type)
    if mapped is None or mapped not in config:
        raise KeyError(f"Unknown model_type '{model_type}'. Available: {list(config.keys())}")
    return config[mapped]

def resolve_dnn_ticker_list(requested, node=None, nodes=None, manifest_path=None):
    """CLI/TICKERS subset for this run. The study panel itself does not change."""
    panel = panel_tickers(manifest_path)
    if nodes:
        requested = [t.strip() for t in str(nodes).split(",") if t.strip()]
    elif node is not None:
        requested = [str(node).strip()]
    elif requested:
        requested = [str(t).strip() for t in requested if str(t).strip()]
    else:
        requested = list(panel)
    allowed = set(panel)
    kept = []
    skipped = []
    for ticker in requested:
        if ticker in allowed:
            if ticker not in kept:
                kept.append(ticker)
        else:
            skipped.append(ticker)
    return kept, skipped, panel


# Edit this list to choose which study-panel tickers this DNN run trains.
# Training order follows the list. Leave empty to train the full 36-name panel.
# --nodes and --node override this list. Combined metrics cover this run only.
# Do not edit STUDY_PANEL_EXCLUDED to skip finished names; that list is the
# four tickers dropped from both DNN and STGNN.
TICKERS = []

# ABGJ.J, AGLJ.J, ANGJ.J, ANHJ.J, APNJ.J, BIDJ.J, BTIJ.J, BVTJ.J, CLSJ.J, CPIJ.J "DSYJ.J", "EXXJ.J", "FSRJ.J", "GFIJ.J", "GLNJ.J", "GRTJ.J", "IMPJ.J", "INLJ.J", "INPJ.J", "M NPJ.J", "MRPJ.J", "MTNJ.J", "NEDJ.J", "NPHJ.J", "NPNJn.J", "OMUJ.J", "REMJ.J", "RMHJ.J", "RNIJ.J", "SBKJ.J", "SHPJ.J", "SLMJ.J",  "SOLJ.J",  "VALJ.J", "VODJ.J", "WHLJ.J",

def _report_combined_dnn(per_ticker, slope_mode, segmentation_method, manifest_tag, dataset,
                         feature, algorithm, feature_mode, nruns, seed, save, output, start_time):
    """Combine aligned per-ticker run metrics into a report (print + optional CSV)."""
    seed_label = str(seed) if seed is not None else "none"
    tickers = [r['ticker'] for r in per_ticker]
    combined = combine_ticker_run_metrics({
        r['ticker']: r.get('run_metrics', []) for r in per_ticker
    })

    def fm(b):
        return f"{b['mean']:.4f} ± {b['std']:.4f}"

    def gb(name, metric):
        return combined.get(name, {}).get(metric, {'mean': 0.0, 'std': 0.0})

    if slope_mode == 'dir_mag':
        names = [('signed_slope', 'SIGNED SLOPE (RECONSTRUCTED)'), ('magnitude', 'MAGNITUDE'), ('duration', 'DURATION')]
    else:
        names = [('slope', 'SLOPE'), ('duration', 'DURATION')]

    print("\n" + "=" * 80)
    print(f"COMBINED DNN TEST RESULTS — {len(per_ticker)} TICKERS: {tickers}")
    print("(tickers averaged within each aligned run, then mean/std computed across runs)")
    print("=" * 80)
    if 'direction' in combined:
        print("\nDIRECTION:")
        for metric, label in (
            ('accuracy', 'Accuracy'), ('precision', 'Precision (macro)'),
            ('recall', 'Recall (macro)'), ('f1', 'F1 (macro)'),
        ):
            print(f"  {label}: {fm(gb('direction', metric))}")
    for key, label in names:
        print(f"\n{label}:")
        print(f"  RMSE: {fm(gb(key, 'rmse'))}")
        print(f"  sMAPE (%): {fm(gb(key, 'smape'))}")
        print(f"  MAE:  {fm(gb(key, 'mae'))}")
        if key in ('slope', 'signed_slope'):
            print(f"  TVR:  {fm(gb(key, 'tvr'))}")
            print(f"  SVR:  {fm(gb(key, 'svr'))}")

    if save and len(per_ticker) >= 1:
        rows = []
        for key, label in names:
            r, m, s = gb(key, 'rmse'), gb(key, 'mae'), gb(key, 'smape')
            is_slope = key in ('slope', 'signed_slope')
            tvr = gb(key, 'tvr') if is_slope else None
            svr = gb(key, 'svr') if is_slope else None
            rows.append({
                'Output': key,
                'Test RMSE mean': r['mean'], 'Test RMSE std': r['std'],
                'Test sMAPE mean (%)': s['mean'], 'Test sMAPE std (%)': s['std'],
                'Test MAE mean': m['mean'], 'Test MAE std': m['std'],
                'TVR mean': tvr['mean'] if tvr else None,
                'TVR std': tvr['std'] if tvr else None,
                'SVR mean': svr['mean'] if svr else None,
                'SVR std': svr['std'] if svr else None,
            })
        if 'direction' in combined:
            rows.append({
                'Output': 'direction',
                'Accuracy mean': gb('direction', 'accuracy')['mean'],
                'Accuracy std': gb('direction', 'accuracy')['std'],
                'Precision mean': gb('direction', 'precision')['mean'],
                'Precision std': gb('direction', 'precision')['std'],
                'Recall mean': gb('direction', 'recall')['mean'],
                'Recall std': gb('direction', 'recall')['std'],
                'F1 mean': gb('direction', 'f1')['mean'],
                'F1 std': gb('direction', 'f1')['std'],
            })
        df = pd.DataFrame(rows)
        df.insert(0, 'tickers', ';'.join(str(t) for t in tickers))
        df.insert(1, 'reporting_scope', 'mean_std_across_independent_training_runs')
        df.insert(
            2,
            'nruns_aggregated',
            max((len(r.get('run_metrics', [])) for r in per_ticker), default=0),
        )
        win = int(per_ticker[0].get('window_size', 21))
        hor = int(per_ticker[0].get('horizon', 1))
        stem = experiment_stem(
            dataset, feature, segmentation_method, manifest_tag, algorithm,
            slope_mode, feature_mode, win, hor, nruns, seed_label,
        )
        out_dir = (
            dnn_combined_results_dir(slope_mode, algorithm, feature)
            if output is None else path.join(output, "_ACROSS")
        )
        makedirs(out_dir, exist_ok=True)
        fn = f"dnn_results_ACROSS_{stem}_ntickers{len(per_ticker)}_started_at_{start_time}.csv"
        df.to_csv(path.join(out_dir, fn), index=False)
        print(f"\nCombined results saved to: {path.join(out_dir, fn)}")


@click.command()
@click.option('--dataset', default="jse_data", help='The dataset key from hyperparameters (use jse_data)')
@click.option('--feature', default="trend", help='The feature type to be used (pointdata=1D, trend=2D slope/duration, pointrend=3D price+trend)')
@click.option('--algorithm', default="lstm", help='The DNN algorithm to be used (lstm or tcn)')
@click.option('--nruns', default=1, help='The number of runs.', type=int)
@click.option('--verbose/--silent', default=True, help='Whether or not to print scores and training time per run')
@click.option('--save/--temporary', default=True, help='Whether or not to save the results to disk as CSV')
@click.option('--output', default=None, help='The directory of the CSV result if save is True')
@click.option('--segmentation-method', default='bottomup', help='Segmentation method for trend extraction (bottomup, topdown, slidingwindow)')
@click.option(
    '--segment-manifest',
    default=DEFAULT_SEGMENT_MANIFEST,
    type=str,
    show_default=True,
    help='Per-ticker segmentation manifest JSON (default: jse_data bottomup manifest)',
)
@click.option('--node', default=None, help='One ticker. Overrides the TICKERS list. Ignored when --nodes is set.')
@click.option('--nodes', default=None, help='Comma-separated tickers, trained one model each. Overrides --node and TICKERS.')
@click.option('--eng', is_flag=True, default=False, help='Close or PLA lines plus the six causal signals. Default when no mode flag is set.')
@click.option('--raw', is_flag=True, default=False, help='Close only (pointdata) or PLA-line geometry only (trend, pointrend). No signals and no extra CSV columns.')
@click.option('--csv', is_flag=True, default=False, help='Numeric CSV columns only. Trend and pointrend also keep the PLA-line geometry.')
@click.option('--grid/--no-grid', default=False, help='Grid search only: find best config per ticker and save JSON (no final training)')
@click.option('--grid-max', default=40, type=int, help='Maximum grid configurations. 0 tries every configuration.')
@click.option('--slope-mode', default='signed', type=click.Choice(['signed', 'dir_mag']), help='Slope representation: signed (default) or dir_mag')
@click.option('--window', default=None, type=int, help='Calendar look-back in trading days. Overrides dataset_params.window_size in hyperparameters.json. Omit to use the JSON value.')
@click.option('--horizon', default=1, type=int, help='Number of future trend lines to predict (H >= 1).')
@click.option('--seed', default=42, type=int, help='Random seed for reproducibility (default: 42).')
@click.option('--deterministic/--non-deterministic', default=True, help='Enable deterministic execution for reproducibility.')
def main(dataset, feature, algorithm, nruns, verbose, save, output, segmentation_method, segment_manifest, node, nodes, eng, raw, csv, grid, grid_max, slope_mode, window, horizon, seed, deterministic):
    """Train ticker-wise DNNs and report per-ticker/combined statistics across runs."""
    import torch  # type: ignore
    try:
        feature_mode = resolve_feature_mode_flags(eng, raw, csv)
        feature = normalize_feature(feature)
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
        if str(algorithm).lower() not in ("lstm", "tcn"):
            raise ValueError("--algorithm must be lstm or tcn.")
        known = list(load_hyperparameters(algorithm).get("dataset_params", {}))
        if dataset not in known:
            raise ValueError(f"Unknown --dataset '{dataset}'. Available: {', '.join(known)}")
        from preprocessing.segment_calibration import align_manifest_with_method
        segment_manifest = align_manifest_with_method(
            dataset, segmentation_method, segment_manifest, DEFAULT_SEGMENT_MANIFEST,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc))
    # Resolve the list of tickers to train (each trained independently, no correlation).
    ticker_list, skipped, study_panel = resolve_dnn_ticker_list(
        TICKERS, node=node, nodes=nodes, manifest_path=segment_manifest,
    )
    if skipped:
        print(
            f"[DNN] Skipping {len(skipped)} name(s) not in the {len(study_panel)}-ticker "
            f"study panel: {skipped}"
        )
    if not ticker_list:
        raise click.ClickException(
            "No study-panel tickers left to train. Edit TICKERS in dnn_main.py "
            "or pass --nodes with names from the 36-ticker study panel."
        )
    mode_label = "grid search" if grid else "training"
    print(
        f"[DNN] {mode_label.capitalize()} on {len(ticker_list)}/{len(study_panel)} "
        f"study-panel ticker(s) individually: {ticker_list}"
    )

    start_time = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    per_ticker = []
    for _tk in ticker_list:
        res = run_one_ticker(_tk, dataset, feature, algorithm, nruns, verbose, save, output,
                             segmentation_method, segment_manifest, node, nodes, feature_mode, grid, grid_max,
                             slope_mode, window, horizon, seed, deterministic, start_time)
        if res is not None:
            per_ticker.append(res)

    if grid:
        saved = [r for r in per_ticker if r.get("grid_only")]
        print("\n" + "=" * 80)
        print(f"DNN GRID SEARCH COMPLETE ({len(saved)} config file(s) saved)")
        print("=" * 80)
        for r in saved:
            print(
                f"  {r['ticker']}: val_loss={r.get('best_avg_val_loss', 'n/a')} -> {r.get('config_path')}"
            )
        print(
            "Grid configs are selection reports. Copy the chosen best_combo into "
            "hyperparameters.json before a non-grid training run."
        )
    elif len(per_ticker) >= 1:
        manifest = load_segment_manifest(segment_manifest)
        _report_combined_dnn(
            per_ticker, slope_mode, segmentation_method,
            stgnn_manifest_error_label(manifest, segment_manifest),
            dataset, feature,
            algorithm, feature_mode, nruns, seed, save, output, start_time,
        )

    # Final memory cleanup.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
    if not grid:
        print("\nDNN pipeline complete.")
    else:
        print("\nDNN grid search complete.")


def run_one_ticker(selected_node_arg, dataset, feature, algorithm, nruns, verbose, save, output, segmentation_method, segment_manifest, node, nodes, feature_mode, grid, grid_max, slope_mode, window, horizon, seed, deterministic, start_time=None):
    """Run the full DNN pipeline for one ticker and return scalar metrics by run."""
    seed_everything(seed, deterministic=deterministic, verbose=verbose)
    if start_time is None:
        start_time = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    manifest = load_segment_manifest(segment_manifest)
    manifest_name = manifest.get("manifest_name") or manifest_label(segment_manifest)

    # Load hyperparameters
    config = load_hyperparameters(algorithm)
    # Consolidated training/runtime params (walk-forward + dataset), model-specific remain in 'config'
    params = {}
    
    # The JSON is the source of truth for the shared walk-forward objective.
    # Fail loudly instead of silently reverting to stale hard-coded weights.
    walkforward_params = config.get('walkforward_params')
    required_walkforward = {
        'train_percent', 'val_percent', 'slope_weight', 'duration_weight',
        'huber_delta_slope_deg', 'early_stopping_patience', 'min_delta',
    }
    if not isinstance(walkforward_params, dict):
        raise click.ClickException(
            f"Missing walkforward_params for DNN algorithm '{algorithm}' in hyperparameters.json."
        )
    missing_walkforward = sorted(required_walkforward - set(walkforward_params))
    if missing_walkforward:
        raise click.ClickException(
            f"Missing DNN walk-forward setting(s) for '{algorithm}': "
            f"{', '.join(missing_walkforward)}"
        )
    params.update(walkforward_params)
    
    try:
        device = resolve_training_device(deterministic=deterministic, verbose=True)
    except RuntimeError as exc:
        raise click.ClickException(str(exc))
    params['device'] = device
    
    available_datasets = list(config.get('dataset_params', {}))
    if dataset not in available_datasets:
        raise click.ClickException(
            f"Unknown --dataset '{dataset}'. Available: {', '.join(available_datasets)}"
        )
    params.update(config['dataset_params'][dataset])
    
    params['feature_type'] = feature
    params['feature_mode'] = feature_mode
    params['algorithm'] = algorithm

    win, train_percent, val_percent = apply_json_window_and_split(params, window)
    horizon = int(horizon)
    params['horizon'] = horizon
    print(f"[DNN] Input look-back window: {win} trading days")
    print(
        f"[DNN] Walk-forward split from hyperparameters.json: "
        f"train_percent={train_percent:g} val_percent={val_percent:g}"
    )
    
    # Data loading and preprocessing
    import pickle
    feature = normalize_feature(feature)
    processed_data_dir = dnn_processed_dir(feature)
    makedirs(processed_data_dir, exist_ok=True)
    
    # Determine node/ticker for processing (this ticker only).
    if selected_node_arg is not None:
        selected_node = selected_node_arg
        print(f"Using specified node: {selected_node}")
    else:
        data_path = params.get('raw_data_filename', 'datasets/jse_data.csv')
        ticker_to_df, _ = load_multi_stock_features_csv(data_path, date_col='Date', ticker_col='Ticker')
        selected_node = sorted(list(ticker_to_df.keys()))[0]
        print(f"Using default ticker: {selected_node}")
    
    if not ticker_in_study_panel(selected_node, segment_manifest):
        print(
            f"[DNN] Skipping '{selected_node}': not in the calendar-anchor study panel."
        )
        return None
    pla_error = get_ticker_error(manifest, selected_node)
    print(f"[DNN] Segment manifest: {manifest_name} | ticker={selected_node}")

    error_label = dnn_manifest_error_label(manifest, selected_node, segment_manifest)

    seed_label = str(seed) if seed is not None else "none"
    artifact_stem = experiment_stem(
        dataset, feature, segmentation_method, error_label, algorithm,
        slope_mode, feature_mode, win, horizon, nruns, seed_label,
    )
    artifact_stem = f"{artifact_stem}_{_sanitize_ticker(selected_node)}"
    checkpoints_dir = dnn_checkpoint_dir(slope_mode, algorithm, feature, selected_node)
    os.makedirs(checkpoints_dir, exist_ok=True)
    train_val_plot_dir = dnn_train_val_plot_dir(slope_mode, algorithm, feature, selected_node)

    processed_data_file = find_dnn_processed_pickle(
        selected_node, feature, segmentation_method, error_label,
        slope_mode, feature_mode, win, horizon,
    )
    if processed_data_file:
        print(f"Found existing processed data: {processed_data_file}")
    exact_candidate = processed_data_file
    
    X, Y = None, None
    extras = None
    
    # Try to load processed data if it exists and matches expected input_dim
    if processed_data_file is not None and os.path.exists(processed_data_file):
        print(f"Loading preprocessed data from {processed_data_file}")
        with open(processed_data_file, 'rb') as f:
            processed_data = pickle.load(f)
            X = processed_data['X']
            Y = processed_data['Y']
            extras = processed_data.get('extras', None)
            print(f"Loaded data shapes - X: {X.shape}, Y: {Y.shape}")
            if X is None or len(X) == 0:
                print("Processed data has no labelled calendar samples. Reprocessing data...")
                X, Y, extras = None, None, None
            
            cached_node = processed_data.get('selected_node') or processed_data.get('metadata', {}).get('node_name')
            if cached_node and cached_node != selected_node:
                print(f"Processed data was created for node '{cached_node}' but current node is '{selected_node}'. Reprocessing data...")
                X, Y = None, None
            # Ensure slope metric is angle degrees; otherwise reprocess if explicitly marked different
            try:
                slope_metric = processed_data.get('metadata', {}).get('slope_metric', None)
                if slope_metric and slope_metric != 'angle_deg':
                    print("Processed data slope metric is not angle_deg. Reprocessing data...")
                    X, Y = None, None
            except Exception:
                # If metadata missing, assume OK (backward compatibility)
                pass
            # Ensure slope_mode matches current run setting
            try:
                processed_mode = processed_data.get('metadata', {}).get('slope_mode', 'signed')
                if processed_mode != (slope_mode or 'signed'):
                    print(f"Processed data slope_mode={processed_mode} does not match current --slope-mode={slope_mode}. Reprocessing data...")
                    X, Y = None, None
            except Exception:
                pass
            try:
                stored_mode = meta_feature_mode(processed_data.get('metadata', {}))
                if stored_mode != feature_mode:
                    print(
                        f"Processed data feature_mode={stored_mode!r} does not match "
                        f"current --{feature_mode}. Reprocessing data..."
                    )
                    X, Y = None, None
            except Exception:
                pass
            # Ensure feature type matches
            try:
                processed_feature = (
                    processed_data.get('feature_type')
                    or processed_data.get('metadata', {}).get('feature_type')
                )
                if processed_feature and processed_feature != feature:
                    print(f"Processed data feature_type='{processed_feature}' does not match current feature='{feature}'. Reprocessing data...")
                    X, Y = None, None
                elif feature in ("trend", "pointrend") and X is not None:
                    meta_axis = processed_data.get("metadata", {}).get("time_axis")
                    extra_axis = (processed_data.get("extras") or {}).get("time_axis")
                    if (extra_axis or meta_axis) != "trend_lines":
                        print("Processed trend axis is not the per-sample line count. Reprocessing data...")
                        X, Y = None, None
            except Exception:
                pass
            # Ensure engineered features use segment-end anchoring (x1)
            try:
                meta = processed_data.get('metadata', {})
                anchor = meta.get('alignment') or meta.get('engineered_anchor')
                if anchor not in ('calendar_anchor', 'segment_end_x1'):
                    print(
                        f"Processed data engineered_anchor={anchor!r} is not segment_end_x1. "
                        "Reprocessing data..."
                    )
                    X, Y = None, None
            except Exception:
                pass
            # Ensure window/horizon match current run settings
            try:
                meta = processed_data.get('metadata', {})
                if int(meta.get('horizon', 1)) != int(horizon):
                    print(f"Processed data horizon={meta.get('horizon')} != {horizon}. Reprocessing data...")
                    X, Y = None, None
                if not epsilon_cache_is_current(meta, extras):
                    print("Processed data used a different epsilon fit slice. Reprocessing data...")
                    X, Y, extras = None, None, None
                if int(meta.get("causal_fill_version", 0)) != CAUSAL_FILL_VERSION:
                    print("Processed data predates causal-only missing-value filling. Reprocessing data...")
                    X, Y, extras = None, None, None
                if (
                    int(meta.get("target_rebuild_version", 0)) != TARGET_REBUILD_VERSION
                    or not isinstance(extras, dict)
                    or not isinstance(extras.get("target_context"), dict)
                ):
                    print("Processed data cannot rebuild fold-local PLA targets. Reprocessing data...")
                    X, Y, extras = None, None, None
                if int(meta.get('window_size', win)) != int(win):
                    print(f"Processed data window_size={meta.get('window_size')} != {win}. Reprocessing data...")
                    X, Y = None, None
                if X is not None and len(X) == 0:
                    print("Processed data has no labelled calendar samples. Reprocessing data...")
                    X, Y, extras = None, None, None
            except Exception:
                pass
            try:
                meta = processed_data.get("metadata", {})
                if not manifest_labels_match(meta.get("segment_manifest"), segment_manifest):
                    print("Processed data segment_manifest mismatch; reprocessing...")
                    X, Y = None, None
                elif meta.get("alignment") != "calendar_anchor":
                    print("Processed data is not calendar-anchored; reprocessing...")
                    X, Y = None, None
            except Exception:
                pass
    
    if X is None or Y is None:
        data_path = params.get('raw_data_filename', 'datasets/jse_data.csv')
        raw_source, _ = load_multi_stock_features_csv(data_path, date_col='Date', ticker_col='Ticker')
        X, Y = to_dnn_supervise(
            raw_data=raw_source,
            feature_type=feature,
            window_size=params['window_size'],
            segmentation_method=segmentation_method,
            selected_node=selected_node,
            feature_mode=feature_mode,
            slope_mode=slope_mode,
            horizon=horizon,
            save_dir=processed_data_dir,
            segment_manifest=segment_manifest,
            train_percent=params['train_percent'],
            val_percent=params['val_percent'],
        )
        filepath = find_dnn_processed_pickle(
            selected_node, feature, segmentation_method, error_label,
            slope_mode, feature_mode, win, horizon,
        ) or exact_candidate
        if filepath and os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    processed_data = pickle.load(f)
                    extras = processed_data.get('extras', None)
                print(f"Reloaded processed data from {filepath}")
            except Exception as e:
                print(f"Warning: could not reload processed data with extras from {filepath}: {e}")
        else:
            print("Warning: processed pickle path not found after preprocessing")
    
    # Development is every anchor before the calendar holdout. The holdout is
    # the latest 20% of dates, not the last 20% of remaining samples.
    n_samples = len(X)
    if isinstance(extras, dict) and extras.get("holdout_start_idx") is not None and extras.get("anchor_idx") is not None:
        from preprocessing.calendar_dataset import development_sample_count
        trainval_size = development_sample_count(extras["anchor_idx"], extras["holdout_start_idx"])
        print(
            f"[CALENDAR] Development anchors before date index {int(extras['holdout_start_idx'])}: "
            f"{trainval_size}/{n_samples}"
        )
    else:
        test_size = int(0.20 * n_samples)
        trainval_size = n_samples - test_size
    X_trainval = X[:trainval_size]
    Y_trainval = Y[:trainval_size]
    X_test = X[trainval_size:]
    Y_test = Y[trainval_size:]

    def _rows(name, start, end):
        if not isinstance(extras, dict):
            return None
        arr = extras.get(name)
        if arr is None:
            return None
        return arr[start:end]

    calendar_anchor_idx = _rows("anchor_idx", 0, trainval_size)
    calendar_target_end = _rows("target_end_idx", 0, trainval_size)
    calendar_target_mask = _rows("target_mask", 0, trainval_size)
    calendar_listed_count = _rows("listed_count", 0, trainval_size)
    calendar_target_context = extras.get("target_context") if isinstance(extras, dict) else None
    if calendar_target_context is not None:
        calendar_target_context = dict(calendar_target_context)
        calendar_target_context["slope_mode"] = slope_mode
    use_line_axis = isinstance(extras, dict) and extras.get("time_axis") == "trend_lines"
    calendar_line_count = _rows("line_count", 0, trainval_size) if use_line_axis else None
    test_line_count = _rows("line_count", trainval_size, n_samples) if use_line_axis else None
    test_label_good = None
    if calendar_anchor_idx is not None and extras.get("holdout_start_idx") is not None:
        from preprocessing.calendar_dataset import holdout_row_keep
        keep_te, good_te, embargo_te = holdout_row_keep(
            extras["anchor_idx"][trainval_size:],
            extras["target_end_idx"][trainval_size:],
            extras["target_mask"][trainval_size:],
            Y_trainval,
            calendar_target_end,
            calendar_target_mask,
            int(extras["holdout_start_idx"]),
            int(extras.get("calendar_end_idx", int(np.max(extras["anchor_idx"])) + 2)),
            1,
            listed_count=_rows("listed_count", trainval_size, n_samples),
        )
        print(
            f"[CALENDAR] Holdout embargo D={embargo_te} | "
            f"kept {int(np.sum(keep_te))}/{len(keep_te)} test dates"
        )
        X_test = X_test[keep_te]
        Y_test = Y_test[keep_te]
        test_label_good = good_te[keep_te]
        if test_line_count is not None:
            test_line_count = test_line_count[keep_te]
    
    # Cached inputs are raw. Each walk-forward step, the refit, and the test set
    # are z-scored with statistics fitted on that stage's own training slice.
    normalization_info = {'input_feature_dim': int(X.shape[-1])}
    if isinstance(extras, dict) and extras.get('normalization_info'):
        normalization_info = {
            'input_feature_dim': int(extras['normalization_info'].get('input_feature_dim', X.shape[-1])),
        }
    norm_feature_dim = int(normalization_info['input_feature_dim'])

    print(f"\nData Information:")
    print(f"  Train/Val segment windows: {X_trainval.shape[0]}")
    print(f"  Test segment windows: {X_test.shape[0]}")
    print("  Inputs: train-only normalization is applied during walk-forward and test evaluation")
    print("  Targets: next trend segment (slope in degrees, duration in days)")
    if slope_mode == "dir_mag":
        from preprocessing.calendar_dataset import signed_targets_to_dir_mag
        Y_trainval = signed_targets_to_dir_mag(Y_trainval)
        Y_test = signed_targets_to_dir_mag(Y_test)
        print("  Slope mode dir_mag: targets are direction, magnitude, and duration")

    X_trainval_raw = X_trainval
    X_test_raw = X_test
    Y_trainval_raw = Y_trainval
    Y_test_raw = Y_test
    print(f"  Normalized feature channels: {norm_feature_dim} of {X.shape[-1]} (all)")
    
    input_dim = X.shape[-1]
    predictor_input_dim = int(input_dim)
    # Output dim: 2 (signed) or 4 (dir_mag -> mag, dur, dir_logits(2))
    expected_output_dim = 2 if slope_mode == 'signed' else 4
    print(f"\nFeature Configuration:")
    print(f"  Feature type: {feature}")
    print(f"  Look-back window (trading days): {params.get('window_size', 21)}")
    print(f"  Sequence length (time axis): {X.shape[1]}")
    print(f"  Input dimension: {input_dim}")
    print(f"  Predictor input dimension: {predictor_input_dim}")
    print(f"  Data shape: X={X.shape}, Y={Y.shape}")
    
    # Prepare model parameters
    if algorithm == 'lstm':
        model_params = dict(
            input_dim=predictor_input_dim,
            output_dim=expected_output_dim,  # slope/duration or mag/duration/dir_logits
            n_cells=config.get('n_cells', [300]),
            batch_size=config.get('batch_size', 1000),
            n_layers_per_lstm=config.get('n_layers_per_lstm', 1),
            dropout=config.get('dropout', 0.2),
            n_epochs=config.get('n_epochs', 500),
            learning_rate=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 0.5),
            horizon=horizon,
            verbose=verbose
        )
        model_class = lambda: BOHBLSTMRegressor(**model_params)
    elif algorithm == 'tcn':
        model_params = dict(
            input_dim=predictor_input_dim,
            output_dim=expected_output_dim,  # slope/duration or mag/duration/dir_logits
            num_channels=config.get('num_channels', [64, 64, 128]),
            kernel_size=config.get('kernel_size', 3),
            dropout=config.get('dropout', 0.2),
            batch_size=config.get('batch_size', 64),
            n_epochs=config.get('n_epochs', 50),
            learning_rate=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 0.0),
            horizon=horizon,
            verbose=verbose
        )
        model_class = lambda: TCN(**model_params)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Supported: 'lstm', 'tcn'")

    print("\nModel parameters for initialization:")
    for k, v in model_params.items():
        print(f"  {k}: {v}")

    # Ensure the walk-forward runtime uses the same training hyperparameters
    # set in the model configuration (batch_size, n_epochs, learning_rate, weight_decay)
    params['batch_size'] = model_params.get('batch_size', params.get('batch_size', 64))
    params['n_epochs'] = model_params.get('n_epochs', params.get('n_epochs', 50))
    params['learning_rate'] = model_params.get('learning_rate', params.get('learning_rate', 1e-3))
    params['weight_decay'] = model_params.get('weight_decay', params.get('weight_decay', 0.0))
    smoke_epochs = os.environ.get("TREND_SMOKE_EPOCHS", "").strip()
    if smoke_epochs:
        params['n_epochs'] = int(smoke_epochs)
        params['early_stopping_patience'] = 1
        model_params['n_epochs'] = int(smoke_epochs)
        print(f"[SMOKE] n_epochs={params['n_epochs']} early_stopping_patience=1")
    print("\nTraining runtime params (effective):")
    print(f"  n_epochs: {params['n_epochs']}")
    print(f"  batch_size: {params['batch_size']}")
    print(f"  learning_rate: {params['learning_rate']}")
    print(f"  weight_decay: {params['weight_decay']}")
    print(f"  early_stopping_patience: {params.get('early_stopping_patience', 'NA')}")
    print(f"  min_delta: {params.get('min_delta', 'NA')}")
    print(
        "  dual-head loss weights (hyperparameters.json): "
        f"slope={params['slope_weight']} | duration={params['duration_weight']}"
    )
    print(f"  slope Huber delta: {params.get('huber_delta_slope_deg', 10)} degrees")
    print(
        f"  walk-forward train_percent={params['train_percent']:g} "
        f"val_percent={params['val_percent']:g}"
    )

    # Create checkpoint directory early (used by grid search evaluations and final run)
    checkpoint_dir = checkpoints_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    def evaluate_config_and_score(build_model_class, tmp_params, trial_tag="grid"):
        """Run walk-forward validation with tmp_params; return the mean per-step best stop metric."""
        seed_everything(seed, deterministic=deterministic, verbose=False)
        history, _, _ = walk_forward_dual_output_validation_dnn(
            build_model_class,
            X_trainval_raw,
            Y_trainval_raw,
            train_percent=params['train_percent'],
            val_percent=params['val_percent'],
            batch_size=tmp_params.get('batch_size', config.get('batch_size', 64)),
            max_iters=None,
            save_path=(checkpoint_dir if save else None),
            device=params.get('device', 'cpu'),
            n_epochs=tmp_params.get('n_epochs', config.get('n_epochs', 50)),
            learning_rate=tmp_params.get('learning_rate', config.get('learning_rate', 1e-3)),
            slope_weight=params['slope_weight'],
            duration_weight=params['duration_weight'],
            huber_delta_slope_deg=params.get('huber_delta_slope_deg', 10),
            early_stopping_patience=params['early_stopping_patience'],
            min_delta=params['min_delta'],
            verbose=verbose,
            save_plots=False,
            weight_decay=tmp_params.get('weight_decay', config.get('weight_decay', 0.0)),
            normalization_info=normalization_info,
            seed=seed,
            run_tag=trial_tag,
            error_label=error_label,
            artifact_stem=artifact_stem,
            plots_save_path=train_val_plot_dir,
            anchor_idx=calendar_anchor_idx,
            target_end_idx=calendar_target_end,
            target_mask=calendar_target_mask,
            coverage_min=1,
            line_count=calendar_line_count,
            listed_count=calendar_listed_count,
            target_context=calendar_target_context,
        )
        if len(history) == 0:
            return float('inf'), history
        avg_best = np.mean([h.get('best_val_loss', np.inf) for h in history])
        return avg_best, history

    # Optional grid search
    if grid:
        from itertools import product
        smoke_epochs = os.environ.get("TREND_SMOKE_EPOCHS", "").strip()
        epoch_grid = [int(smoke_epochs)] if smoke_epochs else [300]
        if algorithm == 'lstm':
            grid_space = {
                'n_cells': [[128], [300], [64, 128, 256]],
                'n_layers_per_lstm': [1, 2, 3],
                'dropout': [0.1, 0.2],
                'learning_rate': [0.0005, 0.001],
                'weight_decay': [0.001, 0.0001],
                'batch_size': [512],
                'n_epochs': epoch_grid,
            }
        else:  # tcn
            grid_space = {
                'num_channels': [[32, 64, 128], [300], [128]],
                'kernel_size': [1, 2],
                'dropout': [0.1, 0.2],
                'learning_rate': [0.0005, 0.001],
                'weight_decay': [0.001, 0.0001],
                'batch_size': [512],
                'n_epochs': epoch_grid,
            }
        keys = list(grid_space.keys())
        combos = list(product(*[grid_space[k] for k in keys]))
        total_combos = len(combos)
        # When grid_max is set and there are more configs than grid_max, randomly sample unique configs
        if grid_max is not None and grid_max > 0 and total_combos > grid_max:
            rng = np.random.default_rng(seed)
            indices = rng.choice(total_combos, size=grid_max, replace=False)
            combos = [combos[i] for i in indices]
        n_combos = len(combos)
        best_score = float('inf')
        best_combo = None
        print("\n" + "=" * 80, flush=True)
        print(
            f"[GRID] DNN | algorithm={algorithm} | feature={feature} | ticker={selected_node} | "
            f"slope={slope_mode} | window={win} | horizon={horizon}",
            flush=True,
        )
        print(f"[GRID] Full search space ({total_combos} configurations):", flush=True)
        for key in keys:
            print(f"  {key}: {grid_space[key]}", flush=True)
        print(
            f"[GRID] Running {n_combos} of {total_combos} configurations "
            f"(grid_max={grid_max}, seed={seed})",
            flush=True,
        )
        for preview_idx, preview_values in enumerate(combos, 1):
            preview = dict(zip(keys, preview_values))
            print(f"  [{preview_idx}/{n_combos}] {format_grid_trial(preview)}", flush=True)
        print("=" * 80, flush=True)
        for idx, values in enumerate(combos, 1):
            trial = dict(zip(keys, values))
            print("\n" + "-" * 80, flush=True)
            print(
                f"[GRID] START {idx}/{n_combos} | {algorithm} | {feature} | {selected_node}",
                flush=True,
            )
            print(f"[GRID]   {format_grid_trial(trial)}", flush=True)
            if algorithm == 'lstm':
                trial_model_params = dict(model_params)
                trial_model_params.update({
                    'n_cells': trial['n_cells'],
                    'n_layers_per_lstm': trial['n_layers_per_lstm'],
                    'dropout': trial['dropout'],
                })
                build_cls = lambda: BOHBLSTMRegressor(**trial_model_params)
            else:
                trial_model_params = dict(model_params)
                trial_model_params.update({
                    'num_channels': trial['num_channels'],
                    'kernel_size': trial['kernel_size'],
                    'dropout': trial['dropout'],
                })
                build_cls = lambda: TCN(**trial_model_params)
            trial_started = time.perf_counter()
            score, trial_history = evaluate_config_and_score(build_cls, trial, trial_tag=f"grid{idx}")
            elapsed_min = (time.perf_counter() - trial_started) / 60.0
            is_best = score < best_score
            best_note = "NEW BEST" if is_best else f"best so far={best_score:.6f}"
            print(
                f"[GRID] DONE {idx}/{n_combos} | {algorithm} | {feature} | {selected_node} | "
                f"avg best val stop={float(score):.6f} | walk-forward steps={len(trial_history)} | "
                f"elapsed={elapsed_min:.1f} min | {best_note}",
                flush=True,
            )
            if is_best:
                best_score = score
                best_combo = trial
                # Also keep trial_model_params for final run
                model_params = trial_model_params
        if best_combo is not None:
            print(f"\n[GRID] Selected best configuration (avg best val stop {best_score:.6f}):")
            try:
                print(json.dumps(best_combo, indent=2))
            except Exception:
                print(best_combo)
            out_path = dnn_grid_config_path(algorithm, feature, selected_node, slope_mode=slope_mode)
            best_save = {
                "pipeline": "dnn",
                "ticker": selected_node,
                "algorithm": algorithm,
                "feature": feature,
                "feature_mode": feature_mode,
                "dataset": dataset,
                "segmentation_method": segmentation_method,
                "segment_manifest": manifest_name,
                "s_common": int(manifest["s_common"]),
                "per_ticker_error": float(pla_error),
                "slope_mode": slope_mode,
                "window_size": int(win),
                "horizon": int(horizon),
                "seed": int(seed),
                "selected_on": start_time,
                "best_combo": best_combo,
                "selected_model_params": model_params,
                "best_avg_val_loss": float(best_score),
                "grid_trials": int(n_combos),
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

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()
        return {
            "ticker": selected_node,
            "grid_only": True,
            "config_path": out_path,
            "best_avg_val_loss": float(best_score) if best_combo is not None else None,
            "best_combo": best_combo,
        }

    # Multi-run support: repeat training/eval and average final metrics across runs
    start_train_time = time.time()
    checkpoint_dir = checkpoints_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    histories = []
    train_stats_runs = []
    val_stats_runs = []
    run_metrics = []
    last_run_artifacts = {}

    for run_idx in range(nruns):
        run_tag = f"run{run_idx+1}"
        wf_seed = None if seed is None else int(seed) + int(run_idx)
        if wf_seed is not None:
            seed_everything(wf_seed, deterministic=deterministic, verbose=False)
        history, wf_best_model, best_step = walk_forward_dual_output_validation_dnn(
            model_class, X_trainval_raw, Y_trainval_raw, 
            train_percent=params['train_percent'], 
            val_percent=params['val_percent'],
            batch_size=params.get('batch_size', 64), 
            max_iters=None,
            save_path=(checkpoint_dir if save else None),
            device=params.get('device', 'cpu'), 
            n_epochs=params.get('n_epochs', 50),
            learning_rate=params.get('learning_rate', 0.001),
            slope_weight=params['slope_weight'], 
            duration_weight=params['duration_weight'],
            huber_delta_slope_deg=params.get('huber_delta_slope_deg', 10),
            early_stopping_patience=params['early_stopping_patience'], 
            min_delta=params['min_delta'],
            verbose=verbose,
            save_plots=(save and run_idx == nruns - 1),
            weight_decay=params.get('weight_decay', 0.0),
            normalization_info=normalization_info,
            seed=wf_seed,
            run_tag=run_tag,
            error_label=error_label,
            artifact_stem=artifact_stem,
            plots_save_path=train_val_plot_dir,
            anchor_idx=calendar_anchor_idx,
            target_end_idx=calendar_target_end,
            target_mask=calendar_target_mask,
            coverage_min=1,
            line_count=calendar_line_count,
            listed_count=calendar_listed_count,
            target_context=calendar_target_context,
        )
        histories.append(history)

        refit_seed = None if seed is None else int(seed) + int(run_idx) + 1000
        init_state = wf_best_model.state_dict() if wf_best_model is not None else None
        best_model, refit_meta = refit_on_trainval(
            model_class,
            X_trainval_raw,
            Y_trainval_raw,
            val_percent=params['val_percent'],
            batch_size=params.get('batch_size', 64),
            device=params.get('device', 'cpu'),
            n_epochs=params.get('n_epochs', 50),
            learning_rate=params.get('learning_rate', 0.001),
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
            line_count=calendar_line_count,
            anchor_idx=calendar_anchor_idx,
            target_end_idx=calendar_target_end,
            target_mask=calendar_target_mask,
            listed_count=calendar_listed_count,
            coverage_min=1,
            target_context=calendar_target_context,
        )
        last_run_artifacts['refit_meta'] = refit_meta
        
        # Aggregate metrics from walk-forward history for this run
        metrics = ['rmse', 'mae', 'smape']
        outputs = ['slope', 'duration']
        train_metrics = {m: {o: [] for o in outputs} for m in metrics}
        val_metrics = {m: {o: [] for o in outputs} for m in metrics}
        for h in history:
            best_epoch = int(h.get('best_epoch', -1))
            for m in metrics:
                for o in outputs:
                    if f'train_{m}_{o}' in h and len(h[f'train_{m}_{o}']) > 0:
                        train_metrics[m][o].append(h[f'train_{m}_{o}'][best_epoch])
                    if f'val_{m}_{o}' in h and len(h[f'val_{m}_{o}']) > 0:
                        val_metrics[m][o].append(h[f'val_{m}_{o}'][best_epoch])
        # One scalar per run: each step's checkpoint-epoch values, averaged over steps.
        train_stats_runs.append({
            m: {o: float(np.mean(train_metrics[m][o])) if train_metrics[m][o] else 0.0 for o in outputs}
            for m in metrics
        })
        val_stats_runs.append({
            m: {o: float(np.mean(val_metrics[m][o])) if val_metrics[m][o] else 0.0 for o in outputs}
            for m in metrics
        })

        if X_test_raw.shape[0] == 0:
            print("[CALENDAR] No holdout rows left after the embargo. Skipping test.")
            continue
        # Test evaluation for this run (model = trainval refit; norm from refit train slice)
        try:
            best_model.cpu()
        except Exception:
            pass
        release_cuda_module()
        best_model = place_module_on_device(best_model, device)
        best_model.eval()
        X_test_eval = normalize_test_inputs(
            X_test_raw,
            history,
            best_step,
            X_trainval_raw,
            norm_feature_dim,
            refit_meta=refit_meta,
        )
        eval_bs = resolve_eval_batch_size(
            X_test_eval, params.get("batch_size", 32), refit_meta=refit_meta,
        )
        with torch.no_grad():
            y_pred_raw = predict_in_batches(
                best_model,
                X_test_eval,
                device,
                eval_bs,
                line_count=test_line_count,
            )
            y_true_raw = np.asarray(Y_test_raw, dtype=np.float32)
            y_pred_dir_logits = None
            y_true_dir_idx = None
            y_pred_mag = None
            y_true_mag = None
            y_pred_dur = None
            y_true_dur = None
            if slope_mode == 'dir_mag':
                y_pred_mag = y_pred_raw[..., 0]
                y_pred_dur = y_pred_raw[..., 1]
                y_pred_dir_logits = y_pred_raw[..., 2:4]
                y_true_dir_idx = y_true_raw[..., 0].astype(int)
                y_true_mag = y_true_raw[..., 1]
                y_true_dur = y_true_raw[..., 2]
            if slope_mode == 'dir_mag':
                mag_p = y_pred_raw[..., 0]
                dur_p = y_pred_raw[..., 1]
                dir_logits = y_pred_raw[..., 2:4]
                dir_idx = np.argmax(dir_logits, axis=-1)
                # Map {0,1} -> {-1,+1}
                dir_sign = (dir_idx.astype(np.float32) * 2.0) - 1.0
                slope_p = dir_sign * mag_p
                y_pred_use = np.stack([slope_p, dur_p], axis=-1)
                dir_true_idx = y_true_raw[..., 0]
                mag_true = y_true_raw[..., 1]
                dur_true = y_true_raw[..., 2]
                dir_true_sign = (dir_true_idx.astype(np.float32) * 2.0) - 1.0
                slope_true = dir_true_sign * mag_true
                y_true_use = np.stack([slope_true, dur_true], axis=-1)
            else:
                y_pred_use = y_pred_raw
                y_true_use = y_true_raw
            if test_label_good is not None:
                from evaluation.horizon_metrics import masked_pair
                y_true_use, y_pred_use = masked_pair(y_true_use, y_pred_use, test_label_good)
                if slope_mode == "dir_mag":
                    y_true_mag, y_pred_mag = masked_pair(y_true_mag, y_pred_mag, test_label_good)
                    y_true_dur, y_pred_dur = masked_pair(y_true_dur, y_pred_dur, test_label_good)
        # One scalar metric dictionary for this ticker/run. Error central values
        # preserve the former per-sample-pool-then-average semantics.
        if slope_mode == 'dir_mag':
            dir_pred_idx = np.argmax(y_pred_dir_logits, axis=-1) if y_pred_dir_logits is not None else None
            run_result = compute_run_test_metrics(
                y_true_use, y_pred_use, ("signed_slope", "duration"),
                slope_metric_name="signed_slope",
            )
            run_result.update(compute_run_test_metrics(
                y_true_mag[..., None], y_pred_mag[..., None], ("magnitude",),
                slope_metric_name=None,
            ))
            if dir_pred_idx is not None:
                from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # type: ignore
                true_dir = y_true_dir_idx.reshape(-1)
                pred_dir = dir_pred_idx.reshape(-1)
                if test_label_good is not None:
                    good = np.asarray(test_label_good) > 0
                    while good.ndim < y_true_dir_idx.ndim:
                        good = np.expand_dims(good, axis=-1)
                    good = np.broadcast_to(good, y_true_dir_idx.shape).reshape(-1)
                    true_dir = true_dir[good]
                    pred_dir = pred_dir[good]
                dir_acc = float(accuracy_score(true_dir, pred_dir))
                prec, rec, f1, _ = precision_recall_fscore_support(
                    true_dir, pred_dir, average='macro', zero_division=0,
                )
                run_result['direction'] = {
                    'accuracy': dir_acc,
                    'precision': float(prec),
                    'recall': float(rec),
                    'f1': float(f1),
                }
        else:
            run_result = compute_run_test_metrics(
                y_true_use, y_pred_use, ("slope", "duration"),
                slope_metric_name="slope",
            )
        run_metrics.append(run_result)

        # Keep artifacts from last run for plotting continuous joined trends
        if run_idx == nruns - 1:
            last_run_artifacts = {
                'y_true_use': y_true_use,
                'y_pred_use': y_pred_use,
                'history': history,
                'best_step': best_step,
                'refit_meta': refit_meta,
                # Extra artifacts for dir_mag CSV saving
                'dir_logits': (y_pred_dir_logits if slope_mode == 'dir_mag' else None),
                'dir_true_idx': (y_true_dir_idx if slope_mode == 'dir_mag' else None),
                'mag_true': (y_true_mag if slope_mode == 'dir_mag' else None),
                'dur_true': (y_true_dur if slope_mode == 'dir_mag' else None),
                'mag_pred': (y_pred_mag if slope_mode == 'dir_mag' else None),
                'dur_pred': (y_pred_dur if slope_mode == 'dir_mag' else None)
            }

    test_stats = aggregate_run_metrics(run_metrics)

    def _aggregate_trainval(stats_runs):
        result = {m: {} for m in ('rmse', 'mae', 'smape')}
        for metric in result:
            for output_name in ('slope', 'duration'):
                values = [float(run[metric][output_name]) for run in stats_runs]
                result[metric][output_name] = (
                    float(np.mean(values)) if values else 0.0,
                    0.0 if len(values) <= 1 else float(np.std(values, ddof=0)),
                )
        return result

    # Across-run statistics of per-run WF-step means (never WF-step dispersion).
    train_stats = _aggregate_trainval(train_stats_runs)
    val_stats = _aggregate_trainval(val_stats_runs)

    # Use last run history for learning curve plots as before
    history = last_run_artifacts.get('history', histories[-1] if len(histories) > 0 else [])
    best_step = last_run_artifacts.get('best_step', None)
    y_true = last_run_artifacts.get('y_true_use', None)
    y_pred = last_run_artifacts.get('y_pred_use', None)
    # h=0 slice for scalar debug prints only; plots/CSVs use full horizon via trend_plotter.
    y_true_h0 = y_true[:, 0, :] if y_true is not None and getattr(y_true, 'ndim', 0) == 3 else y_true
    y_pred_h0 = y_pred[:, 0, :] if y_pred is not None and getattr(y_pred, 'ndim', 0) == 3 else y_pred

    print(f"\nWalk-Forward Results Summary:")
    print(f"  Total steps completed: {len(history)}")
    print(f"  Best model found at step: {best_step}")
    print(f"  Final training percentage: {history[-1]['train_percent']:.1f}%")
    print(f"  Validation window percentage: {history[-1]['val_percent']:.1f}%")
    print(f"  Checkpoint epoch per step: {[int(h.get('best_epoch', -1)) + 1 for h in history]}")

    # y_true_h0 / y_pred_h0: first horizon step for debug prints
    if y_true_h0 is not None and y_pred_h0 is not None:
        print("\n" + "="*60)
        print("RAW TEST DATA SCALE INFORMATION (DNN)")
        print("="*60)
        print(f"Data shape: y_true {y_true.shape}, y_pred {y_pred.shape}")
        
        print(f"\nSlope (h=0, y_true[:, 0]):")
        slope_true = y_true_h0[:, 0]
        slope_pred = y_pred_h0[:, 0]
        print(f"  Range: [{slope_true.min():.4f}, {slope_true.max():.4f}]")
        print(f"  Mean: {slope_true.mean():.4f}, Std: {slope_true.std():.4f}")
        print(f"  First 5 values: {slope_true[:5]}")
        print(f"  First 5 predictions: {slope_pred[:5]}")
        
        print(f"\nDuration (h=0, y_true[:, 1]):")
        duration_true = y_true_h0[:, 1]
        duration_pred = y_pred_h0[:, 1]
        print(f"  Range: [{duration_true.min():.4f}, {duration_true.max():.4f}]")
        print(f"  Mean: {duration_true.mean():.4f}, Std: {duration_true.std():.4f}")
        print(f"  First 5 values: {duration_true[:5]}")
        print(f"  First 5 predictions: {duration_pred[:5]}")
        
        # Show sMAPE calculation example (symmetric denominator)
        print(f"\nsMAPE calculation example (first 5 samples):")
        for i in range(min(5, len(slope_true))):
            slope_smape_i = smape(np.array([slope_true[i]]), np.array([slope_pred[i]]))
            duration_smape_i = smape(np.array([duration_true[i]]), np.array([duration_pred[i]]))
            print(f"  Sample {i+1}: Slope sMAPE = {slope_smape_i:.2f}%, Duration sMAPE = {duration_smape_i:.2f}%")
        print("="*60)
    
    end_train_time = time.time()
    elapsed_time = end_train_time - start_train_time
    print(f"\nTotal training and evaluation time: {elapsed_time:.2f} seconds")
    
    # Unified plots + prediction CSVs (horizon-adaptive)
    if save and y_true is not None and y_pred is not None:
        start_val = 0.0
        dir_mag_extras = {}
        if slope_mode == 'dir_mag':
            dl = last_run_artifacts.get('dir_logits')
            if dl is not None:
                dir_mag_extras['dir_pred_idx'] = np.argmax(dl, axis=-1)
            for k_src, k_dst in (
                ('dir_true_idx', 'dir_true_idx'),
                ('mag_true', 'mag_true_deg'),
                ('dur_true', 'dur_true'),
                ('mag_pred', 'mag_pred_deg'),
                ('dur_pred', 'dur_pred'),
            ):
                v = last_run_artifacts.get(k_src)
                if v is not None:
                    dir_mag_extras[k_dst] = v
        plot_cfg = {
            'slope_mode': slope_mode,
            'extras': extras,
            'learning_out_dir': train_val_plot_dir,
            'learning_fname_prefix': artifact_stem,
            'learning_title_prefix': f'{algorithm.upper()}',
            'pred_out_dir': dnn_prediction_dir(slope_mode, algorithm, feature, selected_node),
            'pred_base_filename': artifact_stem,
            'dir_mag_extras': dir_mag_extras,
            'ticker_single': selected_node,
            'continuous_start_val': start_val,
            'continuous_out_path': os.path.join(
                dnn_forecast_plot_dir(slope_mode, algorithm, feature, selected_node),
                f"{artifact_stem}_continuous_first100.png",
            ),
            'continuous_title': (
                f'Test Set: Continuous Trend (True vs Predicted)\n{dataset} - {feature} - '
                f'{algorithm.upper()} - Ticker={selected_node} - err={error_label} ({segmentation_method})'
            ),
        }
        run_all_trend_plots('dnn', save, y_true, y_pred, history, params, plot_cfg)

    # Build the final table from scalar run metrics. No test-sample bands are
    # retained in the schema; all std values describe variation across runs.
    def _stat(output_name, metric):
        return test_stats.get(output_name, {}).get(metric, {'mean': 0.0, 'std': 0.0})

    columns = [
        'segmentation_method', 'segment_manifest', 's_common', 'per_ticker_error',
        'reporting_scope', 'nruns_aggregated', 'Output',
        'Test RMSE mean', 'Test RMSE std',
        'Test sMAPE mean (%)', 'Test sMAPE std (%)',
        'Test MAE mean', 'Test MAE std',
        'TVR mean', 'TVR std', 'SVR mean', 'SVR std',
        'Accuracy mean', 'Accuracy std', 'Precision mean', 'Precision std',
        'Recall mean', 'Recall std', 'F1 mean', 'F1 std',
        'Mean Train RMSE', 'Std Train RMSE',
        'Mean Train sMAPE (%)', 'Std Train sMAPE (%)',
        'Mean Train MAE', 'Std Train MAE',
        'Mean Val RMSE', 'Std Val RMSE',
        'Mean Val sMAPE (%)', 'Std Val sMAPE (%)',
        'Mean Val MAE', 'Std Val MAE',
        'Elapsed Time (s)',
    ]
    output_rows = (
        ['direction', 'magnitude', 'duration', 'signed_slope']
        if slope_mode == 'dir_mag' else ['slope', 'duration']
    )
    data = []
    for output_name in output_rows:
        is_direction = output_name == 'direction'
        is_slope = output_name in ('slope', 'signed_slope')
        has_trainval = slope_mode != 'dir_mag' and output_name in outputs
        regression = [
            _stat(output_name, 'rmse')['mean'], _stat(output_name, 'rmse')['std'],
            _stat(output_name, 'smape')['mean'], _stat(output_name, 'smape')['std'],
            _stat(output_name, 'mae')['mean'], _stat(output_name, 'mae')['std'],
        ] if not is_direction else [None] * 6
        slope_ratios = [
            _stat(output_name, 'tvr')['mean'], _stat(output_name, 'tvr')['std'],
            _stat(output_name, 'svr')['mean'], _stat(output_name, 'svr')['std'],
        ] if is_slope else [None] * 4
        direction = [
            _stat('direction', 'accuracy')['mean'], _stat('direction', 'accuracy')['std'],
            _stat('direction', 'precision')['mean'], _stat('direction', 'precision')['std'],
            _stat('direction', 'recall')['mean'], _stat('direction', 'recall')['std'],
            _stat('direction', 'f1')['mean'], _stat('direction', 'f1')['std'],
        ] if is_direction else [None] * 8
        trainval = [
            train_stats['rmse'][output_name][0], train_stats['rmse'][output_name][1],
            train_stats['smape'][output_name][0], train_stats['smape'][output_name][1],
            train_stats['mae'][output_name][0], train_stats['mae'][output_name][1],
            val_stats['rmse'][output_name][0], val_stats['rmse'][output_name][1],
            val_stats['smape'][output_name][0], val_stats['smape'][output_name][1],
            val_stats['mae'][output_name][0], val_stats['mae'][output_name][1],
        ] if has_trainval else [None] * 12
        data.append([
            segmentation_method, manifest_name, int(manifest['s_common']),
            float(pla_error), 'mean_std_across_independent_training_runs',
            len(run_metrics), output_name,
        ] + regression + slope_ratios + direction + trainval + [elapsed_time])
    final_df = pd.DataFrame(data, columns=columns)
    
    # Print results in a more organized format
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print("NOTE: Train-only normalization is applied to inputs during walk-forward and test evaluation")
    print("="*80)
    
    def _fmt_metric(output_name, metric):
        value = _stat(output_name, metric)
        return f"{value['mean']:.4f} ± {value['std']:.4f}"

    if slope_mode == 'dir_mag':
        print("\nDIRECTION PREDICTION RESULTS (mean/std across runs):")
        print("-" * 50)
        print(f"  Accuracy: {_fmt_metric('direction', 'accuracy')}")
        print(f"  Precision (macro): {_fmt_metric('direction', 'precision')}")
        print(f"  Recall (macro): {_fmt_metric('direction', 'recall')}")
        print(f"  F1 (macro): {_fmt_metric('direction', 'f1')}")
        print("\nMAGNITUDE PREDICTION RESULTS (mean/std across runs):")
        print("-" * 50)
        print(f"  RMSE: {_fmt_metric('magnitude', 'rmse')}")
        print(f"  sMAPE (%): {_fmt_metric('magnitude', 'smape')}")
        print(f"  MAE:  {_fmt_metric('magnitude', 'mae')}")
        print("\nDURATION PREDICTION RESULTS (mean/std across runs):")
        print("-" * 50)
        print(f"  RMSE: {_fmt_metric('duration', 'rmse')}")
        print(f"  sMAPE (%): {_fmt_metric('duration', 'smape')}")
        print(f"  MAE:  {_fmt_metric('duration', 'mae')}")
        print("\nSIGNED SLOPE (RECONSTRUCTED) RESULTS (mean/std across runs):")
        print("-" * 50)
        print(f"  RMSE: {_fmt_metric('signed_slope', 'rmse')}")
        print(f"  sMAPE (%): {_fmt_metric('signed_slope', 'smape')}")
        print(f"  MAE:  {_fmt_metric('signed_slope', 'mae')}")
        print(f"  TVR:  {_fmt_metric('signed_slope', 'tvr')}")
        print(f"  SVR:  {_fmt_metric('signed_slope', 'svr')}")
    else:
        for o_idx, o in enumerate(outputs):
            print(f"\n{o.upper()} PREDICTION RESULTS:")
            print("-" * 50)
            print("TEST RESULTS (mean/std across runs):")
            print(f"  RMSE: {_fmt_metric(o, 'rmse')}")
            print(f"  sMAPE (%): {_fmt_metric(o, 'smape')}")
            print(f"  MAE:  {_fmt_metric(o, 'mae')}")
            if o == 'slope':
                print(f"  TVR:  {_fmt_metric(o, 'tvr')}")
                print(f"  SVR:  {_fmt_metric(o, 'svr')}")
            print(f"TRAIN RESULTS:")
            print(f"  RMSE: {train_stats['rmse'][o][0]:.4f} ± {train_stats['rmse'][o][1]:.4f}")
            print(f"  sMAPE (%): {train_stats['smape'][o][0]:.4f} ± {train_stats['smape'][o][1]:.4f}")
            print(f"  MAE:  {train_stats['mae'][o][0]:.4f} ± {train_stats['mae'][o][1]:.4f}")
            print(f"VAL RESULTS:")
            print(f"  RMSE: {val_stats['rmse'][o][0]:.4f} ± {val_stats['rmse'][o][1]:.4f}")
            print(f"  sMAPE (%): {val_stats['smape'][o][0]:.4f} ± {val_stats['smape'][o][1]:.4f}")
            print(f"  MAE:  {val_stats['mae'][o][0]:.4f} ± {val_stats['mae'][o][1]:.4f}")
    
    print(f"\n" + "="*80)
    print(f"TOTAL TRAINING TIME: {elapsed_time:.2f} seconds")
    print("="*80)
    
    # Also print the DataFrame for detailed view
    print("\nDetailed Results Table:")
    print(final_df)
    
    if save:
        filename = f"dnn_results_{artifact_stem}_started_at_{start_time}.csv"
        out_dir = dnn_results_dir(slope_mode, algorithm, feature, selected_node, output=output)
        makedirs(out_dir, exist_ok=True)
        final_df.to_csv(path.join(out_dir, filename))
        print(f"Results saved to: {path.join(out_dir, filename)}")

    # Per-ticker memory cleanup (the parent loop performs a final cleanup too).
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    # Return scalar metrics for each run so the parent can preserve run alignment.
    return {
        'ticker': selected_node,
        'run_metrics': run_metrics,
        'slope_mode': slope_mode,
        'elapsed_time': elapsed_time,
        'outputs': outputs,
        'window_size': win,
        'horizon': horizon,
    }

if __name__ == '__main__':
    main()
