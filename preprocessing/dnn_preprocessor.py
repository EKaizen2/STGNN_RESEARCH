import os
import pickle
from typing import Any, Dict, Optional, Union

import numpy as np

from datasets.loader import CAUSAL_FILL_VERSION
from evaluation.path_layout import dnn_processed_basename
from preprocessing.calendar_dataset import ticker_in_study_panel
from preprocessing.feature_mode import normalize_feature_mode
from preprocessing.segment_calibration import (
    resolve_segment_manifest,
    dnn_manifest_error_label,
)
from stgnn.preprocessing.stgnn_preprocessor import to_stgnn_supervise


def to_dnn_supervise(
    raw_data=None,
    feature_type='trend',
    window_size=21,
    save_dir='processed_data',
    segmentation_method='bottomup',
    selected_node=None,
    feature_mode: str = 'eng',
    slope_mode: str = 'signed',
    uniform_threshold_deg: float = 1.0,
    horizon: int = 1,
    engineered_only: Optional[bool] = None,
    segment_manifest: Optional[Union[str, Dict[str, Any]]] = None,
    train_percent=None,
    val_percent=None,
):
    """
    Preprocess data for DNN models using segment-based windows (mirrors STGNN pipeline).

    Per-ticker PLA error is calibrated on the first 50% of that stock's development closes.
    Membership is the calendar-anchor study panel (same names as STGNN).
    """
    if raw_data is None:
        raise ValueError("raw_data must be provided")
    if not isinstance(raw_data, dict):
        raise ValueError("raw_data must be a dict of per-ticker DataFrames")
    if engineered_only is not None:
        feature_mode = 'eng' if engineered_only else 'csv'
    feature_mode = normalize_feature_mode(feature_mode)

    manifest, manifest_path, manifest_name = resolve_segment_manifest(segment_manifest)
    if manifest.get('segmentation_method'):
        segmentation_method = manifest['segmentation_method']

    available_nodes = list(raw_data.keys())
    if selected_node is None:
        selected_node = sorted(available_nodes)[0]
    try:
        print(f"[DNN PREPROCESS] Nodes available: {len(available_nodes)}. Selected node: {selected_node}")
    except Exception:
        pass
    if selected_node not in raw_data:
        raise KeyError(f"Selected node '{selected_node}' not present in raw_data")
    if not ticker_in_study_panel(selected_node, manifest_path):
        raise ValueError(
            f"Ticker '{selected_node}' is not in the calendar-anchor study panel."
        )

    print(f"[DNN PREPROCESS] Calendar anchor for {selected_node} | manifest={manifest_path}")
    node_df = raw_data[selected_node]
    single_raw = {selected_node: node_df}
    horizon = int(max(1, horizon))
    X_seg, Y_seg, stgnn_extras = to_stgnn_supervise(
        raw_data=single_raw,
        feature_type=feature_type,
        window_size=window_size,
        segmentation_method=segmentation_method,
        save_dir=None,
        feature_mode=feature_mode,
        slope_mode=slope_mode,
        uniform_threshold_deg=uniform_threshold_deg,
        horizon=horizon,
        segment_manifest=manifest,
        train_percent=train_percent,
        val_percent=val_percent,
    )
    if X_seg.ndim != 4 or X_seg.shape[1] != 1:
        raise ValueError("Unexpected calendar output shape for single-node DNN preprocessing")
    X = X_seg[:, 0].astype(np.float32)
    Y = Y_seg[:, 0].astype(np.float32)
    normalization_info = stgnn_extras.get('normalization_info', {'input_feature_dim': 0})
    pla_error = float(stgnn_extras['epsilon'][0])
    print(
        f"[DNN PREPROCESS] Fitted PLA epsilon for {selected_node}: {pla_error:.6g} "
        f"(scope={stgnn_extras.get('epsilon_scope')})"
    )

    try:
        print(
            f"[DNN PREPROCESS] Calendar windows: samples={X.shape[0]}, "
            f"window={window_size}, features={X.shape[-1]}"
        )
    except Exception:
        pass

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        processed_data = {
            'X': X,
            'Y': Y,
            'selected_node': selected_node,
            'feature_type': feature_type,
            'extras': {
                'normalization_info': normalization_info,
                'anchor_idx': stgnn_extras['anchor_idx'],
                'target_end_idx': stgnn_extras['target_end_idx'][:, 0],
                'target_mask': np.asarray(stgnn_extras['target_mask'])[:, 0],
                'holdout_start_idx': int(stgnn_extras['holdout_start_idx']),
                'calendar_end_idx': int(stgnn_extras['calendar_end_idx']),
                'alignment': 'calendar_anchor',
                'line_count': stgnn_extras['line_count'],
                'time_axis': stgnn_extras['time_axis'],
                'listed_count': np.asarray(stgnn_extras['listed_count']),
                'epsilon_scope': stgnn_extras.get('epsilon_scope'),
                'epsilon_fit_percent': stgnn_extras.get('epsilon_fit_percent'),
                'epsilon_duration_band': stgnn_extras.get('epsilon_duration_band'),
                'train_percent': stgnn_extras.get('train_percent'),
                'val_percent': stgnn_extras.get('val_percent'),
                'target_rebuild_version': stgnn_extras.get('target_rebuild_version'),
                'target_context': {
                    'close_matrix': np.asarray(
                        stgnn_extras['target_context']['close_matrix']
                    )[:, 0],
                    'epsilon': np.asarray(
                        stgnn_extras['target_context']['epsilon']
                    )[:1],
                    'segmentation_method': stgnn_extras['target_context'][
                        'segmentation_method'
                    ],
                    'horizon': int(stgnn_extras['target_context']['horizon']),
                },
            },
            'metadata': {
                'node_name': selected_node,
                'num_features': X.shape[-1],
                'window_size': window_size,
                'num_samples': X.shape[0],
                'segmentation_method': segmentation_method,
                'feature_type': feature_type,
                'alignment': 'calendar_anchor',
                'time_axis': stgnn_extras['time_axis'],
                'epsilon_scope': stgnn_extras.get('epsilon_scope'),
                'epsilon_fit_percent': stgnn_extras.get('epsilon_fit_percent'),
                'epsilon_duration_band': stgnn_extras.get('epsilon_duration_band'),
                'causal_fill_version': CAUSAL_FILL_VERSION,
                'target_rebuild_version': stgnn_extras.get('target_rebuild_version'),
                'processing_notes': (
                    f'Calendar anchor. Input is the {int(window_size)} trading days ending at t. '
                    'Trend and point+trend sequences are the PLA lines inside that window. '
                    'Target is the next full trend line after t.'
                ),
                'slope_metric': 'angle_deg',
                'slope_mode': slope_mode,
                'uniform_threshold_deg': uniform_threshold_deg,
                'feature_mode': feature_mode,
                'horizon': horizon,
                'feature_names': list(node_df.columns),
                'timeline': 'calendar',
                'normalization_info': normalization_info,
                'segment_manifest': manifest_name,
                'per_ticker_error': float(pla_error),
            }
        }
        err_label = dnn_manifest_error_label(manifest, selected_node, manifest_path)
        save_path = os.path.join(
            save_dir,
            dnn_processed_basename(
                selected_node, feature_type, segmentation_method, err_label,
                slope_mode, feature_mode, window_size, horizon,
            ),
        )
        with open(save_path, 'wb') as f:
            pickle.dump(processed_data, f)
        print(f"[DNN PREPROCESS] Saved cache: {save_path}")

    return X, Y
