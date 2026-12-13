"""
Grid-only helpers: run a single walk-forward trial in a fresh subprocess.

Used for STGAT (PyG/torch_scatter) so one CUDA illegal-access does not poison
later grid trials. Normal (non-grid) training never imports this path.
"""
import multiprocessing as mp


def run_grid_walkforward_score(payload):
    """Execute one grid walk-forward trial; return avg best val loss (inf on failure)."""
    import numpy as np
    from common.seeding import seed_everything
    from stgnn.evaluation.stgnn_walkforward import walk_forward_dual_output_validation
    from stgnn.run.stgnn_main import build_stgnn_model_factory

    seed_everything(
        payload.get('seed'),
        deterministic=bool(payload.get('deterministic', True)),
        strict_torch_deterministic=bool(payload.get('strict_deterministic', True)),
        verbose=False,
    )
    from common.cuda_device import configure_cuda_runtime
    if str(payload.get('device', '')).startswith('cuda'):
        configure_cuda_runtime(
            deterministic=bool(payload.get('deterministic', True)),
        )
    build_cls = build_stgnn_model_factory(payload['algorithm'], payload['model_params'])
    X = np.asarray(payload['X_trainval'], dtype=np.float32)
    Y = np.asarray(payload['Y_trainval'], dtype=np.float32)
    tmp = payload['trial_params']

    history, _, _ = walk_forward_dual_output_validation(
        build_cls,
        X,
        Y,
        train_percent=payload['train_percent'],
        val_percent=payload['val_percent'],
        batch_size=tmp.get('batch_size', payload.get('batch_size', 256)),
        max_iters=None,
        save_path=payload['checkpoint_dir'],
        device=payload['device'],
        n_epochs=tmp.get('n_epochs', payload.get('n_epochs', 50)),
        learning_rate=tmp.get('learning_rate', payload.get('learning_rate', 1e-3)),
        slope_weight=payload['slope_weight'],
        duration_weight=payload['duration_weight'],
        huber_delta_slope_deg=payload.get('huber_delta_slope_deg', 10),
        early_stopping_patience=payload['early_stopping_patience'],
        min_delta=payload['min_delta'],
        verbose=bool(payload.get('verbose', True)),
        save_plots=False,
        weight_decay=tmp.get('weight_decay', payload.get('weight_decay', 0.0)),
        plots_save_path=payload.get('plots_save_path'),
        normalization_info=payload.get('normalization_info'),
        error_label=payload.get('error_label'),
        seed=payload.get('seed'),
        run_tag=payload.get('run_tag'),
        artifact_stem=payload.get('artifact_stem'),
        anchor_idx=payload.get('anchor_idx'),
        target_end_idx=payload.get('target_end_idx'),
        target_mask=payload.get('target_mask'),
        listed_count=payload.get('listed_count'),
        line_count=payload.get('line_count'),
        target_context=payload.get('target_context'),
    )
    if len(history) == 0:
        return float('inf')
    return float(np.mean([h.get('best_val_loss', np.inf) for h in history]))


def _grid_trial_subprocess_target(result_queue, payload):
    try:
        score = run_grid_walkforward_score(payload)
        result_queue.put(('ok', score))
    except Exception as exc:
        result_queue.put(('err', exc))


def spawn_grid_walkforward_trial(payload):
    """
    Run one grid trial in a spawned subprocess with a fresh CUDA context.
    Returns (score, error_or_none).
    """
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    proc = ctx.Process(target=_grid_trial_subprocess_target, args=(result_queue, payload))
    proc.start()
    proc.join()
    if not result_queue.empty():
        status, value = result_queue.get()
        if status == 'ok':
            return float(value), None
        return float('inf'), value
    if proc.exitcode not in (0, None):
        return float('inf'), RuntimeError(
            f"Grid trial subprocess exited with code {proc.exitcode}"
        )
    return float('inf'), RuntimeError("Grid trial subprocess produced no result")
