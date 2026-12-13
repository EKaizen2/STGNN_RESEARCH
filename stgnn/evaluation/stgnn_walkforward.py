import torch
import numpy as np
import copy
import os
import matplotlib.pyplot as plt
from evaluation.horizon_metrics import epoch_slope_duration_vectors, masked_pair
from stgnn.utils.stgnn_utils import (
    compute_window_normalization_stats,
    apply_window_normalization,
)
from evaluation.walkforward_loss import (
    DEFAULT_HUBER_DELTA_SLOPE_DEG,
    compute_head_scales_from_train,
    describe_head_scales,
    dual_output_training_loss,
    weighted_val_rmse_stop_metric,
)
from common.cuda_device import (
    adam_step_if_ready,
    cuda_memory_mb,
    place_module_on_device,
    release_cuda_module,
    scaled_backward,
    stgnn_accum_plan,
)


def get_gpu_memory_usage():
    """Get current GPU memory usage in MB."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        cached = torch.cuda.memory_reserved() / 1024**2
        return allocated, cached
    return 0, 0


def safe_memory_cleanup():
    """Perform safe memory cleanup that doesn't interfere with training."""
    _safe_cuda_op(torch.cuda.empty_cache)


def is_cuda_oom_error(exc):
    """Return True when *exc* is a CUDA out-of-memory failure."""
    if torch.cuda.is_available():
        oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_type is not None and isinstance(exc, oom_type):
            return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error: out of memory" in msg
    return False


def is_cudnn_workspace_error(exc):
    """cuDNN often reports this when GPU memory/workspace is exhausted."""
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "unable to find a valid cudnn algorithm" in msg
    return False


def is_cuda_recoverable_error(exc):
    """Return True for CUDA failures where cleanup/grid skip should not crash the run."""
    if is_cuda_oom_error(exc):
        return True
    if is_cudnn_workspace_error(exc):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "cuda error" in msg:
            return True
    return False


def _min_walkforward_batch_size():
    return 1


def _safe_cuda_op(fn, *args, **kwargs):
    """Run a CUDA op; swallow recoverable CUDA errors during recovery cleanup."""
    if not torch.cuda.is_available():
        return
    try:
        fn(*args, **kwargs)
    except RuntimeError as exc:
        if not is_cuda_recoverable_error(exc):
            raise


def comprehensive_memory_cleanup(aggressive=False):
    """Perform memory cleanup after training/grid trials (aggressive after OOM).

    Must not raise: after OOM, ``torch.cuda.synchronize()`` can itself fail.
    """
    import gc

    gc.collect()
    if not torch.cuda.is_available():
        return

    if aggressive:
        for _ in range(2):
            gc.collect()
            _safe_cuda_op(torch.cuda.empty_cache)
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            _safe_cuda_op(ipc_collect)
    else:
        _safe_cuda_op(torch.cuda.synchronize)
        _safe_cuda_op(torch.cuda.empty_cache)

    _safe_cuda_op(torch.cuda.reset_peak_memory_stats)


def release_walkforward_step_gpu(
    model=None,
    optimizer=None,
    x_train=None,
    y_train=None,
    x_val=None,
    y_val=None,
    train_loader=None,
    val_loader=None,
):
    """Drop per-step walk-forward GPU references (safe to call after OOM).

    Weights that must survive are already copied to CPU (``_state_dict_cpu``)
    before this runs. The live CUDA module is moved off-device so the caching
    allocator actually returns VRAM before the next step.
    """
    release_cuda_module(model)
    for obj in (optimizer, x_train, y_train, x_val, y_val, train_loader, val_loader):
        if obj is not None:
            try:
                del obj
            except Exception:
                pass
    comprehensive_memory_cleanup(aggressive=True)


def _state_dict_cpu(model):
    """Copy model weights to CPU (avoid keeping GPU tensors in checkpoints)."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _warmup_lazy_model_modules(model, sample_shape):
    """
    Run a dummy forward so models with lazy-init layers (e.g. ASTGCN attention)
    register all parameters before load_state_dict.
    sample_shape: (N, W, F) matching training tensors X[..., :, :, :].
    """
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros((1,) + tuple(sample_shape), device=device)
        model(dummy)


def _load_state_dict_to_model(model, state_dict, sample_shape=None):
    """Load a (possibly CPU-resident) state dict onto *model* without changing values."""
    if state_dict is None:
        return
    if sample_shape is not None:
        _warmup_lazy_model_modules(model, sample_shape)
    device = next(model.parameters()).device
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})


def visualize_walkforward_process(history, save_path="plots/stgnn/train_val/", save=True, error_label=None, file_stem=None):
    """
    Visualize the walk-forward validation process.

    Args:
        history: List of dictionaries containing step-wise metrics
        save_path: Directory to save plots
        save: Whether to save plots to disk (True) or display on screen (False)
        error_label: Optional error threshold label for filename (error in filename only, not path)
    """
    if save:
        os.makedirs(save_path, exist_ok=True)

    steps = [h['step'] for h in history]
    train_sizes = [h['train_size'] for h in history]
    train_percents = [h['train_percent'] for h in history]
    val_losses = [h['best_val_loss'] for h in history]

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(steps, train_sizes, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('Walk-Forward Step')
    plt.ylabel('Training Set Size')
    plt.title('Training Set Size Progression')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 2)
    plt.plot(steps, train_percents, 'g-o', linewidth=2, markersize=6)
    plt.xlabel('Walk-Forward Step')
    plt.ylabel('Training Set Percentage (%)')
    plt.title('Training Set Percentage Progression')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 3)
    plt.plot(steps, val_losses, 'r-o', linewidth=2, markersize=6)
    plt.xlabel('Walk-Forward Step')
    plt.ylabel('Best validation stop metric')
    plt.title('Validation Stop Metric Progression')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 4)
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    line1 = ax1.plot(steps, train_percents, 'b-o', linewidth=2, markersize=6, label='Train %')
    line2 = ax2.plot(steps, val_losses, 'r-s', linewidth=2, markersize=6, label='Val stop')

    ax1.set_xlabel('Walk-Forward Step')
    ax1.set_ylabel('Training Set Percentage (%)', color='b')
    ax2.set_ylabel('Validation stop metric', color='r')
    ax1.set_title('Walk-Forward Process Overview')
    ax1.grid(True, alpha=0.3)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    plt.tight_layout()
    if save:
        if file_stem:
            fname = f"{file_stem}_walkforward_process.png"
        elif error_label:
            fname = f"walkforward_process_err{error_label}.png"
        else:
            fname = "walkforward_process.png"
        plt.savefig(os.path.join(save_path, fname), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
        plt.close()


def walk_forward_dual_output_validation(
    model_class, X, Y,
    train_percent, val_percent,
    batch_size=32, max_iters=None,
    save_path="./models/", device='cpu',
    n_epochs=10, learning_rate=1e-3,
    *,
    slope_weight, duration_weight,
    huber_delta_slope_deg=DEFAULT_HUBER_DELTA_SLOPE_DEG,
    early_stopping_patience=50, min_delta=0.001,
    verbose=True, save_plots=True, weight_decay=0.0,
    warm_start=True,
    plots_subdir: str = "gwn",
    plots_save_path: str = None,
    normalization_info=None,
    error_label=None,
    seed=None,
    run_tag=None,
    anchor_idx=None,
    target_end_idx=None,
    target_mask=None,
    coverage_min=32,
    line_count=None,
    listed_count=None,
    target_context=None,
    artifact_stem=None,
):
    """
    Percentage-based expanding window walk-forward validation for dual-output STGNN model.

    Args:
        model_class: Model class constructor (must output [slope, duration])
        X: Input features of shape (T, N, W, F)
        Y: Target values of shape (T, N, 2) → outputs are [slope, duration]
        train_percent: Initial training percentage of the development region
        val_percent: Validation window percentage
        batch_size: Batch size for DataLoader
        max_iters: Maximum number of walk-forward steps (None for auto-calculate)
        save_path: Directory to save model checkpoints
        device: 'cpu' or 'cuda'
        n_epochs: Number of epochs per split
        learning_rate: Learning rate for optimizer
        slope_weight: Share of the loss and stop metric given to slope
        duration_weight: Share of the loss and stop metric given to duration
        huber_delta_slope_deg: Huber delta in degrees for slope/magnitude head (default: 10)
        early_stopping_patience: Number of epochs to wait before early stopping
        min_delta: Minimum improvement on the validation stop metric
        verbose: Whether to print progress information
        save_plots: Whether to save walk-forward visualization plots

    Returns:
        history: List of training/validation metrics for all steps
        best_model: Best model from all steps (not just last step)
        best_step: Step number of the best model
    """
    if save_path:
        os.makedirs(save_path, exist_ok=True)
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    T, N, W, F = X.shape
    requested_batch = max(1, int(batch_size))
    micro_batch, accum_steps, effective_batch = stgnn_accum_plan(requested_batch, W, N)
    batch_size = int(micro_batch)
    norm_feature_dim = 0
    if normalization_info:
        norm_feature_dim = int(normalization_info.get('input_feature_dim', 0) or 0)

    from preprocessing.calendar_dataset import resolve_walkforward_split
    train_percent, val_percent = resolve_walkforward_split(train_percent, val_percent)
    train_window = int(T * train_percent / 100)
    val_window = int(T * val_percent / 100)
    if train_window < 1 or val_window < 1:
        raise ValueError(
            f"train_percent={train_percent:g} and val_percent={val_percent:g} "
            f"need at least one sample each; got train={train_window} val={val_window} of {T}"
        )

    if max_iters is None:
        full_steps = (T - train_window) // val_window
        max_iters = max(1, full_steps)

    if max_iters < 2:
        raise ValueError(
            "Walk-forward configuration yields fewer than 2 steps. "
            "The enforced rule requires selecting from steps >= 2. "
            "Adjust train/val percentages or ensure sufficient samples."
        )

    if verbose:
        print("Walk-Forward Configuration:")
        print(f"  Total samples: {T}")
        print(f"  Initial train window: {train_window} samples ({train_percent}%)")
        print(f"  Validation window: {val_window} samples ({val_percent}%)")
        print(f"  Max iterations: {max_iters}")
        if max_iters > 1:
            expected_final_train = train_window + (max_iters - 1) * val_window
        else:
            expected_final_train = train_window
        print(f"  Expected final train size: {expected_final_train} samples ({expected_final_train/T*100:.1f}%)")
        used = min(expected_final_train + val_window, T)
        print(f"  Data utilization: Will use {used} out of {T} samples ({used/T*100:.1f}%)")
        print(f"  Loss shares: slope={slope_weight} | duration={duration_weight}")
        print("  Checkpoint/early-stop: weighted validation RMSE, each divided by its train σ")
        if micro_batch != requested_batch:
            print(
                f"  GPU micro-batch: {micro_batch} | Adam effective batch: {effective_batch} "
                f"(accumulate {accum_steps} micro-batches) | W={W}, N={N}"
            )
        else:
            print(f"  GPU batch size: {micro_batch}")
        alloc_mb, reserved_mb = cuda_memory_mb()
        print(f"  CUDA memory before steps: allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB")

    history = []
    best_model = None
    best_val_loss = float('inf')
    best_step = 0
    best_model_state = None

    prev_best_state = None
    for step in range(max_iters):
        if verbose:
            print(f"\n=== Walk-Forward Step {step+1}/{max_iters} ===")

        current_train_size = train_window + step * val_window
        val_start = current_train_size
        val_end = min(val_start + val_window, T)
        if (val_end - val_start) < val_window:
            if verbose:
                print(
                    f"Step {step+1}: Remaining data {val_end - val_start} "
                    f"< required validation window {val_window}. Stopping."
                )
            break
        if val_start >= T:
            if verbose:
                print(f"Step {step+1}: No more data available. Stopping.")
            break

        model = optimizer = train_loader = val_loader = None
        x_train = y_train = x_val = y_val = None
        try:
            x_train_np = X[:current_train_size]
            y_train_np = Y[:current_train_size]
            x_val_np = X[val_start:val_end]
            y_val_np = Y[val_start:val_end]
            train_loss_mask = None
            val_loss_mask = None
            fold_embargo = None
            lc_train = None if line_count is None else np.asarray(line_count[:current_train_size])
            lc_val = None if line_count is None else np.asarray(line_count[val_start:val_end])
            if anchor_idx is not None and target_end_idx is not None and target_mask is not None:
                from preprocessing.calendar_dataset import (
                    embargo_days,
                    finished_target_mask,
                    fold_keep_mask,
                )
                train_wall = int(anchor_idx[current_train_size - 1])
                if target_context is not None:
                    from preprocessing.calendar_dataset import rebuild_targets_for_wall
                    y_train_np, te_tr, tm_tr = rebuild_targets_for_wall(
                        target_context["close_matrix"],
                        target_context["epsilon"],
                        anchor_idx[:current_train_size],
                        train_wall,
                        int(target_context["horizon"]),
                        target_context["segmentation_method"],
                        target_context.get("slope_mode", "signed"),
                        base_y=y_train_np,
                        base_target_end=target_end_idx[:current_train_size],
                        base_target_mask=target_mask[:current_train_size],
                    )
                else:
                    te_tr = target_end_idx[:current_train_size]
                    tm_tr = target_mask[:current_train_size]
                finished = finished_target_mask(te_tr, tm_tr, train_wall)
                from preprocessing.calendar_dataset import label_duration
                dur = label_duration(y_train_np)
                while finished.ndim > dur.ndim and finished.shape[-1] == 1:
                    finished = finished[..., 0]
                while dur.ndim > finished.ndim and dur.shape[-1] == 1:
                    dur = dur[..., 0]
                if dur.shape != finished.shape:
                    dur = np.broadcast_to(dur, finished.shape)
                durs = dur[finished]
                embargo = embargo_days(durs)
                fold_embargo = int(embargo)
                listed_tr = None if listed_count is None else np.asarray(listed_count)[:current_train_size]
                listed_va = None if listed_count is None else np.asarray(listed_count)[val_start:val_end]
                keep_tr = fold_keep_mask(
                    anchor_idx[:current_train_size], te_tr, tm_tr, train_wall, embargo, coverage_min,
                    listed_count=listed_tr,
                )
                val_wall = int(anchor_idx[val_end - 1])
                if target_context is not None:
                    y_val_np, te_va, tm_va = rebuild_targets_for_wall(
                        target_context["close_matrix"],
                        target_context["epsilon"],
                        anchor_idx[val_start:val_end],
                        val_wall,
                        int(target_context["horizon"]),
                        target_context["segmentation_method"],
                        target_context.get("slope_mode", "signed"),
                        base_y=y_val_np,
                        base_target_end=target_end_idx[val_start:val_end],
                        base_target_mask=target_mask[val_start:val_end],
                    )
                else:
                    te_va = target_end_idx[val_start:val_end]
                    tm_va = target_mask[val_start:val_end]
                keep_va = fold_keep_mask(
                    anchor_idx[val_start:val_end],
                    te_va,
                    tm_va,
                    val_wall,
                    embargo,
                    coverage_min,
                    listed_count=listed_va,
                )
                if int(keep_tr.sum()) == 0 or int(keep_va.sum()) == 0:
                    if verbose:
                        print(
                            f"Step {step+1}: train or val block is empty after the calendar rules. "
                            "Skipping this step."
                        )
                    continue
                x_train_np = x_train_np[keep_tr]
                y_train_np = y_train_np[keep_tr]
                x_val_np = x_val_np[keep_va]
                y_val_np = y_val_np[keep_va]
                if lc_train is not None:
                    lc_train = lc_train[keep_tr]
                    lc_val = lc_val[keep_va]
                train_loss_mask = finished_target_mask(te_tr, tm_tr, train_wall)[keep_tr]
                val_loss_mask = finished_target_mask(te_va, tm_va, val_wall)[keep_va]

            norm_mean, norm_std = compute_window_normalization_stats(
                x_train_np, norm_feature_dim, line_count=lc_train,
            )
            x_train = torch.tensor(
                apply_window_normalization(
                    x_train_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_train,
                ),
                dtype=torch.float32,
            )
            y_train = torch.tensor(y_train_np, dtype=torch.float32)
            x_val = torch.tensor(
                apply_window_normalization(
                    x_val_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_val,
                ),
                dtype=torch.float32,
            )
            y_val = torch.tensor(y_val_np, dtype=torch.float32)

            x_train = torch.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
            y_train = torch.nan_to_num(y_train, nan=0.0, posinf=0.0, neginf=0.0)
            x_val = torch.nan_to_num(x_val, nan=0.0, posinf=0.0, neginf=0.0)
            y_val = torch.nan_to_num(y_val, nan=0.0, posinf=0.0, neginf=0.0)

            if verbose:
                print(f"  Train: {x_train.shape[0]} samples ({x_train.shape[0]/T*100:.1f}%)")
                print(f"  Val: {x_val.shape[0]} samples ({x_val.shape[0]/T*100:.1f}%)")

            y_for_scale = y_train_np
            if train_loss_mask is not None:
                labelled = np.asarray(train_loss_mask) > 0
                y_for_scale = y_train_np[labelled]
            head_scales = compute_head_scales_from_train(y_for_scale, huber_delta_slope_deg)
            if verbose:
                print(describe_head_scales(head_scales, huber_delta_slope_deg))

            train_generator = None
            if seed is not None:
                train_generator = torch.Generator()
                train_generator.manual_seed(int(seed) + int(step))

            step_batch_size = int(micro_batch)
            min_step_batch = _min_walkforward_batch_size()
            step_completed = False
            step_skipped = False
            model = optimizer = train_loader = val_loader = None
            start_epoch = 0
            step_best_val_loss = float('inf')
            step_best_model_state = None
            step_best_epoch = -1
            patience_counter = 0
            epoch_metrics = {
                'train_rmse_slope': [], 'train_rmse_duration': [],
                'train_mae_slope': [], 'train_mae_duration': [],
                'train_smape_slope': [], 'train_smape_duration': [],
                'val_rmse_slope': [], 'val_rmse_duration': [],
                'val_mae_slope': [], 'val_mae_duration': [],
                'val_smape_slope': [], 'val_smape_duration': [],
                'train_loss': [], 'val_loss': [],
            }

            while not step_completed and not step_skipped:
                try:
                    from preprocessing.calendar_dataset import make_sequence_loader
                    train_mask_t = None
                    val_mask_t = None
                    if train_loss_mask is not None:
                        train_mask_t = torch.tensor(train_loss_mask.astype(np.float32))
                        val_mask_t = torch.tensor(val_loss_mask.astype(np.float32))
                    train_loader = make_sequence_loader(
                        x_train, y_train, train_mask_t, lc_train,
                        step_batch_size, True, train_generator,
                    )
                    val_loader = make_sequence_loader(
                        x_val, y_val, val_mask_t, lc_val,
                        step_batch_size, False, None,
                    )

                    safe_memory_cleanup()
                    model = place_module_on_device(model_class(), device)
                    if verbose:
                        print(f"  Model device: {next(model.parameters()).device}")
                    lazy_sample_shape = (N, W, F)
                    # Register lazy parameters (notably ASTGCN attention/Chebyshev
                    # weights) before constructing the optimizer. Otherwise the
                    # first-step optimizer silently omits parameters created by
                    # the first training forward pass.
                    _warmup_lazy_model_modules(model, lazy_sample_shape)
                    resume_this_step = step_best_model_state is not None
                    load_state = step_best_model_state if resume_this_step else (
                        prev_best_state if warm_start else None
                    )
                    if load_state is not None:
                        try:
                            _load_state_dict_to_model(model, load_state, sample_shape=lazy_sample_shape)
                            if verbose:
                                if resume_this_step:
                                    print(
                                        f"  Resume: CPU checkpoint at epoch {start_epoch} "
                                        f"(Adam moments reset; micro-batch={step_batch_size})"
                                    )
                                else:
                                    print("  Warm start: loaded previous step best weights")
                        except Exception:
                            if verbose:
                                print("  Weight load failed; starting this attempt fresh")
                    optimizer = torch.optim.Adam(
                        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
                    )
                    safe_memory_cleanup()
                    if verbose:
                        print(
                            f"  GPU micro-batch={step_batch_size} | "
                            f"Adam effective batch={effective_batch}"
                        )

                    for epoch in range(start_epoch, n_epochs):
                        model.train()
                        train_true = []
                        train_pred = []
                        train_losses = []
                        comp_sum = {
                            'train_slope_or_mag': 0.0,
                            'train_duration': 0.0,
                            'train_direction': 0.0,
                            'count': 0,
                        }

                        train_masks = []
                        optimizer.zero_grad(set_to_none=True)
                        samples_held = 0
                        n_train_batches = len(train_loader)
                        for bi, batch in enumerate(train_loader):
                            if len(batch) == 3:
                                x_batch, y_batch, m_batch = batch
                            else:
                                x_batch, y_batch = batch
                                m_batch = None
                            # Same tensors as a GPU-resident DataLoader; staged per batch to save memory.
                            x_batch = x_batch.to(device, non_blocking=True)
                            y_batch = y_batch.to(device, non_blocking=True)
                            if m_batch is not None:
                                m_batch = m_batch.to(device, non_blocking=True)
                            x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=0.0, neginf=0.0)
                            y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=0.0, neginf=0.0)
                            output = model(x_batch)
                            output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)

                            loss, parts = dual_output_training_loss(
                                output, y_batch, head_scales,
                                slope_weight, duration_weight, huber_delta_slope_deg,
                                mask=m_batch,
                            )
                            comp_sum['train_slope_or_mag'] = (
                                comp_sum['train_slope_or_mag'] + parts['slope_or_mag'].detach()
                            )
                            comp_sum['train_duration'] = (
                                comp_sum['train_duration'] + parts['duration'].detach()
                            )
                            if parts['direction'] is not None:
                                comp_sum['train_direction'] = (
                                    comp_sum['train_direction'] + parts['direction'].detach()
                                )

                            loss = torch.nan_to_num(loss, nan=0.0, posinf=1e6, neginf=1e6)
                            if step_batch_size < effective_batch:
                                samples_held += scaled_backward(
                                    loss, x_batch.size(0), effective_batch,
                                )
                                samples_held = adam_step_if_ready(
                                    optimizer, model.parameters(), samples_held,
                                    effective_batch, last=(bi == n_train_batches - 1),
                                )
                            else:
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), max_norm=5.0, error_if_nonfinite=False,
                                )
                                optimizer.step()
                                optimizer.zero_grad(set_to_none=True)

                            train_losses.append(loss.detach())
                            comp_sum['count'] += 1

                            if output.shape[-1] == 2 and y_batch.shape[-1] == 2:
                                train_true.append(y_batch.detach())
                                train_pred.append(output.detach())
                                if m_batch is not None:
                                    train_masks.append(m_batch.detach())
                            else:
                                with torch.no_grad():
                                    dir_true = (y_batch[..., 0] * 2.0 - 1.0).clamp(min=-1, max=1)
                                    mag_true = y_batch[..., 1]
                                    dur_true = y_batch[..., 2]
                                    slope_true_signed = dir_true * mag_true
                                    true_pair = torch.stack([slope_true_signed, dur_true], dim=-1)
                                    mag_p = output[..., 0]
                                    dur_p = output[..., 1]
                                    dir_idx = torch.argmax(output[..., 2:4], dim=-1)
                                    dir_sign = (dir_idx * 2.0 - 1.0).to(mag_p.dtype)
                                    slope_pred_signed = dir_sign * mag_p
                                    pred_pair = torch.stack([slope_pred_signed, dur_p], dim=-1)
                                train_true.append(true_pair.detach())
                                train_pred.append(pred_pair.detach())
                                if m_batch is not None:
                                    train_masks.append(m_batch.detach())

                        model.eval()
                        val_true = []
                        val_pred = []
                        val_losses = []
                        val_comp_sum = {
                            'val_slope_or_mag': 0.0,
                            'val_duration': 0.0,
                            'val_direction': 0.0,
                            'count': 0,
                        }

                        val_masks = []
                        with torch.no_grad():
                            for batch in val_loader:
                                if len(batch) == 3:
                                    x_batch, y_batch, m_batch = batch
                                else:
                                    x_batch, y_batch = batch
                                    m_batch = None
                                x_batch = x_batch.to(device, non_blocking=True)
                                y_batch = y_batch.to(device, non_blocking=True)
                                if m_batch is not None:
                                    m_batch = m_batch.to(device, non_blocking=True)
                                x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=0.0, neginf=0.0)
                                y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=0.0, neginf=0.0)
                                output = model(x_batch)
                                output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)

                                loss, parts = dual_output_training_loss(
                                    output, y_batch, head_scales,
                                    slope_weight, duration_weight, huber_delta_slope_deg,
                                    mask=m_batch,
                                )
                                val_comp_sum['val_slope_or_mag'] = (
                                    val_comp_sum['val_slope_or_mag'] + parts['slope_or_mag'].detach()
                                )
                                val_comp_sum['val_duration'] = (
                                    val_comp_sum['val_duration'] + parts['duration'].detach()
                                )
                                if parts['direction'] is not None:
                                    val_comp_sum['val_direction'] = (
                                        val_comp_sum['val_direction'] + parts['direction'].detach()
                                    )
                                val_losses.append(loss.detach())
                                val_comp_sum['count'] += 1

                                if output.shape[-1] == 2 and y_batch.shape[-1] == 2:
                                    val_true.append(y_batch.detach())
                                    val_pred.append(output.detach())
                                    if m_batch is not None:
                                        val_masks.append(m_batch.detach())
                                else:
                                    dir_true = (y_batch[..., 0] * 2.0 - 1.0).clamp(min=-1, max=1)
                                    mag_true = y_batch[..., 1]
                                    dur_true = y_batch[..., 2]
                                    slope_true_signed = dir_true * mag_true
                                    true_pair = torch.stack([slope_true_signed, dur_true], dim=-1)
                                    mag_p = output[..., 0]
                                    dur_p = output[..., 1]
                                    dir_idx = torch.argmax(output[..., 2:4], dim=-1)
                                    dir_sign = (dir_idx * 2.0 - 1.0).to(mag_p.dtype)
                                    slope_pred_signed = dir_sign * mag_p
                                    pred_pair = torch.stack([slope_pred_signed, dur_p], dim=-1)
                                    val_true.append(true_pair.detach())
                                    val_pred.append(pred_pair.detach())
                                    if m_batch is not None:
                                        val_masks.append(m_batch.detach())

                        train_true = torch.cat(train_true, dim=0).cpu().numpy()
                        train_pred = torch.cat(train_pred, dim=0).cpu().numpy()
                        val_true = torch.cat(val_true, dim=0).cpu().numpy()
                        val_pred = torch.cat(val_pred, dim=0).cpu().numpy()
                        if train_masks:
                            train_true, train_pred = masked_pair(
                                train_true, train_pred,
                                torch.cat(train_masks, dim=0).cpu().numpy(),
                            )
                        if val_masks:
                            val_true, val_pred = masked_pair(
                                val_true, val_pred,
                                torch.cat(val_masks, dim=0).cpu().numpy(),
                            )

                        (
                            train_rmse_slope, train_rmse_duration,
                            train_mae_slope, train_mae_duration,
                            train_smape_slope, train_smape_duration,
                        ) = epoch_slope_duration_vectors(train_true, train_pred)
                        (
                            val_rmse_slope, val_rmse_duration,
                            val_mae_slope, val_mae_duration,
                            val_smape_slope, val_smape_duration,
                        ) = epoch_slope_duration_vectors(val_true, val_pred)

                        epoch_metrics['train_rmse_slope'].append(train_rmse_slope)
                        epoch_metrics['train_rmse_duration'].append(train_rmse_duration)
                        epoch_metrics['train_mae_slope'].append(train_mae_slope)
                        epoch_metrics['train_mae_duration'].append(train_mae_duration)
                        epoch_metrics['train_smape_slope'].append(train_smape_slope)
                        epoch_metrics['train_smape_duration'].append(train_smape_duration)
                        epoch_metrics['val_rmse_slope'].append(val_rmse_slope)
                        epoch_metrics['val_rmse_duration'].append(val_rmse_duration)
                        epoch_metrics['val_mae_slope'].append(val_mae_slope)
                        epoch_metrics['val_mae_duration'].append(val_mae_duration)
                        epoch_metrics['val_smape_slope'].append(val_smape_slope)
                        epoch_metrics['val_smape_duration'].append(val_smape_duration)
                        mean_train_loss = float(torch.stack(train_losses).mean().item()) if train_losses else 0.0
                        mean_val_loss = float(torch.stack(val_losses).mean().item()) if val_losses else 0.0
                        epoch_metrics['train_loss'].append(mean_train_loss)
                        epoch_metrics['val_loss'].append(mean_val_loss)

                        val_rmse_slope_f = float(val_rmse_slope.item() if hasattr(val_rmse_slope, 'item') else val_rmse_slope)
                        val_rmse_duration_f = float(
                            val_rmse_duration.item() if hasattr(val_rmse_duration, 'item') else val_rmse_duration
                        )
                        current_val_stop = weighted_val_rmse_stop_metric(
                            val_rmse_slope_f, val_rmse_duration_f, slope_weight, duration_weight,
                            head_scales,
                        )
                        epoch_metrics.setdefault('val_stop_metric', []).append(current_val_stop)
                        if current_val_stop < step_best_val_loss - min_delta:
                            step_best_val_loss = current_val_stop
                            step_best_model_state = _state_dict_cpu(model)
                            step_best_epoch = int(epoch)
                            patience_counter = 0
                            improved = True
                        else:
                            patience_counter += 1
                            improved = False

                        if verbose:
                            trs = epoch_metrics['train_rmse_slope'][-1]
                            trd = epoch_metrics['train_rmse_duration'][-1]
                            best_mark = " *" if improved else ""
                            print(
                                f"  Epoch {epoch+1}/{n_epochs} | "
                                f"Train RMSE - Slope: {float(trs):.4f}, Duration: {float(trd):.4f} | "
                                f"Val RMSE - Slope: {val_rmse_slope_f:.4f}, Duration: {val_rmse_duration_f:.4f} | "
                                f"Train loss: {mean_train_loss:.6f} | Val loss: {mean_val_loss:.6f} | "
                                f"Val stop: {current_val_stop:.6f}{best_mark}"
                            )
                            if comp_sum['count'] > 0:
                                tr_s = float(comp_sum['train_slope_or_mag'] / comp_sum['count'])
                                tr_d = float(comp_sum['train_duration'] / comp_sum['count'])
                                if output.shape[-1] == 2:
                                    print(
                                        f"    Train loss components (avg): "
                                        f"slope={tr_s:.6f}, "
                                        f"dur={tr_d:.6f}"
                                    )
                                else:
                                    tr_dir = float(comp_sum['train_direction'] / comp_sum['count'])
                                    print(
                                        f"    Train loss components (avg): "
                                        f"dirCE={tr_dir:.6f}, "
                                        f"magHuber={tr_s:.6f}, "
                                        f"durMSE={tr_d:.6f}"
                                    )
                            if val_comp_sum['count'] > 0:
                                va_s = float(val_comp_sum['val_slope_or_mag'] / val_comp_sum['count'])
                                va_d = float(val_comp_sum['val_duration'] / val_comp_sum['count'])
                                if output.shape[-1] == 2:
                                    print(
                                        f"    Val loss components (avg): "
                                        f"slope={va_s:.6f}, "
                                        f"dur={va_d:.6f}"
                                    )
                                else:
                                    va_dir = float(val_comp_sum['val_direction'] / val_comp_sum['count'])
                                    print(
                                        f"    Val loss components (avg): "
                                        f"dirCE={va_dir:.6f}, "
                                        f"magHuber={va_s:.6f}, "
                                        f"durMSE={va_d:.6f}"
                                    )

                        start_epoch = epoch + 1
                        if patience_counter >= early_stopping_patience:
                            if verbose:
                                print(f"  Early stopping triggered after {epoch+1} epochs")
                            break

                        safe_memory_cleanup()

                    step_completed = True
                except RuntimeError as exc:
                    release_walkforward_step_gpu(
                        model=model,
                        optimizer=optimizer,
                        train_loader=train_loader,
                        val_loader=val_loader,
                    )
                    model = optimizer = train_loader = val_loader = None
                    if not is_cuda_recoverable_error(exc):
                        raise
                    alloc_mb, reserved_mb = cuda_memory_mb()
                    if verbose:
                        print(
                            f"  CUDA after OOM cleanup: "
                            f"allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"
                        )
                    if step_batch_size <= min_step_batch:
                        raise RuntimeError(
                            f"CUDA OOM at micro-batch=1 (W={W}, N={N}). "
                            "A leftover GPU process is likely still holding VRAM; "
                            "kill it (`nvidia-smi`, then kill the PID) and rerun. "
                            f"Original error: {exc}"
                        ) from exc
                    new_bs = max(min_step_batch, step_batch_size // 2)
                    if verbose:
                        kept = (
                            f"resuming from epoch {start_epoch} with CPU weights"
                            if step_best_model_state is not None
                            else "restarting this step (no CPU checkpoint yet)"
                        )
                        print(
                            f"  Step {step+1}: GPU error ({exc}); "
                            f"micro-batch {step_batch_size} -> {new_bs}; "
                            f"Adam effective batch stays {effective_batch}; {kept}"
                        )
                    step_batch_size = new_bs

            if step_skipped or not step_completed:
                continue

            if step_best_model_state is not None:
                _load_state_dict_to_model(model, step_best_model_state)

            step_checkpoint = {
                'model_state_dict': step_best_model_state,
                'spatial_mode': getattr(model, 'spatial_mode', 'full'),
                'step': step + 1,
                'step_val_loss': step_best_val_loss,
                'train_size': int(len(x_train_np)),
                'val_size': int(len(x_val_np)),
                'nominal_train_size': current_train_size,
                'nominal_val_size': val_window,
                'embargo_days': fold_embargo,
                'train_percent': len(x_train_np) / T * 100,
                'val_percent': len(x_val_np) / T * 100,
                'nominal_train_percent': current_train_size / T * 100,
                'nominal_val_percent': val_window / T * 100,
                'epoch_metrics': epoch_metrics,
                'normalization': {
                    'mean': norm_mean.tolist() if norm_mean is not None else None,
                    'std': norm_std.tolist() if norm_std is not None else None,
                    'input_dim': norm_feature_dim,
                },
            }
            from evaluation.path_layout import checkpoint_filename
            if save_path:
                step_fname = checkpoint_filename(artifact_stem, run_tag, f"step{step+1}", error_label)
                torch.save(step_checkpoint, os.path.join(save_path, step_fname))

            eligible_step = step + 1
            if eligible_step >= 2 and step_best_val_loss < best_val_loss:
                best_val_loss = step_best_val_loss
                best_model_state = copy.deepcopy(step_best_model_state)
                best_step = eligible_step
                if verbose:
                    print(f"  New best model found! Step {eligible_step}, Val stop: {best_val_loss:.6f}")

            prev_best_state = step_best_model_state if step_best_model_state is not None else prev_best_state

            history.append({
                'step': step + 1,
                'spatial_mode': getattr(model, 'spatial_mode', 'full'),
                'train_size': int(len(x_train_np)),
                'val_size': int(len(x_val_np)),
                'nominal_train_size': current_train_size,
                'nominal_val_size': val_window,
                'embargo_days': fold_embargo,
                'train_percent': len(x_train_np) / T * 100,
                'val_percent': len(x_val_np) / T * 100,
                'nominal_train_percent': current_train_size / T * 100,
                'nominal_val_percent': val_window / T * 100,
                'best_val_loss': step_best_val_loss,
                'best_epoch': step_best_epoch,
                'norm_mean': norm_mean.tolist() if norm_mean is not None else None,
                'norm_std': norm_std.tolist() if norm_std is not None else None,
                'norm_input_dim': norm_feature_dim,
                **epoch_metrics,
            })
        finally:
            release_walkforward_step_gpu(
                model=model,
                optimizer=optimizer,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                train_loader=train_loader,
                val_loader=val_loader,
            )
            model = optimizer = train_loader = val_loader = None
            x_train = y_train = x_val = y_val = None
            if verbose:
                alloc_mb, reserved_mb = cuda_memory_mb()
                print(
                    f"  CUDA after step release: "
                    f"allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB "
                    "(step weights kept on CPU / disk)"
                )

    if best_step < 2:
        if verbose:
            print("\nWalk-Forward Validation Complete!")
            print("No eligible walk-forward step (>=2) produced a valid model.")
            print("Adjust walk-forward configuration to ensure at least two viable steps.")
        raise RuntimeError("Walk-forward validation failed: no eligible step >=2.")

    if verbose:
        print("\nWalk-Forward Validation Complete!")
        print(
            f"Best model found at step {best_step} with "
            f"validation stop metric: {best_val_loss:.6f}"
        )

    best_model = None
    if best_model_state is not None:
        best_model = place_module_on_device(model_class(), device)
        _load_state_dict_to_model(best_model, best_model_state, sample_shape=(N, W, F))

    if best_model_state is not None:
        best_model_checkpoint = {
            'model_state_dict': best_model_state,
            'spatial_mode': getattr(best_model, 'spatial_mode', 'full'),
            'best_step': best_step,
            'best_val_loss': best_val_loss,
            'total_steps': len(history),
            'train_percent': train_percent,
            'val_percent': val_percent,
            'n_epochs': n_epochs,
            'learning_rate': learning_rate,
            'slope_weight': slope_weight,
            'duration_weight': duration_weight,
            'early_stopping_patience': early_stopping_patience,
            'min_delta': min_delta,
            'history': history,
        }
        from evaluation.path_layout import checkpoint_filename
        if save_path:
            best_fname = checkpoint_filename(artifact_stem, run_tag, "best", error_label)
            best_model_path = os.path.join(save_path, best_fname)
            torch.save(best_model_checkpoint, best_model_path)
        if verbose and save_path:
            print(f"Best model saved to: {best_model_path}")
            print(f"  Best step: {best_step}")
            print(f"  Best validation stop metric: {best_val_loss:.6f}")
            print(f"  Total steps: {len(history)}")

    if save_plots and len(history) > 0:
        wf_plot_dir = plots_save_path
        if wf_plot_dir is None:
            wf_plot_dir = os.path.join("plots", "stgnn", "train_val", plots_subdir)
        if not wf_plot_dir.endswith(os.sep):
            wf_plot_dir = wf_plot_dir + os.sep
        visualize_walkforward_process(
            history, wf_plot_dir, save=save_plots, error_label=error_label,
            file_stem="_".join(p for p in (artifact_stem, run_tag) if p) or None,
        )
        if verbose:
            if save_plots:
                print(f"Walk-forward visualization plots saved to: {wf_plot_dir}")
            else:
                print("Walk-forward visualization plots displayed on screen")

    return history, best_model, best_step
