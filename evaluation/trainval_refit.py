"""
Final refit on pre-test trainval after walk-forward / hyperparameter selection.

Splits development chronologically, then applies the same calendar-wall,
embargo, listing-coverage, and target-mask rules as walk-forward. The final
``val_percent`` tail is reserved only for early stopping (not the holdout).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch

from evaluation.horizon_metrics import epoch_slope_duration_vectors
from stgnn.utils.stgnn_utils import apply_window_normalization, compute_window_normalization_stats
from evaluation.walkforward_loss import (
    DEFAULT_HUBER_DELTA_SLOPE_DEG,
    compute_head_scales_from_train,
    describe_head_scales,
    dual_output_training_loss,
    finite_val_loss,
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


def _is_cuda_oom_error(exc):
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error: out of memory" in msg
    return False


def _is_cudnn_workspace_error(exc):
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "unable to find a valid cudnn algorithm" in msg
    return False


def _is_cuda_recoverable_error(exc):
    if _is_cuda_oom_error(exc) or _is_cudnn_workspace_error(exc):
        return True
    if isinstance(exc, RuntimeError):
        return "cuda error" in str(exc).lower()
    return False


def _min_refit_batch_size():
    return 1


def _state_dict_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _run_memory_cleanup(cleanup_fn, aggressive=False):
    if cleanup_fn is None:
        return
    try:
        cleanup_fn(aggressive=aggressive)
    except TypeError:
        cleanup_fn()


def _release_refit_gpu(model=None, optimizer=None, train_loader=None, val_loader=None):
    release_cuda_module(model)
    for obj in (optimizer, train_loader, val_loader):
        if obj is not None:
            try:
                del obj
            except Exception:
                pass


def _warmup_lazy_model_modules(model, sample_shape):
    """Dummy forward so lazy-init layers (e.g. ASTGCN attention) exist before load_state_dict."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros((1,) + tuple(sample_shape), device=device)
        model(dummy)


def _load_init_state_dict(model, state_dict, sample_shape=None):
    """Load walk-forward weights; optional sample_shape triggers lazy-module warmup first."""
    if sample_shape is not None:
        _warmup_lazy_model_modules(model, sample_shape)
    device = next(model.parameters()).device
    model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})


def _pool_signed_pairs(output: torch.Tensor, y_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map dir_mag outputs to signed slope + duration for metric logging."""
    if output.shape[-1] == 2 and y_batch.shape[-1] == 2:
        return y_batch.detach().cpu(), output.detach().cpu()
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
    return true_pair.detach().cpu(), pred_pair.detach().cpu()


def refit_on_trainval(
    model_class,
    X_trainval: np.ndarray,
    Y_trainval: np.ndarray,
    *,
    val_percent: float = 10.0,
    batch_size: int = 32,
    device: str = "cpu",
    n_epochs: int = 50,
    learning_rate: float = 1e-3,
    slope_weight: float,
    duration_weight: float,
    huber_delta_slope_deg: float = DEFAULT_HUBER_DELTA_SLOPE_DEG,
    early_stopping_patience: int = 50,
    min_delta: float = 0.001,
    weight_decay: float = 0.0,
    normalization_info: Optional[Dict[str, Any]] = None,
    init_state_dict: Optional[Dict[str, Any]] = None,
    warm_start: bool = True,
    seed: Optional[int] = None,
    verbose: bool = True,
    save_path: Optional[str] = None,
    run_tag: Optional[str] = None,
    error_label: Optional[str] = None,
    memory_cleanup: Optional[Callable[[], None]] = None,
    line_count=None,
    artifact_stem=None,
    anchor_idx=None,
    target_end_idx=None,
    target_mask=None,
    listed_count=None,
    coverage_min: int = 1,
    target_context=None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """
    Retrain on pre-test trainval before test evaluation.

    Chronological split inside trainval, followed by calendar-wall filtering:
      - train: first (100 - val_percent)% of samples
      - val:   last val_percent% (early stopping only)

    Returns
    -------
    model : trained module (best epoch on internal val tail)
    refit_meta : dict with normalization stats and epoch history for test eval
    """
    X_trainval = np.asarray(X_trainval, dtype=np.float32)
    Y_trainval = np.asarray(Y_trainval, dtype=np.float32)
    T = int(X_trainval.shape[0])
    if T < 4:
        raise ValueError(f"Need at least 4 trainval samples for refit, got {T}.")

    val_percent = float(val_percent)
    val_window = max(1, int(T * val_percent / 100.0))
    if val_window >= T:
        val_window = max(1, T // 5)
    train_end = T - val_window
    if train_end < 1:
        train_end = max(1, T - 1)
        val_window = T - train_end

    x_train_np = X_trainval[:train_end]
    y_train_np = Y_trainval[:train_end]
    x_val_np = X_trainval[train_end:]
    y_val_np = Y_trainval[train_end:]
    lc_train = None if line_count is None else np.asarray(line_count)[:train_end]
    lc_val = None if line_count is None else np.asarray(line_count)[train_end:]
    train_loss_mask = None
    val_loss_mask = None
    refit_embargo = None

    # Apply the same fold-wall, embargo, listing-aware coverage, and target
    # masking rules used during walk-forward. The internal validation tail is
    # an actual temporal wall even though the external holdout remains untouched.
    if anchor_idx is not None and target_end_idx is not None and target_mask is not None:
        from preprocessing.calendar_dataset import (
            embargo_days,
            finished_target_mask,
            fold_keep_mask,
            label_duration,
        )

        anchors = np.asarray(anchor_idx)
        target_ends = np.asarray(target_end_idx)
        target_masks = np.asarray(target_mask)
        if not (len(anchors) == len(target_ends) == len(target_masks) == T):
            raise ValueError("Refit calendar arrays must match X_trainval length.")

        train_wall = int(anchors[train_end - 1])
        val_wall = int(anchors[-1])
        if target_context is not None:
            from preprocessing.calendar_dataset import rebuild_targets_for_wall
            y_train_np, te_train, tm_train = rebuild_targets_for_wall(
                target_context["close_matrix"],
                target_context["epsilon"],
                anchors[:train_end],
                train_wall,
                int(target_context["horizon"]),
                target_context["segmentation_method"],
                target_context.get("slope_mode", "signed"),
                base_y=y_train_np,
                base_target_end=target_ends[:train_end],
                base_target_mask=target_masks[:train_end],
            )
            y_val_np, te_val, tm_val = rebuild_targets_for_wall(
                target_context["close_matrix"],
                target_context["epsilon"],
                anchors[train_end:],
                val_wall,
                int(target_context["horizon"]),
                target_context["segmentation_method"],
                target_context.get("slope_mode", "signed"),
                base_y=y_val_np,
                base_target_end=target_ends[train_end:],
                base_target_mask=target_masks[train_end:],
            )
        else:
            te_train = target_ends[:train_end]
            tm_train = target_masks[:train_end]
            te_val = target_ends[train_end:]
            tm_val = target_masks[train_end:]
        finished_train = finished_target_mask(te_train, tm_train, train_wall)
        durations = label_duration(y_train_np)
        while finished_train.ndim > durations.ndim and finished_train.shape[-1] == 1:
            finished_train = finished_train[..., 0]
        while durations.ndim > finished_train.ndim and durations.shape[-1] == 1:
            durations = durations[..., 0]
        if durations.shape != finished_train.shape:
            durations = np.broadcast_to(durations, finished_train.shape)
        embargo = embargo_days(durations[finished_train])
        refit_embargo = int(embargo)

        listed_train = None if listed_count is None else np.asarray(listed_count)[:train_end]
        listed_val = None if listed_count is None else np.asarray(listed_count)[train_end:]
        keep_train = fold_keep_mask(
            anchors[:train_end], te_train, tm_train, train_wall, embargo, coverage_min,
            listed_count=listed_train,
        )

        keep_val = fold_keep_mask(
            anchors[train_end:], te_val, tm_val, val_wall, embargo, coverage_min,
            listed_count=listed_val,
        )
        if int(np.sum(keep_train)) == 0 or int(np.sum(keep_val)) == 0:
            raise ValueError(
                "Refit train or validation block is empty after calendar-wall rules."
            )

        x_train_np, y_train_np = x_train_np[keep_train], y_train_np[keep_train]
        x_val_np, y_val_np = x_val_np[keep_val], y_val_np[keep_val]
        if lc_train is not None:
            lc_train = lc_train[keep_train]
            lc_val = lc_val[keep_val]
        train_loss_mask = finished_target_mask(te_train, tm_train, train_wall)[keep_train]
        val_loss_mask = finished_target_mask(te_val, tm_val, val_wall)[keep_val]

    norm_feature_dim = 0
    if normalization_info:
        norm_feature_dim = int(normalization_info.get("input_feature_dim", 0) or 0)

    norm_mean, norm_std = compute_window_normalization_stats(
        x_train_np, norm_feature_dim, line_count=lc_train,
    )
    x_train_np = apply_window_normalization(
        x_train_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_train,
    )
    x_val_np = apply_window_normalization(
        x_val_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_val,
    )

    # Keep refit tensors on CPU; stage each batch onto the device (matches walk-forward).
    x_train = torch.tensor(x_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    x_val = torch.tensor(x_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.float32)
    x_train = torch.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
    y_train = torch.nan_to_num(y_train, nan=0.0, posinf=0.0, neginf=0.0)
    x_val = torch.nan_to_num(x_val, nan=0.0, posinf=0.0, neginf=0.0)
    y_val = torch.nan_to_num(y_val, nan=0.0, posinf=0.0, neginf=0.0)
    train_generator = None
    if seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(int(seed))

    if train_loss_mask is None:
        y_for_scale = y_train_np
    else:
        scale_mask = np.asarray(train_loss_mask)
        while scale_mask.ndim > y_train_np.ndim - 1 and scale_mask.shape[-1] == 1:
            scale_mask = scale_mask[..., 0]
        y_for_scale = y_train_np[scale_mask > 0]
    head_scales = compute_head_scales_from_train(y_for_scale, huber_delta_slope_deg)
    lazy_sample_shape = None
    if X_trainval.ndim == 4:
        lazy_sample_shape = tuple(int(x) for x in X_trainval.shape[1:4])

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    requested_batch = max(1, int(batch_size))
    effective_batch = requested_batch
    if X_trainval.ndim == 4:
        step_batch_size, _, effective_batch = stgnn_accum_plan(
            requested_batch, int(X_trainval.shape[2]), int(X_trainval.shape[1]),
        )
    else:
        step_batch_size = requested_batch
    min_step_batch = _min_refit_batch_size()
    refit_completed = False
    model = optimizer = train_loader = val_loader = None
    best_val_loss = float("inf")
    best_val_stop = float("inf")
    best_state = None
    start_epoch = 0
    patience = 0
    epoch_metrics: Dict[str, list] = {
        "train_rmse_slope": [],
        "train_rmse_duration": [],
        "val_rmse_slope": [],
        "val_rmse_duration": [],
        "train_loss": [],
        "val_loss": [],
        "val_stop_metric": [],
    }

    if verbose:
        print("\n=== Trainval refit (pre-test) ===")
        print(
            f"  Trainval total: {T} | refit train: {len(x_train_np)} | "
            f"refit val (tail): {len(x_val_np)}"
        )
        if refit_embargo is not None:
            print(f"  Calendar-wall embargo: D={refit_embargo}")
        print(f"  Internal val_percent: {val_percent}% (early stopping only; test set untouched)")
        print(f"  Loss shares: slope={slope_weight} | duration={duration_weight}")
        print("  Checkpoint/early-stop: weighted validation RMSE, each divided by its train σ")
        print(describe_head_scales(head_scales, huber_delta_slope_deg))
        if int(step_batch_size) != int(effective_batch):
            print(
                f"  GPU micro-batch: {int(step_batch_size)} | "
                f"Adam effective batch: {int(effective_batch)}"
            )

    while not refit_completed:
        try:
            if memory_cleanup is not None:
                _run_memory_cleanup(memory_cleanup)

            from preprocessing.calendar_dataset import make_sequence_loader
            m_train = (
                None
                if train_loss_mask is None
                else torch.tensor(np.asarray(train_loss_mask, dtype=np.float32))
            )
            m_val = (
                None
                if val_loss_mask is None
                else torch.tensor(np.asarray(val_loss_mask, dtype=np.float32))
            )
            train_loader = make_sequence_loader(
                x_train, y_train, m_train, lc_train, step_batch_size, True, train_generator,
            )
            val_loader = make_sequence_loader(
                x_val, y_val, m_val, lc_val, step_batch_size, False, None,
            )

            model = place_module_on_device(model_class(), device)
            if verbose:
                print(f"  Model device: {next(model.parameters()).device}")
            load_state = best_state if best_state is not None else (
                init_state_dict if warm_start else None
            )
            if load_state is not None:
                try:
                    _load_init_state_dict(model, load_state, sample_shape=lazy_sample_shape)
                    if verbose:
                        if best_state is not None:
                            print(
                                f"[REFIT] Resume: CPU checkpoint at epoch {start_epoch} "
                                f"(micro-batch={step_batch_size})."
                            )
                        else:
                            print("[REFIT] Warm start: loaded walk-forward best weights.")
                except Exception:
                    if verbose:
                        print("[REFIT] Weight load failed; training this attempt from scratch.")

            if memory_cleanup is not None:
                _run_memory_cleanup(memory_cleanup)

            optimizer = torch.optim.Adam(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay,
            )

            for epoch in range(start_epoch, int(n_epochs)):
                model.train()
                train_losses = []
                train_true, train_pred = [], []
                train_masks = []
                optimizer.zero_grad(set_to_none=True)
                samples_held = 0
                n_train_batches = len(train_loader)
                for bi, batch in enumerate(train_loader):
                    if len(batch) == 3:
                        x_batch, y_batch, m_batch = batch
                    else:
                        x_batch, y_batch, m_batch = batch[0], batch[1], None
                    if use_cuda:
                        x_batch = x_batch.to(device, non_blocking=True)
                        y_batch = y_batch.to(device, non_blocking=True)
                        if m_batch is not None:
                            m_batch = m_batch.to(device, non_blocking=True)
                    x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=0.0, neginf=0.0)
                    y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=0.0, neginf=0.0)
                    output = torch.nan_to_num(model(x_batch), nan=0.0, posinf=0.0, neginf=0.0)
                    loss, _ = dual_output_training_loss(
                        output, y_batch, head_scales,
                        slope_weight, duration_weight, huber_delta_slope_deg,
                        mask=m_batch,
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
                    train_losses.append(float(loss.item()))
                    t_pair, p_pair = _pool_signed_pairs(output, y_batch)
                    train_true.append(t_pair)
                    train_pred.append(p_pair)
                    if m_batch is not None:
                        train_masks.append(m_batch.detach().cpu())

                model.eval()
                val_losses = []
                val_true_list, val_pred_list = [], []
                with torch.no_grad():
                    val_masks = []
                    for batch in val_loader:
                        if len(batch) == 3:
                            x_batch, y_batch, m_batch = batch
                        else:
                            x_batch, y_batch, m_batch = batch[0], batch[1], None
                        if use_cuda:
                            x_batch = x_batch.to(device, non_blocking=True)
                            y_batch = y_batch.to(device, non_blocking=True)
                            if m_batch is not None:
                                m_batch = m_batch.to(device, non_blocking=True)
                        x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=0.0, neginf=0.0)
                        y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=0.0, neginf=0.0)
                        output = torch.nan_to_num(model(x_batch), nan=0.0, posinf=0.0, neginf=0.0)
                        loss, _ = dual_output_training_loss(
                            output, y_batch, head_scales,
                            slope_weight, duration_weight, huber_delta_slope_deg,
                            mask=m_batch,
                        )
                        val_losses.append(float(loss.item()))
                        t_pair, p_pair = _pool_signed_pairs(output, y_batch)
                        val_true_list.append(t_pair)
                        val_pred_list.append(p_pair)
                        if m_batch is not None:
                            val_masks.append(m_batch.detach().cpu())

                train_true_np = torch.cat(train_true, dim=0).numpy()
                train_pred_np = torch.cat(train_pred, dim=0).numpy()
                val_true_np = torch.cat(val_true_list, dim=0).numpy()
                val_pred_np = torch.cat(val_pred_list, dim=0).numpy()
                if train_masks:
                    keep = torch.cat(train_masks, dim=0).numpy().reshape(-1) > 0
                    train_true_np = train_true_np.reshape(-1, 2)[keep]
                    train_pred_np = train_pred_np.reshape(-1, 2)[keep]
                if val_masks:
                    keep = torch.cat(val_masks, dim=0).numpy().reshape(-1) > 0
                    val_true_np = val_true_np.reshape(-1, 2)[keep]
                    val_pred_np = val_pred_np.reshape(-1, 2)[keep]

                (
                    train_rmse_slope, train_rmse_duration,
                    _, _,
                    _, _,
                ) = epoch_slope_duration_vectors(train_true_np, train_pred_np)
                val_rmse_slope, val_rmse_duration, _, _, _, _ = epoch_slope_duration_vectors(
                    val_true_np, val_pred_np,
                )
                current_val_stop = weighted_val_rmse_stop_metric(
                    val_rmse_slope, val_rmse_duration, slope_weight, duration_weight, head_scales,
                )

                epoch_metrics["train_rmse_slope"].append(train_rmse_slope)
                epoch_metrics["train_rmse_duration"].append(train_rmse_duration)
                epoch_metrics["val_rmse_slope"].append(val_rmse_slope)
                epoch_metrics["val_rmse_duration"].append(val_rmse_duration)
                mean_train_loss = float(np.mean(train_losses)) if train_losses else 0.0
                mean_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
                epoch_metrics["train_loss"].append(mean_train_loss)
                epoch_metrics["val_loss"].append(mean_val_loss)
                epoch_metrics["val_stop_metric"].append(current_val_stop)
                current_val_loss = finite_val_loss(mean_val_loss)

                if current_val_stop < best_val_stop - min_delta:
                    best_val_loss = current_val_loss
                    best_val_stop = current_val_stop
                    best_state = _state_dict_cpu(model)
                    patience = 0
                    improved = True
                else:
                    patience += 1
                    improved = False

                if verbose:
                    best_mark = " *" if improved else ""
                    print(
                        f"  Refit epoch {epoch + 1}/{n_epochs} | "
                        f"Train RMSE slope/dur: {float(train_rmse_slope):.4f}/{float(train_rmse_duration):.4f} | "
                        f"Val RMSE slope/dur: {float(val_rmse_slope):.4f}/{float(val_rmse_duration):.4f} | "
                        f"Train loss: {mean_train_loss:.6f} | Val loss: {mean_val_loss:.6f} | "
                        f"Val stop: {current_val_stop:.6f}{best_mark}"
                    )
                start_epoch = epoch + 1
                if patience >= early_stopping_patience:
                    if verbose:
                        print(f"  Refit early stopping at epoch {epoch + 1}")
                    break

            refit_completed = True
        except RuntimeError as exc:
            _release_refit_gpu(model, optimizer, train_loader, val_loader)
            model = optimizer = train_loader = val_loader = None
            if not _is_cuda_recoverable_error(exc):
                raise
            _run_memory_cleanup(memory_cleanup, aggressive=True)
            alloc_mb, reserved_mb = cuda_memory_mb()
            if verbose:
                print(
                    f"[REFIT] CUDA after OOM cleanup: "
                    f"allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"
                )
            if not use_cuda or step_batch_size <= min_step_batch:
                raise RuntimeError(
                    f"CUDA OOM at micro-batch={step_batch_size}. "
                    "Kill leftover GPU processes and rerun. "
                    f"Original error: {exc}"
                ) from exc
            new_bs = max(min_step_batch, step_batch_size // 2)
            if verbose:
                print(
                    f"[REFIT] GPU error ({exc}); "
                    f"micro-batch {step_batch_size} -> {new_bs}; "
                    f"Adam effective batch stays {effective_batch}"
                )
            step_batch_size = new_bs

    if best_state is not None:
        _load_init_state_dict(model, best_state, sample_shape=lazy_sample_shape)
    elif verbose:
        print("[REFIT] Warning: no improvement on internal val; using last epoch weights.")

    refit_meta = {
        "phase": "trainval_refit",
        "spatial_mode": getattr(model, "spatial_mode", "full"),
        "trainval_size": T,
        "refit_train_size": int(len(x_train_np)),
        "refit_val_size": int(len(x_val_np)),
        "embargo_days": refit_embargo,
        "val_percent": val_percent,
        "refit_batch_size": step_batch_size,
        "refit_effective_batch": int(effective_batch),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "slope_weight": float(slope_weight),
        "duration_weight": float(duration_weight),
        "huber_delta_slope_deg": float(huber_delta_slope_deg),
        "early_stopping_patience": int(early_stopping_patience),
        "min_delta": float(min_delta),
        "norm_mean": norm_mean.tolist() if norm_mean is not None else None,
        "norm_std": norm_std.tolist() if norm_std is not None else None,
        "norm_input_dim": norm_feature_dim,
        "best_val_loss": float(best_val_loss),
        "best_val_stop_metric": float(best_val_stop),
        "epoch_metrics": epoch_metrics,
        "warm_start": bool(warm_start and init_state_dict is not None),
    }

    if save_path:
        os.makedirs(save_path, exist_ok=True)
        from evaluation.path_layout import checkpoint_filename
        ckpt_path = os.path.join(
            save_path, checkpoint_filename(artifact_stem, run_tag, "refit", error_label),
        )
        torch.save({"model_state_dict": model.state_dict(), "refit_meta": refit_meta}, ckpt_path)
        if verbose:
            print(f"[REFIT] Saved checkpoint: {ckpt_path}")

    # Drop train/val loaders and Adam state, then move the module off the GPU so
    # holdout evaluation starts from a clean allocator (weights stay in the CPU
    # checkpoint above and in this module after .cpu()).
    _release_refit_gpu(optimizer=optimizer, train_loader=train_loader, val_loader=val_loader)
    optimizer = train_loader = val_loader = None
    if model is not None:
        try:
            model.cpu()
            model.eval()
        except Exception:
            pass
    _run_memory_cleanup(memory_cleanup, aggressive=True)
    if verbose:
        alloc_mb, reserved_mb = cuda_memory_mb()
        print(
            f"[REFIT] CUDA after training release: "
            f"allocated={alloc_mb:.0f} MiB reserved={reserved_mb:.0f} MiB"
        )

    return model, refit_meta
