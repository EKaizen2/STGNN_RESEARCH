import torch
import numpy as np
import copy
import os
from evaluation.horizon_metrics import epoch_slope_duration_vectors, masked_pair
from stgnn.utils.stgnn_utils import compute_window_normalization_stats, apply_window_normalization
from evaluation.walkforward_loss import (
    DEFAULT_HUBER_DELTA_SLOPE_DEG,
    compute_head_scales_from_train,
    describe_head_scales,
    dual_output_training_loss,
    weighted_val_rmse_stop_metric,
)
from common.cuda_device import place_module_on_device

def walk_forward_dual_output_validation_dnn(
    model_class, X, Y,
    train_percent, val_percent,
    batch_size=32, max_iters=None,
    save_path="./models/checkpoints/", device='cpu',
    n_epochs=10, learning_rate=1e-3,
    *,
    slope_weight, duration_weight,
    huber_delta_slope_deg=DEFAULT_HUBER_DELTA_SLOPE_DEG,
    early_stopping_patience=50, min_delta=0.001,
    verbose=True, save_plots=True,
    weight_decay=0.0,
    warm_start=True,
    normalization_info=None,
    seed=None,
    run_tag=None,
    error_label=None,
    anchor_idx=None,
    target_end_idx=None,
    target_mask=None,
    coverage_min=1,
    line_count=None,
    listed_count=None,
    target_context=None,
    artifact_stem=None,
    plots_save_path=None,
):
    """
    Percentage-based expanding window walk-forward validation for dual-output DNN models (LSTM/TCN).
    
    Args:
        model_class: Model class constructor (must output [slope, duration])
        X: Input features of shape (T, W, F) where T=samples, W=window_size, F=features
        Y: Target values of shape (T, 2) → outputs are [slope, duration]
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
        save_plots: Whether to save averaged learning curves
        
    Returns:
        history: List of training/validation metrics for all steps
        best_model: Best model from all steps (not just last step)
        best_step: Step number of the best model
    """
    if save_path:
        os.makedirs(save_path, exist_ok=True)
    T = X.shape[0]

    from preprocessing.calendar_dataset import resolve_walkforward_split
    train_percent, val_percent = resolve_walkforward_split(train_percent, val_percent)
    train_window = int(T * train_percent / 100)
    val_window = int(T * val_percent / 100)
    if train_window < 1 or val_window < 1:
        raise ValueError(
            f"train_percent={train_percent:g} and val_percent={val_percent:g} "
            f"need at least one sample each; got train={train_window} val={val_window} of {T}"
        )
    
    # Auto-calculate max_iters to use only full validation windows (no partial last step)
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
        print(f"Walk-Forward Configuration:")
        print(f"  Total samples: {T}")
        print(f"  Initial train window: {train_window} samples ({train_percent}%)")
        print(f"  Validation window: {val_window} samples ({val_percent}%)")
        print(f"  Max iterations: {max_iters}")
        # Calculate expected final train size
        if max_iters > 1:
            expected_final_train = train_window + (max_iters - 1) * val_window
        else:
            expected_final_train = train_window
        
        print(f"  Expected final train size: {expected_final_train} samples ({expected_final_train/T*100:.1f}%)")
        print(f"  Data utilization: Will use {min(expected_final_train + val_window, T)} out of {T} samples ({min(expected_final_train + val_window, T)/T*100:.1f}%)")
        print(f"  Loss shares: slope={slope_weight} | duration={duration_weight}")
        print("  Checkpoint/early-stop: weighted validation RMSE, each divided by its train σ")
    
    history = []
    best_model = None
    best_val_loss = float('inf')
    best_step = 0
    best_model_state = None
    
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    norm_feature_dim = 0
    if normalization_info:
        norm_feature_dim = int(normalization_info.get('input_feature_dim', 0) or 0)
    
    prev_best_state = None
    for step in range(max_iters):
        if verbose:
            print(f"\n=== Walk-Forward Step {step+1}/{max_iters} ===")
        
        # Calculate current window boundaries
        current_train_size = train_window + step * val_window
        val_start = current_train_size
        val_end = min(val_start + val_window, T)
        # Ensure at least a full validation window; stop if not enough remaining data
        if (val_end - val_start) < val_window:
            if verbose:
                print(f"Step {step+1}: Remaining data {val_end - val_start} < required validation window {val_window}. Stopping.")
            break
        # Check if we have any data for validation
        if val_start >= T:
            if verbose:
                print(f"Step {step+1}: No more data available. Stopping.")
            break
        
        # Slice data, then drop anchors whose targets cross this fold wall.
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
            from preprocessing.calendar_dataset import label_duration
            labelled = finished_target_mask(te_tr, tm_tr, train_wall)
            dur = label_duration(y_train_np)
            while labelled.ndim > dur.ndim and labelled.shape[-1] == 1:
                labelled = labelled[..., 0]
            while dur.ndim > labelled.ndim and dur.shape[-1] == 1:
                dur = dur[..., 0]
            if dur.shape != labelled.shape:
                dur = np.broadcast_to(dur, labelled.shape)
            durs = dur[labelled]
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
                anchor_idx[val_start:val_end], te_va, tm_va, val_wall, embargo, coverage_min,
                listed_count=listed_va,
            )
            if int(np.sum(keep_tr)) == 0 or int(np.sum(keep_va)) == 0:
                if verbose:
                    print(
                        f"Step {step+1}: train or val block is empty after the calendar rules. "
                        "Skipping this step."
                    )
                continue
            x_train_np, y_train_np = x_train_np[keep_tr], y_train_np[keep_tr]
            x_val_np, y_val_np = x_val_np[keep_va], y_val_np[keep_va]
            if lc_train is not None:
                lc_train = lc_train[keep_tr]
                lc_val = lc_val[keep_va]
            train_loss_mask = finished_target_mask(te_tr, tm_tr, train_wall)[keep_tr]
            val_loss_mask = finished_target_mask(te_va, tm_va, val_wall)[keep_va]

        # Fit normalization on train only, then apply to train/val
        norm_mean, norm_std = compute_window_normalization_stats(
            x_train_np, norm_feature_dim, line_count=lc_train,
        )
        x_train_np = apply_window_normalization(
            x_train_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_train,
        )
        x_val_np = apply_window_normalization(
            x_val_np, norm_mean, norm_std, norm_feature_dim, line_count=lc_val,
        )
        x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
        y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
        x_val = torch.tensor(x_val_np, dtype=torch.float32, device=device)
        y_val = torch.tensor(y_val_np, dtype=torch.float32, device=device)
        # Sanitize any NaNs/Infs in inputs and targets
        x_train = torch.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
        y_train = torch.nan_to_num(y_train, nan=0.0, posinf=0.0, neginf=0.0)
        x_val = torch.nan_to_num(x_val, nan=0.0, posinf=0.0, neginf=0.0)
        y_val = torch.nan_to_num(y_val, nan=0.0, posinf=0.0, neginf=0.0)
        
        if verbose:
            print(f"  Train: {x_train.shape[0]} samples ({x_train.shape[0]/T*100:.1f}%)")
            print(f"  Val: {x_val.shape[0]} samples ({x_val.shape[0]/T*100:.1f}%)")
        
        # Create data loaders (seeded shuffling for reproducibility)
        train_generator = None
        if seed is not None:
            train_generator = torch.Generator()
            train_generator.manual_seed(int(seed) + int(step))
        from preprocessing.calendar_dataset import make_sequence_loader
        m_train = m_val = None
        if train_loss_mask is not None:
            m_train = torch.tensor(np.asarray(train_loss_mask, dtype=np.float32), device=device)
            m_val = torch.tensor(np.asarray(val_loss_mask, dtype=np.float32), device=device)
        train_loader = make_sequence_loader(
            x_train, y_train, m_train, lc_train, batch_size, True, train_generator,
        )
        val_loader = make_sequence_loader(
            x_val, y_val, m_val, lc_val, batch_size, False, None,
        )
        y_for_scale = y_train_np if train_loss_mask is None else y_train_np[np.asarray(train_loss_mask) > 0]
        head_scales = compute_head_scales_from_train(y_for_scale, huber_delta_slope_deg)
        if verbose:
            print(describe_head_scales(head_scales, huber_delta_slope_deg))

        # Initialize model (fresh for each step) on the training device.
        model = place_module_on_device(model_class(), device)
        if verbose:
            print(f"  Model device: {next(model.parameters()).device}")
        if warm_start and prev_best_state is not None:
            try:
                model.load_state_dict(prev_best_state)
                if verbose:
                    print("  Warm start: loaded previous step best weights")
            except Exception:
                if verbose:
                    print("  Warm start: previous weights incompatible; starting fresh")
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        
        # Early stopping variables
        step_best_val_loss = float('inf')
        step_best_model_state = None
        step_best_epoch = -1
        patience_counter = 0
        
        # Metrics tracking for this step
        epoch_metrics = {
            'train_rmse_slope': [], 'train_rmse_duration': [],
            'train_mae_slope': [], 'train_mae_duration': [],
            'train_smape_slope': [], 'train_smape_duration': [],
            'val_rmse_slope': [], 'val_rmse_duration': [],
            'val_mae_slope': [], 'val_mae_duration': [],
            'val_smape_slope': [], 'val_smape_duration': [],
            'train_loss': [], 'val_loss': []
        }
        
        for epoch in range(n_epochs):
            # Training phase
            model.train()
            train_true = []
            train_pred = []
            train_losses = []
            comp_sum = {'train_slope_or_mag': 0.0, 'train_duration': 0.0, 'train_direction': 0.0, 'count': 0}

            train_masks = []
            for batch in train_loader:
                if len(batch) == 3:
                    x_batch, y_batch, m_batch = batch
                else:
                    x_batch, y_batch, m_batch = batch[0], batch[1], None
                optimizer.zero_grad()
                # Sanitize batch inputs
                x_batch = torch.nan_to_num(x_batch, nan=0.0, posinf=0.0, neginf=0.0)
                y_batch = torch.nan_to_num(y_batch, nan=0.0, posinf=0.0, neginf=0.0)
                output = model(x_batch)
                output = torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
                
                loss, parts = dual_output_training_loss(
                    output, y_batch, head_scales,
                    slope_weight, duration_weight, huber_delta_slope_deg,
                    mask=m_batch,
                )
                comp_sum['train_slope_or_mag'] = comp_sum['train_slope_or_mag'] + parts['slope_or_mag'].detach()
                comp_sum['train_duration'] = comp_sum['train_duration'] + parts['duration'].detach()
                if parts['direction'] is not None:
                    comp_sum['train_direction'] = comp_sum['train_direction'] + parts['direction'].detach()
                
                loss = torch.nan_to_num(loss, nan=0.0, posinf=1e6, neginf=1e6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=False)
                optimizer.step()
                
                train_losses.append(loss.detach())
                comp_sum['count'] += 1
                # Keep on device until end of epoch to avoid per-batch GPU sync (major speedup for TCN)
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

            # Single GPU->CPU sync for train metrics (was per-batch before)
            train_true = torch.cat(train_true, dim=0).cpu().numpy()
            train_pred = torch.cat(train_pred, dim=0).cpu().numpy()
            if train_masks:
                train_true, train_pred = masked_pair(
                    train_true, train_pred, torch.cat(train_masks, dim=0).cpu().numpy(),
                )
            
            # Validation phase
            model.eval()
            val_true_list = []
            val_pred_list = []
            val_losses = []
            val_comp_sum = {'val_slope_or_mag': 0.0, 'val_duration': 0.0, 'val_direction': 0.0, 'count': 0}
            
            val_masks = []
            with torch.no_grad():
                for batch in val_loader:
                    if len(batch) == 3:
                        x_batch, y_batch, m_batch = batch
                    else:
                        x_batch, y_batch, m_batch = batch[0], batch[1], None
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
                    # Keep on device until end of epoch (single GPU->CPU sync below)
                    if output.shape[-1] == 2 and y_batch.shape[-1] == 2:
                        val_true_list.append(y_batch.detach())
                        val_pred_list.append(output.detach())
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
                        val_true_list.append(true_pair.detach())
                        val_pred_list.append(pred_pair.detach())
                        if m_batch is not None:
                            val_masks.append(m_batch.detach())
            
            # Single GPU->CPU sync for val metrics
            val_true = torch.cat(val_true_list, dim=0).cpu().numpy()
            val_pred = torch.cat(val_pred_list, dim=0).cpu().numpy()
            if val_masks:
                val_true, val_pred = masked_pair(
                    val_true, val_pred, torch.cat(val_masks, dim=0).cpu().numpy(),
                )
            
            # Per-sample metrics (pool horizon within each sample); mean across samples.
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
            
            # Store metrics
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
            current_val_stop = weighted_val_rmse_stop_metric(
                val_rmse_slope, val_rmse_duration, slope_weight, duration_weight, head_scales,
            )
            epoch_metrics.setdefault('val_stop_metric', []).append(current_val_stop)
            if current_val_stop < step_best_val_loss - min_delta:
                step_best_val_loss = current_val_stop
                step_best_model_state = copy.deepcopy(model.state_dict())
                step_best_epoch = int(epoch)
                patience_counter = 0
                improved = True
            else:
                patience_counter += 1
                improved = False
            
            # Print progress
            if verbose:
                best_mark = " *" if improved else ""
                print(f"  Epoch {epoch+1}/{n_epochs} | "
                      f"Train RMSE - Slope: {float(train_rmse_slope):.4f}, Duration: {float(train_rmse_duration):.4f} | "
                      f"Val RMSE - Slope: {float(val_rmse_slope):.4f}, Duration: {float(val_rmse_duration):.4f} | "
                      f"Train loss: {mean_train_loss:.6f} | Val loss: {mean_val_loss:.6f} | "
                      f"Val stop: {current_val_stop:.6f}{best_mark}")
                if comp_sum['count'] > 0:
                    tr_s = float(comp_sum['train_slope_or_mag'] / comp_sum['count'])
                    tr_d = float(comp_sum['train_duration'] / comp_sum['count'])
                    if output.shape[-1] == 2:
                        print(f"    Train loss components (avg): slope={tr_s:.6f}, dur={tr_d:.6f}")
                    else:
                        tr_dir = float(comp_sum['train_direction'] / comp_sum['count'])
                        print(f"    Train loss components (avg): dirCE={tr_dir:.6f}, magHuber={tr_s:.6f}, durMSE={tr_d:.6f}")
                if val_comp_sum['count'] > 0:
                    va_s = float(val_comp_sum['val_slope_or_mag'] / val_comp_sum['count'])
                    va_d = float(val_comp_sum['val_duration'] / val_comp_sum['count'])
                    if output.shape[-1] == 2:
                        print(f"    Val loss components (avg): slope={va_s:.6f}, dur={va_d:.6f}")
                    else:
                        va_dir = float(val_comp_sum['val_direction'] / val_comp_sum['count'])
                        print(f"    Val loss components (avg): dirCE={va_dir:.6f}, magHuber={va_s:.6f}, durMSE={va_d:.6f}")
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"  Early stopping triggered after {epoch+1} epochs")
                break
        
        # Load best model for this step
        if step_best_model_state is not None:
            model.load_state_dict(step_best_model_state)
        
        # Save step model checkpoint with metadata
        step_checkpoint = {
            'model_state_dict': step_best_model_state,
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
            step_name = checkpoint_filename(artifact_stem, run_tag, f"step{step+1}", error_label)
            torch.save(step_checkpoint, os.path.join(save_path, step_name))
        
        # Update global best model if this step is better
        eligible_step = step + 1
        if eligible_step >= 2 and step_best_val_loss < best_val_loss:
            best_val_loss = step_best_val_loss
            best_model = copy.deepcopy(model)
            best_model_state = copy.deepcopy(step_best_model_state)
            best_step = eligible_step
            if verbose:
                print(f"  New best model found! Step {eligible_step}, Val stop: {best_val_loss:.6f}")

        # Prepare warm start for next step
        prev_best_state = step_best_model_state if step_best_model_state is not None else prev_best_state
        
        # Store step history
        history.append({
            'step': step + 1,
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
            **epoch_metrics
        })

    if best_step < 2:
        if verbose:
            print("\nWalk-Forward Validation Complete!")
            print("No eligible walk-forward step (>=2) produced a valid model.")
            print("Adjust walk-forward configuration to ensure at least two viable steps.")
        raise RuntimeError("Walk-forward validation failed: no eligible step >=2.")
    
    if verbose:
        print(f"\nWalk-Forward Validation Complete!")
        print(f"Best model found at step {best_step} with validation stop metric: {best_val_loss:.6f}")
    
    # Save the best model with metadata
    if best_model_state is not None:
        best_model_checkpoint = {
            'model_state_dict': best_model_state,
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
            'history': history
        }
        
        if save_path:
            from evaluation.path_layout import checkpoint_filename
            best_name = checkpoint_filename(artifact_stem, run_tag, "best", error_label)
            best_model_path = os.path.join(save_path, best_name)
            torch.save(best_model_checkpoint, best_model_path)
        
        if verbose and save_path:
            print(f"Best model saved to: {best_model_path}")
            print(f"  Best step: {best_step}")
            print(f"  Best validation stop metric: {best_val_loss:.6f}")
            print(f"  Total steps: {len(history)}")

    if save_plots and plots_save_path and len(history) > 0:
        from stgnn.evaluation.stgnn_walkforward import visualize_walkforward_process
        visualize_walkforward_process(
            history, plots_save_path, save=True, error_label=error_label,
            file_stem="_".join(p for p in (artifact_stem, run_tag) if p) or None,
        )
    
    return history, best_model, best_step
