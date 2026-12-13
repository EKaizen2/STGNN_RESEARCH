"""Shared walk-forward training loss, head scaling, and early-stopping metric.

Each loss term is divided by the value it takes when every prediction equals
the training mean. A naive model then scores about 1 on every term, so
`slope_weight` and `duration_weight` are the real shares of the objective.
All reference values come from the training split of the current step.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Huber delta in degrees (signed slope / dir_mag magnitude); quadratic below this |error|.
DEFAULT_HUBER_DELTA_SLOPE_DEG = 10.0
SCALE_EPS = 1e-6


def huber_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    delta: float = DEFAULT_HUBER_DELTA_SLOPE_DEG,
) -> torch.Tensor:
    err = input - target
    abs_err = torch.abs(err)
    d = torch.tensor(float(delta), device=err.device, dtype=err.dtype)
    quad = torch.minimum(abs_err, d)
    lin = abs_err - quad
    return torch.mean(0.5 * quad * quad + d * lin)


def _huber_np(err: np.ndarray, delta: float) -> float:
    abs_err = np.abs(np.asarray(err, dtype=np.float64))
    quad = np.minimum(abs_err, float(delta))
    return float(np.mean(0.5 * quad * quad + float(delta) * (abs_err - quad)))


def _binary_entropy(labels: np.ndarray) -> float:
    p = float(np.clip(np.mean(np.asarray(labels, dtype=np.float64)), 1e-6, 1.0 - 1e-6))
    return float(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)))


def compute_head_scales_from_train(
    y_train_np: np.ndarray,
    huber_delta_slope_deg: float = DEFAULT_HUBER_DELTA_SLOPE_DEG,
) -> Dict[str, float]:
    """Train-only scales for loss balancing and the stop metric.

    sigma_*: target std, used to z-score duration in the loss and to put
        validation RMSEs on a common scale.
    ref_*: loss of a constant train-mean prediction, used to divide each term.
    """
    y = np.asarray(y_train_np, dtype=np.float64)
    last = int(y.shape[-1])
    delta = float(huber_delta_slope_deg)
    if last == 2:
        slope = y[..., 0].reshape(-1)
        dur = y[..., 1].reshape(-1)
        return {
            "signed": 1.0,
            "sigma_slope": max(float(np.std(slope)), SCALE_EPS),
            "sigma_duration": max(float(np.std(dur)), SCALE_EPS),
            "ref_slope": max(_huber_np(slope - slope.mean(), delta), SCALE_EPS),
            # MSE of the z-scored mean prediction is the z-scored variance, i.e. 1.
            "ref_duration": 1.0,
        }
    if last == 3:
        direction = y[..., 0].reshape(-1)
        mag = y[..., 1].reshape(-1)
        dur = y[..., 2].reshape(-1)
        signed_slope = (2.0 * direction - 1.0) * mag
        return {
            "signed": 0.0,
            "sigma_slope": max(float(np.std(signed_slope)), SCALE_EPS),
            "sigma_mag": max(float(np.std(mag)), SCALE_EPS),
            "sigma_duration": max(float(np.std(dur)), SCALE_EPS),
            "ref_mag": max(_huber_np(mag - mag.mean(), delta), SCALE_EPS),
            "ref_direction": max(_binary_entropy(direction), SCALE_EPS),
            "ref_duration": 1.0,
        }
    raise ValueError(f"Expected Y last dim 2 (signed) or 3 (dir_mag), got {last}")


def describe_head_scales(head_scales: Dict[str, float], huber_delta_slope_deg: float) -> str:
    if head_scales.get("signed", 1.0) >= 0.5:
        return (
            f"  Head scales (train): slope σ={head_scales['sigma_slope']:.4f}, "
            f"duration σ={head_scales['sigma_duration']:.4f}, "
            f"slope Huber ref={head_scales['ref_slope']:.4f}, "
            f"Huber δ={huber_delta_slope_deg}°"
        )
    return (
        f"  Head scales (train): mag σ={head_scales['sigma_mag']:.4f}, "
        f"duration σ={head_scales['sigma_duration']:.4f}, "
        f"mag Huber ref={head_scales['ref_mag']:.4f}, "
        f"direction CE ref={head_scales['ref_direction']:.4f}, "
        f"Huber δ={huber_delta_slope_deg}°"
    )


def weighted_val_rmse_stop_metric(
    val_rmse_slope: float,
    val_rmse_duration: float,
    slope_weight: float,
    duration_weight: float,
    head_scales: Dict[str, float],
) -> float:
    """Validation stop metric: weighted RMSEs, each divided by its train std.

    Predicting the train mean scores about 1, so the weights are real shares.
    """
    value = (
        float(slope_weight) * float(val_rmse_slope) / float(head_scales["sigma_slope"])
        + float(duration_weight) * float(val_rmse_duration) / float(head_scales["sigma_duration"])
    )
    if not np.isfinite(value):
        return float("inf")
    return value


def finite_val_loss(mean_val_loss) -> float:
    """Mean validation training loss, or inf when it is not finite."""
    value = float(mean_val_loss)
    if not np.isfinite(value):
        return float("inf")
    return value


def _masked_mean(per_sample: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return per_sample.mean()
    m = mask.reshape(per_sample.shape).float()
    return (per_sample * m).sum() / m.sum().clamp_min(1.0)


def _per_sample_huber(err: torch.Tensor, delta: float) -> torch.Tensor:
    abs_err = torch.abs(err)
    d = torch.tensor(float(delta), device=err.device, dtype=err.dtype)
    quad = torch.minimum(abs_err, d)
    return 0.5 * quad * quad + d * (abs_err - quad)


def dual_output_training_loss(
    output: torch.Tensor,
    y_batch: torch.Tensor,
    head_scales: Dict[str, float],
    slope_weight: float,
    duration_weight: float,
    huber_delta_slope_deg: float = DEFAULT_HUBER_DELTA_SLOPE_DEG,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """
    signed: slope Huber in degrees and duration MSE on z-scored days, each
        divided by its train-mean reference.
    dir_mag: direction cross-entropy and magnitude Huber share `slope_weight`
        equally; duration takes `duration_weight`. Each term is divided by its
        train-mean reference.
    """
    delta_deg = float(huber_delta_slope_deg)
    sigma_d = head_scales["sigma_duration"]
    if output.shape[-1] == 2 and y_batch.shape[-1] == 2:
        slope_err = output[..., 0] - y_batch[..., 0]
        dur_err = (output[..., 1] - y_batch[..., 1]) / sigma_d
        loss_slope = _masked_mean(_per_sample_huber(slope_err, delta_deg), mask) / head_scales["ref_slope"]
        loss_duration = _masked_mean(dur_err ** 2, mask) / head_scales["ref_duration"]
        loss = slope_weight * loss_slope + duration_weight * loss_duration
        return loss, {"slope_or_mag": loss_slope, "duration": loss_duration, "direction": None}

    mag_err = output[..., 0] - y_batch[..., 1]
    dur_err = (output[..., 1] - y_batch[..., 2]) / sigma_d
    dir_logits = output[..., 2:4]
    dir_true_idx = y_batch[..., 0].long()
    loss_mag = _masked_mean(_per_sample_huber(mag_err, delta_deg), mask) / head_scales["ref_mag"]
    loss_dur = _masked_mean(dur_err ** 2, mask) / head_scales["ref_duration"]
    logits = dir_logits.reshape(-1, 2)
    target = dir_true_idx.reshape(-1)
    if mask is not None:
        valid = mask.reshape(-1) > 0
        logits, target = logits[valid], target[valid]
    if int(target.numel()) > 0:
        loss_dir = F.cross_entropy(logits, target) / head_scales["ref_direction"]
    else:
        loss_dir = dir_logits.sum() * 0.0
    loss = (
        (0.5 * slope_weight) * loss_dir
        + (0.5 * slope_weight) * loss_mag
        + duration_weight * loss_dur
    )
    return loss, {"slope_or_mag": loss_mag, "duration": loss_dur, "direction": loss_dir}
