"""Holdout inference that never places the full test tensor on the GPU."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def resolve_eval_batch_size(x, requested, refit_meta=None) -> int:
    """Reuse the refit micro-batch when present; otherwise cap from tensor shape."""
    requested = max(1, int(requested))
    if isinstance(refit_meta, dict) and refit_meta.get("refit_batch_size"):
        requested = max(1, min(requested, int(refit_meta["refit_batch_size"])))
    arr = np.asarray(x)
    if arr.ndim == 4:
        from common.cuda_device import stgnn_accum_plan

        micro, _, _ = stgnn_accum_plan(requested, int(arr.shape[2]), int(arr.shape[1]))
        return int(micro)
    return int(requested)


def predict_in_batches(model, x, device, batch_size, line_count=None) -> np.ndarray:
    """Run ``model`` on CPU-hosted ``x``, moving one micro-batch to ``device`` at a time.

    ``x`` is ``[samples, nodes, window, channels]`` (STGNN) or ``[samples, window, channels]``
    (DNN). Outputs are concatenated on CPU.
    """
    model.eval()
    x_cpu = torch.as_tensor(x, dtype=torch.float32)
    if x_cpu.device.type != "cpu":
        x_cpu = x_cpu.cpu()
    n = int(x_cpu.shape[0])
    if n == 0:
        raise ValueError("predict_in_batches received an empty input tensor")
    step = max(int(batch_size), 1)
    counts = None if line_count is None else np.asarray(line_count)
    outputs = []
    with torch.no_grad():
        for start in range(0, n, step):
            end = min(n, start + step)
            xb = x_cpu[start:end]
            if counts is not None:
                from preprocessing.calendar_dataset import crop_line_time

                k = int(counts[start:end].max()) if end > start else 1
                xb = crop_line_time(xb, k)
            xb = xb.to(device, non_blocking=True)
            yb = model(xb)
            outputs.append(yb.detach().cpu())
            del xb, yb
    return torch.cat(outputs, dim=0).numpy()
