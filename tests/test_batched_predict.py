"""Holdout inference must keep the full test tensor on CPU."""

import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.batched_predict import predict_in_batches, resolve_eval_batch_size


class _TinyPanel(nn.Module):
    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        return pooled.unsqueeze(-1).expand(-1, -1, 2).contiguous()


def test_predict_in_batches_matches_full_forward():
    model = _TinyPanel()
    x = np.random.randn(11, 4, 8, 3).astype(np.float32)
    full = model(torch.as_tensor(x)).detach().numpy()
    batched = predict_in_batches(model, x, "cpu", batch_size=3)
    assert batched.shape == full.shape
    np.testing.assert_allclose(batched, full, rtol=1e-5, atol=1e-5)


def test_eval_batch_uses_refit_micro_batch_and_caps_w300():
    x = np.zeros((10, 36, 300, 7), dtype=np.float32)
    eight_gb = 8 * 1024 ** 3
    from common.cuda_device import stgnn_accum_plan

    micro, _, _ = stgnn_accum_plan(128, 300, 36, total_memory=eight_gb)
    got = resolve_eval_batch_size(x, 128, refit_meta={"refit_batch_size": 32})
    assert got <= 32
    assert got <= micro
