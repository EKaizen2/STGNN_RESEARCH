"""Calendar-wall checks for the final pre-holdout refit."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.trainval_refit import refit_on_trainval


class _LastStepRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(2, 2)

    def forward(self, x):
        return self.head(x[:, -1, :])


def test_refit_applies_embargo_and_calendar_walls():
    total = 20
    rng = np.random.RandomState(7)
    x = rng.randn(total, 3, 2).astype(np.float32)
    y = np.zeros((total, 2), dtype=np.float32)
    y[:, 0] = x[:, -1, 0]
    y[:, 1] = 2.0
    anchors = np.arange(total)
    target_ends = (anchors + 1)[:, None]
    target_mask = np.ones((total, 1), dtype=np.float32)

    _, meta = refit_on_trainval(
        _LastStepRegressor,
        x,
        y,
        val_percent=20,
        batch_size=8,
        n_epochs=1,
        verbose=False,
        anchor_idx=anchors,
        target_end_idx=target_ends,
        target_mask=target_mask,
        listed_count=np.ones(total, dtype=int),
        coverage_min=1,
        slope_weight=0.5,
        duration_weight=0.5,
    )

    # Internal split is at anchor 15; D=2 removes anchors 14-15 from train.
    # Validation wall is 19; D=2 removes anchors 18-19 from validation.
    assert meta["embargo_days"] == 2
    assert meta["refit_train_size"] == 14
    assert meta["refit_val_size"] == 2
    assert meta["slope_weight"] == 0.5
    assert meta["duration_weight"] == 0.5
