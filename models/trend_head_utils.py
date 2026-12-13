"""Shared dual-head init for DNN and STGNN trend predictors.

The same protocol is applied to every architecture:

- regression weights use Xavier uniform with gain 0.5
- the slope head bias is 0
- the duration head bias is the segment-length prior (default 2.0)
- last-step skip maps use the same Xavier gain and zero bias, so the
  duration prior is not added a second time
"""
from __future__ import annotations

import torch.nn as nn

DURATION_BIAS = 2.0
HEAD_XAVIER_GAIN = 0.5


def _as_modules(heads):
    if isinstance(heads, (list, nn.ModuleList)):
        return list(heads)
    return [heads]


def _init_weight_and_bias(head, bias_value: float) -> None:
    nn.init.xavier_uniform_(head.weight, gain=HEAD_XAVIER_GAIN)
    if head.bias is not None:
        nn.init.constant_(head.bias, float(bias_value))


def init_trend_regression_heads(slope_heads, duration_heads, duration_bias: float = DURATION_BIAS):
    """Small-gain Xavier. Slope bias is 0. Duration bias is the segment prior."""
    for head in _as_modules(slope_heads):
        _init_weight_and_bias(head, 0.0)
    for head in _as_modules(duration_heads):
        _init_weight_and_bias(head, duration_bias)


def init_trend_skip_connections(slope_skip, duration_skip) -> None:
    """Last-step skips: Xavier gain 0.5 and zero bias on both maps."""
    for head in _as_modules(slope_skip) + _as_modules(duration_skip):
        _init_weight_and_bias(head, 0.0)
