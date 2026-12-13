"""Backward-compatible re-export; prefer models.trend_head_utils."""
from models.trend_head_utils import (
    DURATION_BIAS,
    HEAD_XAVIER_GAIN,
    init_trend_regression_heads,
    init_trend_skip_connections,
)

__all__ = [
    "DURATION_BIAS",
    "HEAD_XAVIER_GAIN",
    "init_trend_regression_heads",
    "init_trend_skip_connections",
]
