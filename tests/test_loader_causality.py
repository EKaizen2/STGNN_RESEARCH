"""Causal missing-value handling in the long-format market loader."""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.loader import load_multi_stock_features_csv


def test_default_pad_never_backfills_from_a_later_date():
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=4),
            "Ticker": ["AAA"] * 4,
            "Close": [np.nan, 10.0, np.nan, 12.0],
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "panel.csv")
        frame.to_csv(path, index=False)
        loaded, _ = load_multi_stock_features_csv(path)
    values = loaded["AAA"]["Close"].to_numpy()
    assert np.isnan(values[0])
    assert values[1:].tolist() == [10.0, 10.0, 12.0]
