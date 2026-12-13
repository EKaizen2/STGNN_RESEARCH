import pandas as pd

CAUSAL_FILL_VERSION = 1


def load_data(filename, is_pickle=False, main_time_series=None, na_values=None, header=0, main_only=True, separator=',', fill_na_method='pad'):
    if is_pickle:
        data = pd.read_pickle(filename)
    else:
        if main_only:
            data = pd.read_csv(filename, sep=separator, usecols=[main_time_series],
                             na_values=na_values, header=header)
            data = data.squeeze()
        else:
            data = pd.read_csv(filename, sep=separator, na_values=na_values, header=header)
    if fill_na_method is not None:
        data = data.fillna(method=fill_na_method)
    return data


# New: load multi-stock multi-feature CSV (long format)
def load_multi_stock_features_csv(
    filename,
    date_col='Date',
    ticker_col='Ticker',
    feature_cols=None,
    parse_dates=True,
    separator=',',
    fill_na_method='pad',
):
    """
    Load a long-format CSV with columns [date, ticker, features...].
    Returns a dictionary: {ticker: DataFrame indexed by date with feature columns}.
    """
    df = pd.read_csv(filename, sep=separator)
    if parse_dates and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    # Determine feature columns if not provided
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in [date_col, ticker_col]]
    # Keep only necessary columns
    cols = [date_col, ticker_col] + feature_cols
    df = df[cols].copy()
    # Sort for consistency
    df = df.sort_values([ticker_col, date_col])
    # Split by ticker
    ticker_to_df = {}
    for ticker, grp in df.groupby(ticker_col):
        g = grp[[date_col] + feature_cols].copy()
        g = g.set_index(date_col).sort_index()
        if fill_na_method is not None:
            method = str(fill_na_method).strip().lower()
            if method in ("pad", "ffill"):
                # Causal fill only: never copy a later observation backward.
                g = g.ffill()
            elif method in ("backfill", "bfill"):
                g = g.bfill()
            else:
                g = g.fillna(method=fill_na_method)
        ticker_to_df[str(ticker)] = g
    return ticker_to_df, feature_cols

