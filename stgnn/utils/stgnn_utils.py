import numpy as np


def valid_feature_mask(X, line_count=None):
    """
    True on observed tokens, False on stored left-pad zeros.

    Trend / point+trend sequences are right-aligned inside K_MAX. Fitting a
    z-score on those pads pulls mean toward 0 and then maps the pads to
    (0-mean)/std, so the model reads them as real tokens. Pointdata has no
    line pads; exact-zero calendar slots (missing closes) are still excluded.
    """
    X = np.asarray(X)
    energy = np.abs(X).sum(axis=-1) > 0
    if line_count is None:
        return energy
    time = int(X.shape[-2])
    counts = np.clip(np.asarray(line_count, dtype=np.int32).reshape(X.shape[0]), 0, time)
    t = np.arange(time)
    if X.ndim == 3:
        aligned = t[None, :] >= (time - counts)[:, None]
    elif X.ndim == 4:
        aligned = t[None, None, :] >= (time - counts)[:, None, None]
    else:
        raise ValueError(f"Expected 3D or 4D window tensor, got shape {X.shape}")
    return np.logical_and(energy, aligned)


def compute_window_normalization_stats(X, feature_dim, eps=1e-6, valid_mask=None, line_count=None):
    """
    Fit z-score statistics for the first `feature_dim` channels of a window tensor.

    Every channel is standardized, including trend slope and duration. Fit
    only on a training slice and reuse the result for validation and test.

    Args:
        X: ndarray shaped [..., num_features] (3D or 4D supported).
        feature_dim: number of leading feature channels to normalize.
        eps: numerical stability term for std.
        valid_mask: optional boolean mask over the non-feature axes.
        line_count: optional per-sample line counts used to drop left pads.

    Returns:
        mean: np.ndarray of shape (feature_dim,)
        std: np.ndarray of shape (feature_dim,)
    """
    if feature_dim <= 0:
        return None, None

    X = np.asarray(X, dtype=np.float32)
    if valid_mask is None:
        valid_mask = valid_feature_mask(X, line_count=line_count)
    flat = X.reshape(-1, X.shape[-1])
    focused = flat[:, :feature_dim]
    keep = np.asarray(valid_mask, dtype=bool).reshape(-1)
    if keep.shape[0] == focused.shape[0] and np.any(keep):
        focused = focused[keep]

    mean = focused.mean(axis=0)
    std = focused.std(axis=0)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_window_normalization(X, mean, std, feature_dim, valid_mask=None, line_count=None):
    """
    Apply pre-computed normalization statistics to windowed inputs.

    Left-pad / missing-close slots stay zero after the transform so they are
    not turned into (0-mean)/std pseudo-tokens.

    Args:
        X: ndarray shaped [..., num_features]
        mean/std: arrays of length `feature_dim`
        feature_dim: number of leading channels normalized
        valid_mask: optional boolean mask over the non-feature axes
        line_count: optional per-sample line counts used to drop left pads

    Returns:
        Normalized copy of X.
    """
    if mean is None or std is None or feature_dim <= 0:
        return np.asarray(X, dtype=np.float32)

    X = np.asarray(X, dtype=np.float32)
    if valid_mask is None:
        valid_mask = valid_feature_mask(X, line_count=line_count)
    out = X.copy()
    out[..., :feature_dim] = (out[..., :feature_dim] - mean) / std
    keep = np.asarray(valid_mask, dtype=bool)
    if keep.shape != out.shape[:-1]:
        keep = keep.reshape(out.shape[:-1])
    out[~keep] = 0.0
    return out
