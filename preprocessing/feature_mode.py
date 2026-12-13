"""CLI feature-mode flags (--eng | --raw | --csv).

Calendar-anchor inputs are built in preprocessing/calendar_dataset.py.
eng keeps the six causal signals, raw drops them, and csv uses the numeric
CSV columns. These helpers name the mode and the cache suffix.
"""

FEATURE_MODES = ("eng", "raw", "csv")


def normalize_feature_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m not in FEATURE_MODES:
        raise ValueError(
            f"Unknown feature mode '{mode}'. Expected one of: {', '.join(FEATURE_MODES)}"
        )
    return m


def resolve_feature_mode_flags(eng: bool, raw: bool, csv: bool) -> str:
    """Resolve mutually exclusive CLI flags; default eng when none set."""
    chosen = [name for name, on in (("eng", eng), ("raw", raw), ("csv", csv)) if on]
    if len(chosen) > 1:
        raise ValueError("Use exactly one of --eng, --raw, or --csv (not multiple).")
    if len(chosen) == 0:
        return "eng"
    return chosen[0]


def feature_mode_suffix(feature_mode: str) -> str:
    return f"_{normalize_feature_mode(feature_mode)}"


def meta_feature_mode(metadata: dict, default: str = "eng") -> str:
    """Read feature_mode from cache metadata; map legacy engineered_only."""
    if not metadata:
        return default
    if "feature_mode" in metadata:
        return normalize_feature_mode(metadata["feature_mode"])
    if metadata.get("engineered_only"):
        return "eng"
    return "csv"
