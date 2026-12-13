"""Shared validation for spatial/temporal model execution modes."""

SPATIAL_MODES = frozenset({"full", "temporal_only"})


def validate_spatial_mode(spatial_mode: str) -> str:
    """Return a normalized spatial mode or raise a clear configuration error."""
    mode = str(spatial_mode).lower()
    if mode not in SPATIAL_MODES:
        choices = ", ".join(sorted(SPATIAL_MODES))
        raise ValueError(f"spatial_mode must be one of {{{choices}}}, got {spatial_mode!r}")
    return mode
