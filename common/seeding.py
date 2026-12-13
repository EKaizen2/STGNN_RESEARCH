"""
Utility helpers for deterministic experiment seeding across the project.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np  # type: ignore

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover - torch is an optional dependency for some scripts
    torch = None  # type: ignore


def seed_everything(
    seed: int,
    deterministic: bool = True,
    strict_torch_deterministic: Optional[bool] = None,
    verbose: bool = False,
) -> None:
    """
    Seed Python, NumPy, and PyTorch (if available) for reproducible experiments.

    Args:
        seed: Base integer seed to apply.
        deterministic: When True, enable cudnn deterministic mode and fixed seeds.
        strict_torch_deterministic: When True, also call torch.use_deterministic_algorithms(True).
            Defaults to ``deterministic``. Set False for PyG models (STGAT) whose
            torch_scatter CUDA kernels are not deterministic on torch 1.9.x.
        verbose: When True, print the seeding actions (useful for debugging).
    """
    if strict_torch_deterministic is None:
        strict_torch_deterministic = deterministic
    if verbose:
        print(
            f"[SEED] Seeding everything with seed={seed} "
            f"(deterministic={deterministic}, strict_torch_deterministic={strict_torch_deterministic})"
        )

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            try:
                torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
                torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
            except Exception:
                pass
            if strict_torch_deterministic:
                try:
                    torch.use_deterministic_algorithms(True)  # type: ignore[attr-defined]
                except Exception:
                    # Not available on older torch versions
                    pass
