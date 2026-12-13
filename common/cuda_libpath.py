"""
Preload conda CUDA 11.1 runtime libraries before torch_sparse / PyG import.

torch-scatter and torch-sparse wheels expect libcusparse.so.11 (and friends) on
LD_LIBRARY_PATH. Conda's activate.d hook sets that, but some shells/IDE terminals
skip it — this module loads the libs from $CONDA_PREFIX/lib via ctypes instead.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Optional

_CUDA_PRELOADED = False

# Libraries commonly required by torch-sparse built for CUDA 11.1 + torch 1.9.
_CANDIDATE_SONAMES = (
    "libcusparse.so.11",
    "libcublas.so.11",
    "libcublasLt.so.11",
    "libcurand.so.10",
    "libcufft.so.10",
    "libcusolver.so.11",
    "libnvrtc.so.11.2",
    "libcudart.so.11.0",
)


def ensure_conda_cuda_libraries(conda_prefix: Optional[str] = None) -> bool:
    """
    Load CUDA runtime .so files from the active conda env into the process.

    Returns True if CONDA_PREFIX/lib exists and at least libcusparse was loaded.
    Safe to call multiple times.
    """
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return True

    prefix = conda_prefix or os.environ.get("CONDA_PREFIX")
    if not prefix:
        return False

    lib_dir = os.path.join(prefix, "lib")
    if not os.path.isdir(lib_dir):
        return False

    loaded_cusparse = False
    for soname in _CANDIDATE_SONAMES:
        path = os.path.join(lib_dir, soname)
        if not os.path.isfile(path):
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            if soname.startswith("libcusparse"):
                loaded_cusparse = True
        except OSError:
            continue

    if loaded_cusparse:
        _CUDA_PRELOADED = True
        # Help any child processes / late dlopen that still consult LD_LIBRARY_PATH.
        os.environ["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    return loaded_cusparse


def require_conda_cuda_libraries() -> None:
    """Call before importing torch_geometric; exit with a clear message if libs missing."""
    if ensure_conda_cuda_libraries():
        return
    prefix = os.environ.get("CONDA_PREFIX", "<unset>")
    sys.stderr.write(
        "ERROR: Could not load CUDA 11.1 runtime libraries for PyTorch Geometric.\n"
        f"  CONDA_PREFIX={prefix}\n"
        "  Fix: conda activate lab_env && conda install -c conda-forge cudatoolkit=11.1\n"
        "  Or:  export LD_LIBRARY_PATH=\"$CONDA_PREFIX/lib:$LD_LIBRARY_PATH\"\n"
    )
    raise OSError("libcusparse.so.11: cannot open shared object file (conda CUDA libs not found)")
