"""Require a live GPU for training and keep modules on that device."""
from __future__ import annotations

from typing import Optional


def _cuda_unavailable_reason() -> str:
    """Explain a failed torch CUDA init. lab_env can be fine while nvidia-uvm is not."""
    import os

    lines = [
        "CUDA is required for training but torch.cuda.is_available() is False.",
    ]
    uvm = "/dev/nvidia-uvm"
    if os.path.exists(uvm):
        try:
            os.open(uvm, os.O_RDWR)
        except OSError as exc:
            lines.extend(
                [
                    f"  {uvm} open failed: {exc}",
                    "  nvidia-smi can still work; PyTorch needs the nvidia_uvm module.",
                    "  This often follows laptop sleep or a killed GPU job.",
                    "  Reload the module (closes GPU apps, needs sudo):",
                    "    sudo rmmod nvidia_uvm && sudo modprobe nvidia_uvm",
                    "  If rmmod says the module is in use, close Chrome/Cursor GPU tabs",
                    "  or reboot.",
                ]
            )
            return "\n".join(lines)
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if ".mount_cursor" in ld:
        lines.append(
            "  This Cursor terminal injects AppImage paths into LD_LIBRARY_PATH. "
            "After fixing nvidia-uvm, run: "
            'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"'
        )
    lines.append("  Activate lab_env and confirm `nvidia-smi` lists the GPU.")
    return "\n".join(lines)


def resolve_training_device(deterministic: bool = False, verbose: bool = True) -> str:
    """Return ``cuda:0``. Training entry points must not fall back to CPU."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(_cuda_unavailable_reason())
    torch.cuda.set_device(0)
    configure_cuda_runtime(deterministic=deterministic)
    device = "cuda:0"
    if verbose:
        cap = torch.cuda.get_device_capability(0)
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"  CUDA device={device} | capability={cap[0]}.{cap[1]} | "
            f"cudnn={torch.backends.cudnn.enabled} | "
            f"benchmark={torch.backends.cudnn.benchmark}"
        )
    return device


def configure_cuda_runtime(deterministic: bool = False) -> None:
    """Turn cuDNN on. Benchmark stays off when the run is deterministic."""
    import torch

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = not deterministic
    allow_tf32 = not deterministic
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = allow_tf32


def place_module_on_device(model, device):
    """Move a module onto ``device`` and fail if a CUDA request landed on CPU."""
    import torch

    target = torch.device(device)
    model = model.to(target)
    try:
        param = next(model.parameters())
    except StopIteration:
        return model
    if target.type == "cuda" and param.device.type != "cuda":
        raise RuntimeError(
            f"Model parameters are on {param.device}, expected {target}"
        )
    return model


def cuda_loader_kwargs(x) -> dict:
    """Pin host tensors so DataLoader can overlap CPU-to-GPU copies."""
    import torch

    is_cuda = bool(getattr(x, "is_cuda", False))
    return {
        "pin_memory": (not is_cuda) and torch.cuda.is_available(),
        "num_workers": 0,
    }


def suggest_stgnn_micro_batch(requested, window, num_nodes, total_memory=None) -> int:
    """Largest power-of-two-halved batch that fits GWN maps on this GPU at W and N.

    JSON ``batch_size`` stays the Adam *effective* batch. This value is only the
    micro-batch that actually sits on the GPU. Activations scale as
    ``batch × channels × nodes × window``; at W=300 and 36 nodes, batch 32 already
    needs more than an 8 GiB card once the backward graph is stored.
    """
    import torch

    requested = max(1, int(requested))
    window = max(1, int(window))
    num_nodes = max(1, int(num_nodes))
    # 6 WaveNet layers × ~768 channel-eq × fwd+bwd × float32 × N × W
    bytes_per_sample = 6 * 768 * 2 * 4 * num_nodes * window
    if total_memory is None:
        if torch.cuda.is_available():
            total_memory = int(torch.cuda.get_device_properties(0).total_memory)
        else:
            total_memory = 8 * 1024 ** 3
    overhead = 3 * 1024 ** 3
    budget = max(512 * 1024 * 1024, int(total_memory) - overhead)
    cap = max(1, int(budget // max(bytes_per_sample, 1)))
    batch = requested
    while batch > cap:
        batch = max(1, batch // 2)
    return int(batch)


def stgnn_accum_plan(requested_batch, window, num_nodes, total_memory=None):
    """Return ``(micro_batch, accum_steps, effective_batch)``.

    Adam sees ``effective_batch`` samples per update (JSON batch_size). The GPU
    only holds ``micro_batch`` at a time.
    """
    requested = max(1, int(requested_batch))
    micro = suggest_stgnn_micro_batch(requested, window, num_nodes, total_memory=total_memory)
    accum = max(1, (requested + micro - 1) // micro)
    return int(micro), int(accum), requested


def scaled_backward(loss, n_samples, effective_batch):
    """Scale a mean-reduced micro-batch loss so N micro-batches match one large batch."""
    scale = float(n_samples) / float(max(1, int(effective_batch)))
    (loss * scale).backward()
    return int(n_samples)


def adam_step_if_ready(optimizer, parameters, samples_held, effective_batch, last):
    """Clip and step when the accumulated sample count hits the JSON batch."""
    import torch

    if samples_held <= 0:
        return 0
    if samples_held >= int(effective_batch) or last:
        torch.nn.utils.clip_grad_norm_(
            parameters, max_norm=5.0, error_if_nonfinite=False,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return 0
    return int(samples_held)


def release_cuda_module(module=None):
    """Move a module to CPU, drop the Python ref, and return cached VRAM."""
    import gc
    import torch

    if module is not None:
        try:
            module.cpu()
        except Exception:
            pass
        try:
            del module
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            try:
                ipc_collect()
            except RuntimeError:
                pass


def cuda_memory_mb():
    """Return ``(allocated_mb, reserved_mb)`` on device 0, or ``(0, 0)``."""
    import torch

    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        float(torch.cuda.memory_allocated(0) / 1024 ** 2),
        float(torch.cuda.memory_reserved(0) / 1024 ** 2),
    )
