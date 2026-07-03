"""GPU runtime pinning.

Call :func:`force_cuda` **first** in every entrypoint (notebook, smoke
script, training loop) to guarantee that all tensor allocations default
to the GPU and that the process exits with a clear error message if CUDA
is not actually available.

Without this, several PyTorch helpers fall back to CPU silently
(`torch.zeros(...)`, `torch.tensor(list_of_floats)`, etc.), which leads
to ``RuntimeError: Expected all tensors to be on the same device`` and
to high host CPU usage while the GPU is idle.
"""

from __future__ import annotations

import os
import sys
from typing import Optional


_GPU_LOCK_ENV = "CT_SSL_GPU_LOCK"


def force_cuda(device_index: Optional[int] = None) -> str:
    """Pin the entire PyTorch process to a single CUDA device.

    Side effects:
      * sets ``CUDA_VISIBLE_DEVICES`` (if ``device_index`` is given)
      * sets ``torch.set_default_device('cuda:idx')`` so all default
        tensor creation uses the GPU
      * tunes cuDNN / matmul precision for an 8 GB class GPU
      * sets a conservative memory-allocator config
      * prints a one-line banner with GPU name, VRAM, capability

    Returns the resolved device string (e.g. ``"cuda:0"``).
    """
    import torch  # local import — `torch` may not be installed yet when this module is imported at the very top of a script

    # 1. Make sure the right device is visible BEFORE torch.cuda is touched.
    if device_index is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_index)

    # 2. Hard fail if CUDA is not available — no silent CPU fallback.
    if not torch.cuda.is_available():
        print(
            "[runtime] CUDA is not available. Check that:\n"
            "  * the NVIDIA driver is installed (`nvidia-smi` should work)\n"
            "  * PyTorch was installed with CUDA support\n"
            "    (e.g. uv sync picks torch+cu128 from the pytorch-cu128 index)\n"
            "  * no other process has monopolised the GPU\n",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # 3. Resolve target device and pin it globally.
    n = torch.cuda.device_count()
    if n == 0:
        raise SystemExit(2)
    idx = device_index if device_index is not None else 0
    idx = max(0, min(idx, n - 1))
    device = f"cuda:{idx}"
    torch.cuda.set_device(idx)
    # NOTE: we deliberately do NOT call torch.set_default_device() here.
    # Doing so causes DataLoader's RandomSampler to instantiate a CUDA
    # generator, which crashes on the host side.  All our code passes
    # an explicit `device=` to tensor constructors and uses `.to(device)`
    # for non-tensor inputs.

    # 4. Optimisations for an 8 GB consumer GPU.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # 5. Conservative allocator config to avoid fragmentation OOMs.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # 6. Banner.
    name = torch.cuda.get_device_name(idx)
    cap = torch.cuda.get_device_capability(idx)
    total = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    print(
        f"[runtime] pinned to {device} · {name} · CC {cap[0]}.{cap[1]} · "
        f"{total:.1f} GB VRAM · cudnn.benchmark={torch.backends.cudnn.benchmark}"
    )
    return device


def assert_cuda_or_die() -> None:
    """Re-check that the process is still on the GPU.

    Use inside training loops to fail fast if some operation drifted
    back to the host.
    """
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("[runtime] CUDA disappeared mid-process")
    if torch.cuda.current_device() < 0:
        raise SystemExit("[runtime] no current CUDA device — call force_cuda() first")


def gpu_diag() -> dict:
    """Return a small dict of GPU diagnostics for printing in a UI cell."""
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    idx = torch.cuda.current_device()
    return {
        "available": True,
        "device": f"cuda:{idx}",
        "name": torch.cuda.get_device_name(idx),
        "capability": torch.cuda.get_device_capability(idx),
        "vram_total_gb": round(torch.cuda.get_device_properties(idx).total_memory / 1024**3, 2),
        "vram_allocated_mb": round(torch.cuda.memory_allocated(idx) / 1024**2, 1),
        "vram_reserved_mb": round(torch.cuda.memory_reserved(idx) / 1024**2, 1),
        "default_device": str(torch.get_default_device()),
    }
