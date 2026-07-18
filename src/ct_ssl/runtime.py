from __future__ import annotations

import os
import sys
from typing import Optional


_GPU_LOCK_ENV = "CT_SSL_GPU_LOCK"


def force_cuda(device_index: Optional[int] = None) -> str:
    import torch

    if device_index is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_index)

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

    n = torch.cuda.device_count()
    if n == 0:
        raise SystemExit(2)
    idx = device_index if device_index is not None else 0
    idx = max(0, min(idx, n - 1))
    device = f"cuda:{idx}"
    torch.cuda.set_device(idx)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    name = torch.cuda.get_device_name(idx)
    cap = torch.cuda.get_device_capability(idx)
    total = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    print(
        f"[runtime] pinned to {device} · {name} · CC {cap[0]}.{cap[1]} · "
        f"{total:.1f} GB VRAM · cudnn.benchmark={torch.backends.cudnn.benchmark}"
    )
    return device


def assert_cuda_or_die() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("[runtime] CUDA disappeared mid-process")
    if torch.cuda.current_device() < 0:
        raise SystemExit("[runtime] no current CUDA device — call force_cuda() first")


def gpu_diag() -> dict:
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
