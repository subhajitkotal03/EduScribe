"""GPU VRAM monitoring and safe model lifecycle helpers for 6 GB GPUs."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from typing import Any, Iterator

import torch

logger = logging.getLogger(__name__)


def get_vram_stats() -> dict[str, float]:
    """Return GPU memory usage statistics in MiB (zeros when CUDA is unavailable)."""
    if not torch.cuda.is_available():
        return {"available": 0.0, "allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0, "free_mb": 0.0}
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "available": 1.0,
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 1),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 1),
            "total_mb": round(total_bytes / (1024**2), 1),
            "free_mb": round(free_bytes / (1024**2), 1),
        }
    except Exception:
        return {"available": 0.0, "allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0, "free_mb": 0.0}


def get_gpu_name() -> str:
    """Return friendly GPU name or 'CPU'."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def reset_peak_memory() -> None:
    """Reset CUDA peak memory tracker if CUDA is active."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mb() -> float:
    """Return peak CUDA memory allocated since last reset (in MiB)."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    return 0.0


def release_gpu_memory(*objs: Any) -> None:
    """Explicitly release references, collect garbage, and clear CUDA cache."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


@contextmanager
def managed_gpu_stage(stage_name: str) -> Iterator[dict[str, float]]:
    """Track peak VRAM during a stage and guarantee CUDA cache cleanup on exit."""
    reset_peak_memory()
    metrics: dict[str, float] = {"peak_mb": 0.0}
    try:
        yield metrics
    finally:
        metrics["peak_mb"] = get_peak_memory_mb()
        release_gpu_memory()
        logger.info("Stage '%s' released GPU memory (peak: %.1f MiB)", stage_name, metrics["peak_mb"])


_RUNTIME_CONFIGURED = False


def configure_runtime_performance() -> None:
    """Tune PyTorch CUDA (Ampere TF32/Tensor Cores) and CPU thread count once."""
    global _RUNTIME_CONFIGURED
    if _RUNTIME_CONFIGURED:
        return
    import os

    cpu_count = os.cpu_count() or 4
    safe_threads = max(2, min(8, cpu_count // 2))
    try:
        torch.set_num_threads(safe_threads)
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    _RUNTIME_CONFIGURED = True
