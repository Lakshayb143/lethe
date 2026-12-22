"""Pick a device and dtype, and synchronize it before reading a clock."""

from __future__ import annotations

import torch


def pick_device(prefer: str | None = None) -> torch.device:
    """Return ``cuda`` if available, else ``mps``, else ``cpu``.

    ``prefer`` forces a choice ("cuda", "mps" or "cpu").
    """
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA and MPS, fp32 on CPU (CPU bf16 matmuls are slow)."""
    return torch.float32 if device.type == "cpu" else torch.bfloat16


def synchronize(device: torch.device | str) -> None:
    """Wait for queued GPU work to finish.

    GPU calls return before the work is done, so a timer read without this
    measures how fast Python queued the kernels, not how fast they ran.
    """
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def bytes_per_element(dtype: torch.dtype) -> int:
    """Size in bytes of one element of ``dtype``."""
    return torch.empty((), dtype=dtype).element_size()
