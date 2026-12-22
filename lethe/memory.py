"""Memory logger for CUDA and MPS.

What each backend can tell you:

CUDA
    ``allocated``: bytes held by live tensors.
    ``reserved``: bytes PyTorch's caching allocator holds from the driver
    (always >= allocated; the difference is cached free blocks).
    ``peak_allocated``: high-water mark since the last ``reset_peak``.
    ``device_free`` / ``device_total``: what the driver reports for the whole GPU,
    including other processes and the CUDA context.

MPS
    ``allocated``: ``torch.mps.current_allocated_memory()``, live tensors.
    ``reserved``: ``torch.mps.driver_allocated_memory()``, what Metal holds for
    this process.
    There is no peak counter on MPS, so the logger keeps the highest value it
    has seen at your ``mark`` calls. Mark often, or the peak will be too low.

CPU
    Everything is reported as 0; the logger still records marks so lab scripts
    run unchanged.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch

GB = 1e9
MiB = 2**20


@dataclass
class MemorySample:
    label: str
    t: float
    allocated: int
    reserved: int
    peak_allocated: int
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


class MemoryLogger:
    """Record memory at named points.

    Example::

        mem = MemoryLogger(device)
        mem.mark("weights loaded")
        ...
        mem.mark("after prefill", seq_len=4096)
        mem.save_csv("results/lab01/memory.csv")
    """

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.samples: list[MemorySample] = []
        self._t0 = time.perf_counter()
        self._mps_peak = 0
        self.reset_peak()

    # --- raw readings -------------------------------------------------------

    def allocated(self) -> int:
        if self.device.type == "cuda":
            return torch.cuda.memory_allocated(self.device)
        if self.device.type == "mps":
            return torch.mps.current_allocated_memory()
        return 0

    def reserved(self) -> int:
        if self.device.type == "cuda":
            return torch.cuda.memory_reserved(self.device)
        if self.device.type == "mps":
            return torch.mps.driver_allocated_memory()
        return 0

    def peak_allocated(self) -> int:
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device)
        return self._mps_peak

    def device_free_total(self) -> tuple[int, int] | None:
        """(free, total) bytes for the whole device, CUDA only."""
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            return int(free), int(total)
        return None

    def budget(self) -> int | None:
        """Bytes this process can use at most, if the backend says."""
        if self.device.type == "cuda":
            return self.device_free_total()[1]
        if self.device.type == "mps":
            return torch.mps.recommended_max_memory()
        return None

    # --- logging ------------------------------------------------------------

    def reset_peak(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self._mps_peak = self.allocated()

    def mark(self, label: str, **extra) -> MemorySample:
        """Record a sample. Extra keyword arguments (seq_len=..., batch=...) are kept."""
        from lethe.device import synchronize

        synchronize(self.device)
        alloc = self.allocated()
        self._mps_peak = max(self._mps_peak, alloc)
        sample = MemorySample(
            label=label,
            t=time.perf_counter() - self._t0,
            allocated=alloc,
            reserved=self.reserved(),
            peak_allocated=self.peak_allocated(),
            extra=extra,
        )
        self.samples.append(sample)
        return sample

    def delta(self, start_label: str, end_label: str) -> int:
        """Allocated bytes at ``end_label`` minus at ``start_label`` (last match of each)."""
        by_label = {s.label: s for s in self.samples}
        return by_label[end_label].allocated - by_label[start_label].allocated

    def rows(self) -> list[dict]:
        out = []
        for s in self.samples:
            row = {k: v for k, v in s.as_dict().items() if k != "extra"}
            row.update(s.extra)
            out.append(row)
        return out

    def save_csv(self, path: str) -> None:
        from lethe.results import write_csv

        write_csv(path, self.rows())

    def summary(self) -> str:
        lines = [f"{'label':<28} {'alloc MiB':>10} {'reserved MiB':>13} {'peak MiB':>10}"]
        for s in self.samples:
            lines.append(
                f"{s.label:<28} {s.allocated / MiB:>10.1f} {s.reserved / MiB:>13.1f} "
                f"{s.peak_allocated / MiB:>10.1f}"
            )
        return "\n".join(lines)


def tensor_bytes(*tensors: torch.Tensor) -> int:
    """Bytes held by these tensors' data (not counting views twice is your job)."""
    return sum(t.numel() * t.element_size() for t in tensors)
