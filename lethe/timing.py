"""Timers that respect asynchronous GPUs.

Two tools:

``Timer``: wall-clock a block of code, synchronizing the device before and
after so the number covers the GPU work, not just the Python that queued it.

``GenerationTimer``: record the moments a generation run cares about (start,
first token, every later token) and turn them into TTFT, inter-token latency
and decode tokens/s.
"""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from lethe.device import synchronize


class Timer:
    """Context-manager timer.

    Example::

        with Timer(device) as t:
            logits = model(x)
        print(t.ms)
    """

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.seconds: float = float("nan")

    def __enter__(self) -> Timer:
        synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        synchronize(self.device)
        self.seconds = time.perf_counter() - self._start

    @property
    def ms(self) -> float:
        return self.seconds * 1e3


@contextmanager
def cuda_event_timer(results: list[float]):
    """Time a block with CUDA events (GPU-side clock, no host sync in the middle).

    Appends milliseconds to ``results``. CUDA only.
    """
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    end.synchronize()
    results.append(start.elapsed_time(end))


def repeat(fn, device, warmup: int = 3, iters: int = 10) -> list[float]:
    """Run ``fn()`` ``warmup`` times untimed, then ``iters`` times timed. Returns seconds.

    The first calls pay for kernel compilation, allocator growth and caches
    warming up, so never trust a single cold run.
    """
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        with Timer(device) as t:
            fn()
        out.append(t.seconds)
    return out


@dataclass
class GenerationTimer:
    """Collect timestamps during one generation.

    Call ``start()`` right before prefill, ``token()`` each time a token is
    ready (the first call marks the first token), then read the properties.
    ``token()`` synchronizes the device, which is what a user waiting for a
    token experiences.
    """

    device: torch.device | str = "cpu"
    t_start: float | None = None
    t_tokens: list[float] = field(default_factory=list)

    def start(self) -> None:
        synchronize(self.device)
        self.t_start = time.perf_counter()
        self.t_tokens.clear()

    def token(self) -> None:
        synchronize(self.device)
        self.t_tokens.append(time.perf_counter())

    @property
    def n_tokens(self) -> int:
        return len(self.t_tokens)

    @property
    def ttft(self) -> float:
        """Time to first token, seconds. This is mostly prefill."""
        if self.t_start is None or not self.t_tokens:
            return float("nan")
        return self.t_tokens[0] - self.t_start

    @property
    def inter_token(self) -> list[float]:
        """Gaps between consecutive tokens after the first, seconds."""
        return [b - a for a, b in zip(self.t_tokens, self.t_tokens[1:])]

    @property
    def decode_tokens_per_s(self) -> float:
        """Tokens after the first divided by the time they took."""
        gaps = self.inter_token
        return len(gaps) / sum(gaps) if gaps else float("nan")

    def summary(self) -> dict:
        gaps = self.inter_token
        q = statistics.quantiles(gaps, n=10) if len(gaps) >= 10 else [float("nan")] * 9
        return {
            "n_tokens": self.n_tokens,
            "ttft_ms": self.ttft * 1e3,
            "itl_median_ms": statistics.median(gaps) * 1e3 if gaps else float("nan"),
            "itl_p90_ms": q[8] * 1e3,
            "decode_tok_s": self.decode_tokens_per_s,
        }
