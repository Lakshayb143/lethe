"""Measure what the hardware actually delivers: ``uv run python -m lethe.bench``.

Spec sheets give peaks. These two microbenchmarks give the numbers you can
reach from PyTorch on this machine, which is the honest ceiling for your
predictions (and the only one you have for the M5).
"""

from __future__ import annotations

import argparse

import torch

from lethe.device import default_dtype, pick_device
from lethe.timing import repeat


def copy_bandwidth_gbs(device: torch.device, gigabytes: float = 1.0, iters: int = 20) -> float:
    """Achieved bandwidth of a large device-to-device copy.

    A copy reads N bytes and writes N bytes, so it moves 2N bytes per call.
    """
    n = int(gigabytes * 1e9) // 4
    src = torch.empty(n, dtype=torch.float32, device=device).uniform_()
    dst = torch.empty_like(src)
    times = repeat(lambda: dst.copy_(src), device, warmup=3, iters=iters)
    best = min(times)
    return 2 * n * 4 / best / 1e9


def matmul_tflops(device: torch.device, n: int = 8192, dtype=None, iters: int = 20) -> float:
    """Achieved TFLOPS of an n x n x n matmul. One matmul is 2*n^3 FLOPs."""
    dtype = dtype or default_dtype(device)
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    times = repeat(lambda: a @ b, device, warmup=3, iters=iters)
    return 2 * n**3 / min(times) / 1e12


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--gb", type=float, default=1.0)
    p.add_argument("--n", type=int, default=8192)
    args = p.parse_args()
    device = pick_device(args.device)
    print(f"device: {device}")
    print(f"copy bandwidth: {copy_bandwidth_gbs(device, args.gb):.1f} GB/s")
    print(f"matmul ({default_dtype(device)}): {matmul_tflops(device, args.n):.1f} TFLOPS")


if __name__ == "__main__":
    main()
