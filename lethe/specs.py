"""Hardware numbers for your predictions.

Every number has its source next to it. ``None`` means the vendor does not
publish it: measure it with ``lethe.bench`` instead and write the result in your
lab notes. Peak numbers are marketing ceilings at boost clock; the measured
ones from ``lethe.bench`` are the ones you can actually reach.

Units: memory in GB (10^9 bytes), bandwidth in GB/s, compute in TFLOPS
(10^12 floating point operations per second).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GPUSpec:
    name: str
    memory_gb: float
    bandwidth_gbs: float
    # Dense tensor-core throughput. "fp32acc" is what a PyTorch bf16/fp16
    # matmul uses by default.
    bf16_tflops_fp32acc: float | None
    fp16_tflops_fp16acc: float | None
    fp8_tflops: float | None
    fp4_tflops: float | None
    fp32_tflops: float | None  # plain CUDA cores / shader ALUs, no tensor cores
    source: str
    notes: list[str] = field(default_factory=list)


# NVIDIA RTX Blackwell GPU Architecture whitepaper, Appendix A, Table 3
# (GeForce RTX 5090 vs RTX 4090), dense numbers (the whitepaper lists
# "dense / sparse"; sparse needs 2:4 structured sparsity, which LLM weights
# don't have, so ignore it).
# https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
_NVIDIA_WP = (
    "NVIDIA RTX Blackwell GPU Architecture whitepaper, Appendix A Table 3: "
    "https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/"
    "nvidia-rtx-blackwell-gpu-architecture.pdf"
)

RTX_5090 = GPUSpec(
    name="NVIDIA GeForce RTX 5090",
    memory_gb=32,  # GDDR7
    bandwidth_gbs=1792,
    bf16_tflops_fp32acc=209.5,
    fp16_tflops_fp16acc=419.0,
    fp8_tflops=838.0,  # FP16 accumulate
    fp4_tflops=1676.0,  # FP32 accumulate
    fp32_tflops=104.8,
    source=_NVIDIA_WP,
    notes=[
        "GeForce cards run fp16/bf16 with fp32 accumulate at half the fp16-accumulate rate.",
        "Some of the 32 GB is taken by the CUDA context and driver; measure what is free.",
    ],
)

RTX_4090 = GPUSpec(
    name="NVIDIA GeForce RTX 4090",
    memory_gb=24,  # GDDR6X
    bandwidth_gbs=1008,
    bf16_tflops_fp32acc=165.2,
    fp16_tflops_fp16acc=330.3,
    fp8_tflops=660.6,  # FP16 accumulate
    fp4_tflops=None,  # Ada has no FP4 tensor cores (whitepaper: N/A)
    fp32_tflops=82.6,
    source=_NVIDIA_WP,
)

# Apple M5 newsroom post (Oct 2025) and MacBook Air with M5 post (Mar 2026):
# 153 GB/s unified memory bandwidth, up-to-10-core GPU with a Neural
# Accelerator in each core. Apple publishes no TFLOPS figures.
# https://www.apple.com/mu/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/
# https://www.apple.com/eg/newsroom/2026/03/apple-introduces-the-new-macbook-air-with-m5/
M5_AIR = GPUSpec(
    name="Apple M5 (MacBook Air, 24 GB)",
    memory_gb=24,  # unified, shared with the CPU and macOS; your configuration
    bandwidth_gbs=153,
    bf16_tflops_fp32acc=None,  # UNVERIFIED: not published, measure with lethe.bench
    fp16_tflops_fp16acc=None,  # UNVERIFIED: not published
    fp8_tflops=None,
    fp4_tflops=None,
    fp32_tflops=None,  # UNVERIFIED: not published
    source="Apple newsroom, M5 (Oct 2025) and MacBook Air with M5 (Mar 2026)",
    notes=[
        "GPU core count of your exact Air is not confirmed here; check About This Mac.",
        "Memory is shared: macOS only lets MPS use part of it. "
        "torch.mps.recommended_max_memory() tells you how much.",
        "The Air is fanless and throttles under long runs; note run length in your notes.",
    ],
)

ALL = {"rtx5090": RTX_5090, "rtx4090": RTX_4090, "m5air": M5_AIR}


def get(key: str) -> GPUSpec:
    """Look up a spec by short key: rtx5090, rtx4090 or m5air."""
    try:
        return ALL[key.lower()]
    except KeyError as err:
        raise KeyError(f"unknown spec {key!r}, pick one of {sorted(ALL)}") from err


def table() -> str:
    """The spec table as text, for pasting into notes."""
    cols = ["name", "memory_gb", "bandwidth_gbs", "bf16_tflops_fp32acc", "fp8_tflops"]
    rows = [cols] + [[str(getattr(s, c)) for c in cols] for s in ALL.values()]
    widths = [max(len(r[i]) for r in rows) for i in range(len(cols))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in rows)


if __name__ == "__main__":
    print(table())
