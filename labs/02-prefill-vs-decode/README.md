# Lab 2: prefill vs decode

## The idea

Generating text has two phases that feel the same from the outside but stress
the hardware in opposite ways.

**Prefill** reads your whole prompt in one forward pass. Every prompt token
goes through every weight matrix at once, so each weight loaded from memory is
used many times. The GPU's math units are the bottleneck. The time this takes
is most of the **time to first token (TTFT)**.

**Decode** produces one token per forward pass. To make that one token the GPU
still has to read every weight, plus the whole KV cache, from memory. Each
weight is used once and thrown away. The math units mostly wait, and memory
bandwidth is the bottleneck. That's why decode speed (tokens/s) barely changes
with a faster GPU of the same bandwidth, and why batching helps so much.

The tool that ties both together is the **roofline**: a chart of what a
machine can do as a function of **arithmetic intensity**, the FLOPs a piece of
work does per byte it moves. Below the **ridge point** you're memory-bound;
above it, compute-bound. Your job is to place prefill and decode on it from the
model config and the spec sheet alone.

## What you'll do

1. Fill in [predict.md](predict.md): a decode ceiling from bandwidth, and the
   prompt length where prefill should switch from memory-bound to compute-bound.
2. Measure TTFT across prompt lengths and decode tokens/s across context lengths.
3. Measure the real hardware ceilings with `uv run python -m lethe.bench`.
4. Explain the gaps in [notes.md](notes.md).

## Run

```bash
uv run python -m lethe.bench                     # achievable bandwidth and TFLOPS
uv run python labs/02-prefill-vs-decode/run.py --preset mac --spec m5air
uv run python labs/02-prefill-vs-decode/run.py --preset mac --spec m5air --engine reference
uv run python labs/02-prefill-vs-decode/run.py --preset 5090 --spec rtx5090
```

Outputs: `timing.csv`, `ttft.png`, `decode.png`, `summary.json`.

## Words to know

- **TTFT:** time to first token. **ITL:** inter-token latency, the gap between tokens.
- **Memory-bound / compute-bound:** which resource runs out first.
- **Ridge point:** peak FLOPs divided by peak bandwidth, in FLOP/byte.
- **Kernel launch overhead:** the fixed CPU cost of starting each GPU operation.
  For a small model at batch 1 it can matter more than bandwidth. Look for it.
- Reading: Williams, Waterman and Patterson, *Roofline: An Insightful Visual
  Performance Model for Multicore Architectures*, Communications of the ACM, 2009.
