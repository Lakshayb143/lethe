# Prefill vs decode: the longer version

The theory behind [lab 02](../../labs/02-prefill-vs-decode/). Read it before filling in the predictions.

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

## Words to know

- **TTFT:** time to first token. **ITL:** inter-token latency, the gap between tokens.
- **Memory-bound / compute-bound:** which resource runs out first.
- **Ridge point:** peak FLOPs divided by peak bandwidth, in FLOP/byte.
- **Kernel launch overhead:** the fixed CPU cost of starting each GPU operation.
  For a small model at batch 1 it can matter more than bandwidth. Look for it.
- Reading: Williams, Waterman and Patterson, *Roofline: An Insightful Visual
  Performance Model for Multicore Architectures*, Communications of the ACM, 2009.
