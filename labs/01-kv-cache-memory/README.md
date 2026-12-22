# Lab 1: how the KV cache grows

## The idea

A language model writes one token at a time. To pick token number 1,001 it
has to look back at the 1,000 tokens before it, through attention. Attention
compares the new token's *query* against a *key* for every earlier token, then
mixes their *values*.

The keys and values of earlier tokens never change. So instead of computing
them again on every step, the engine computes them once and stores them. That
store is the KV cache. It trades memory for speed: without it, each new token
would cost a full pass over the whole history.

The catch is that the cache grows with every token, in every layer, for every
sequence in the batch. On a single GPU, the weights take a fixed chunk of
memory, and the KV cache eats the rest. How long a context you can serve, and
how many users at once, comes down to this lab's numbers.

Two things in modern models shrink the cache, and you'll find both in the
config:

- **Grouped-query attention (GQA):** several query heads share one key/value
  head. Compare `num_attention_heads` with `num_key_value_heads`.
- **Head dimension:** the width of each key and value vector, `head_dim`.

## What you'll do

1. Read the model's `config.json` (`lethe.weights.load_config`).
2. Fill in [predict.md](predict.md) **before running anything**.
3. Write `KVCache` and enough of `Qwen3` to run a prefill.
4. Run the measurement and compare.
5. Explain the gap in [notes.md](notes.md).

## Run

```bash
# your engine, on the Mac
uv run python labs/01-kv-cache-memory/run.py --preset mac

# a Hugging Face baseline, to see a mature implementation's memory
uv run python labs/01-kv-cache-memory/run.py --preset mac --engine reference

# on the rented 5090
uv run python labs/01-kv-cache-memory/run.py --preset 5090 --lengths 1024 4096 16384 32768
```

Results go to `results/01-kv-cache-memory/<timestamp>/`: `memory.csv`,
`summary.json` and `kv_growth.png`.

## Words to know

- **Allocated vs reserved memory:** PyTorch keeps freed blocks for reuse, so the
  driver sees more memory in use than your tensors hold. See `lethe/memory.py`.
- **Preallocation:** reserving the cache for the maximum length up front
  instead of growing it.
- **Fragmentation:** free memory split into pieces too small to use.
- **PagedAttention:** the vLLM idea of storing the cache in fixed-size blocks,
  like pages in an operating system. Worth reading once your cache works:
  Kwon et al., *Efficient Memory Management for Large Language Model Serving
  with PagedAttention*, SOSP 2023.
