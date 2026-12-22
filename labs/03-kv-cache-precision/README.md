# Lab 3: storing the KV cache in fewer bits

## The idea

Lab 1 showed that the KV cache can outgrow the weights at long contexts. Lab 2
showed that decode reads the whole cache every step. Both say the same thing:
fewer bytes per cached number means more context, more users, and faster
decode once the cache is a big share of what's read.

Quantizing the cache means storing each key and value in 8 or 4 bits instead
of 16. A number can't be stored in 4 bits as-is, so you store small integers
plus a **scale** (and sometimes a **zero point**) that maps them back to real
values. Who shares a scale is the main design choice: one per tensor is cheap
and crude; one per small **group** of channels is accurate but the scales
themselves cost memory.

Nothing is free:

- **Memory:** the scales are extra bytes. Your prediction should include them.
- **Speed:** fewer bytes to read, but extra work to turn them back into bf16.
  Whether you win depends on how much of each step is spent reading the cache.
- **Quality:** rounding changes attention scores, which can change which token
  wins. Keys and values don't react to rounding the same way. Outlier
  channels are the usual trouble.

## What you'll do

1. Fill in [predict.md](predict.md): bytes per token at bf16, int8 and int4
   (with your scale layout), and the context length where int4 should start
   to speed up decode.
2. Write `QuantizedKVCache` in `lethe/engine/kv_cache.py`.
3. Run the comparison: memory, decode speed, and how much the output changes.
4. Explain it in [notes.md](notes.md).

## Run

```bash
uv run python labs/03-kv-cache-precision/run.py --preset mac --context 4096
uv run python labs/03-kv-cache-precision/run.py --preset 5090 --context 32768
```

Outputs: `precision.csv`, `memory.png`, `speed.png`, `summary.json`.

## How "output change" is measured

The script first runs bf16 greedy decoding and keeps its tokens. Then it feeds
those *same* tokens through the quantized cache and compares the logits at each
step: mean **KL divergence** and **top-1 agreement** (`lethe/compare.py`). It also
runs quantized greedy decoding on its own and reports the first step where the
text differs.

## Words to know

- **Symmetric vs asymmetric quantization:** with or without a zero point.
- **Group size:** how many values share one scale.
- **Outliers:** a few channels with much larger values than the rest.
- Reading: Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV
  Cache*, ICML 2024. Hooper et al., *KVQuant: Towards 10 Million Context Length
  LLM Inference with KV Cache Quantization*, NeurIPS 2024. Read them after your
  first version works, then compare your choices with theirs.
