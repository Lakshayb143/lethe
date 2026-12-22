# Lab 3: storing the KV cache in fewer bits

If the cache is big and decode reads all of it every step, storing it in 8 or 4 bits instead of 16 should buy more context and faster decode. The catch is the scales, the work to turn it back into bf16, and what rounding does to the output.

**Predict first** ([predict.md](predict.md)): bytes per token at bf16, int8 and int4, scales included, and the context length where int4 starts to speed up decode.

**Then measure:** write `QuantizedKVCache` in `lethe/engine/kv_cache.py`, compare memory, decode speed and how much the output changes, and explain it in [notes.md](notes.md).

```bash
uv run python labs/03-kv-cache-precision/run.py --preset mac --context 4096
uv run python labs/03-kv-cache-precision/run.py --preset 5090 --context 32768
```

How "output change" is measured, the longer explanation and the papers to read after: [docs/theory/03-kv-cache-precision.md](../../docs/theory/03-kv-cache-precision.md)
