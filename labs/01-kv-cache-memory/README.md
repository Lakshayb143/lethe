# Lab 1: how the KV cache grows

The model keeps the keys and values of every earlier token so it doesn't recompute them. That's the KV cache, and it grows with every token, in every layer. How long a context fits on my Mac comes down to it.

**Predict first** ([predict.md](predict.md)): bytes per token from `config.json` (watch `num_key_value_heads` and `head_dim`), and the longest context that fits next to the weights.

**Then measure:** write `KVCache` and enough of `Qwen3` to run a prefill, log memory across prompt lengths, and write down in [notes.md](notes.md) why it didn't match.

```bash
uv run python labs/01-kv-cache-memory/run.py --preset mac
uv run python labs/01-kv-cache-memory/run.py --preset mac --engine reference   # Hugging Face, for comparison
uv run python labs/01-kv-cache-memory/run.py --preset 5090 --lengths 1024 4096 16384 32768
```

Results land in `results/01-kv-cache-memory/<timestamp>/`.

The longer explanation, the words to know and what to read after: [docs/theory/01-kv-cache-memory.md](../../docs/theory/01-kv-cache-memory.md)
