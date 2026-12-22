# lethe

Guess the inference numbers from the model config and GPU specs first, then measure them on my own engine and figure out why they don't match.

Lethe is the river of forgetting in Greek myth. Felt right for a project about the KV cache.

| Lab | What I'm checking |
|---|---|
| [01 KV cache memory](labs/01-kv-cache-memory/) | how fast the cache grows, how much context fits |
| [02 Prefill vs decode](labs/02-prefill-vs-decode/) | why the first token is slow and the rest are bandwidth-bound |
| [03 KV cache precision](labs/03-kv-cache-precision/) | what 8-bit and 4-bit caches save and break |
| [04 Speculative decoding](labs/04-speculative-decoding/) | when a small drafter actually speeds things up |

The engine in [lethe/engine](lethe/engine/) is the part I'm writing by hand. The rest is helpers for logging, timing and plots.

## Status

Haven't started the engine yet. I'm writing it myself, one piece at a time, as each lab needs it.

Next up is lab 1: work out the predictions for Qwen3-1.7B on paper, then write the KV cache and a Qwen3 forward pass that can run a prefill on my Mac.

## Run

```bash
uv sync
uv run python labs/01-kv-cache-memory/run.py --preset mac
```

Setting it up on a Mac or a rented 5090: [docs/setup.md](docs/setup.md)
