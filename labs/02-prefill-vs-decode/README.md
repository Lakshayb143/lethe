# Lab 2: prefill vs decode

Prefill reads the whole prompt in one pass and keeps the math units busy. Decode makes one token per pass and spends most of its time reading weights and the cache from memory. Same model, opposite bottlenecks.

**Predict first** ([predict.md](predict.md)): a decode speed ceiling from memory bandwidth alone, and the prompt length where prefill flips from memory-bound to compute-bound.

**Then measure:** time to first token across prompt lengths, decode tokens/s across context lengths, and the real hardware ceilings with `lethe.bench`. Explain the gaps in [notes.md](notes.md).

```bash
uv run python -m lethe.bench
uv run python labs/02-prefill-vs-decode/run.py --preset mac --spec m5air
uv run python labs/02-prefill-vs-decode/run.py --preset mac --spec m5air --engine reference
uv run python labs/02-prefill-vs-decode/run.py --preset 5090 --spec rtx5090
```

The longer explanation, the roofline and the words to know: [docs/theory/02-prefill-vs-decode.md](../../docs/theory/02-prefill-vs-decode.md)
