# Lab 4: speculative decoding

Decode at batch 1 mostly waits on memory, so checking 5 tokens in one pass costs about the same as making 1. A small drafter (Qwen3-0.6B) guesses a few tokens and the big model checks them all at once. Whether it's actually faster depends on how often the guesses survive and how cheap the drafter is.

**Predict first** ([predict.md](predict.md)): tokens per round and speedup for a few acceptance rates and draft lengths.

**Then measure:** write `speculative_generate` in `lethe/engine/decode.py`, with cache rollback (`KVCache.truncate`), measure acceptance and speedup across draft lengths, and explain the gap in [notes.md](notes.md).

```bash
uv run python labs/04-speculative-decoding/run.py --preset mac
uv run python labs/04-speculative-decoding/run.py --preset 5090 --draft-lens 1 2 3 4 6 8
uv run python labs/04-speculative-decoding/run.py --preset mac --temperature 0.7
```

Paper to check my formulas against, only after writing my own: Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 (arXiv 2211.17192).

The longer explanation and the words to know: [docs/theory/04-speculative-decoding.md](../../docs/theory/04-speculative-decoding.md)
