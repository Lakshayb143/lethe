# Lab 4: speculative decoding

## The idea

Lab 2 showed that a decode step at batch 1 spends most of its time reading
weights, not doing math. So checking 5 tokens in one forward pass costs about
the same as producing 1. Speculative decoding uses that slack.

A small, fast **drafter** guesses the next few tokens. The big **target**
model then scores all of them in a single forward pass. Every guess the target
agrees with is kept for free; at the first disagreement, the target's own
choice replaces the guess and the rest are thrown away. Each round produces at
least one token and at most `draft_len + 1`.

With greedy decoding, "agrees" just means "same top token". With sampling it's
subtler: an **acceptance rule** decides whether to keep each guess, and a
**residual distribution** is used to resample on rejection, so that the final
text has exactly the target's distribution. You studied this rule already;
now you'll implement it.

How much you gain depends on two numbers: the **acceptance rate** (how often
the drafter's guess survives) and the **cost ratio** (drafter step time over
target step time). A great drafter that's too slow gains nothing, and so does a
fast one that's always wrong.

Here the drafter is `Qwen/Qwen3-0.6B` and the target is the preset's model.
They share a tokenizer, which the method needs.

## What you'll do

1. Fill in [predict.md](predict.md): expected tokens per round and speedup for
   a few acceptance rates and draft lengths.
2. Write `speculative_generate` in `lethe/engine/decode.py`, including cache
   rollback (`KVCache.truncate`).
3. Measure acceptance rate and speedup across draft lengths.
4. Explain the gap in [notes.md](notes.md).

## Run

```bash
uv run python labs/04-speculative-decoding/run.py --preset mac
uv run python labs/04-speculative-decoding/run.py --preset 5090 --draft-lens 1 2 3 4 6 8
uv run python labs/04-speculative-decoding/run.py --preset mac --temperature 0.7
```

Outputs: `spec.csv`, `speedup.png`, `acceptance.png`, `summary.json`.

## Words to know

- **Draft length (k):** tokens the drafter proposes per round.
- **Acceptance rate (alpha):** accepted drafted tokens divided by drafted tokens.
- **Cost ratio (c):** drafter step time divided by target step time.
- **Rollback:** dropping the cache entries of rejected tokens, in both models.
- Reading: Leviathan, Kalman and Matias, *Fast Inference from Transformers via
  Speculative Decoding*, ICML 2023 (arXiv 2211.17192). Chen et al.,
  *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023
  (arXiv 2302.01318). Check your formulas against the first one only after
  writing your own.
