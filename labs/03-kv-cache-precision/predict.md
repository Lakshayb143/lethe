# Lab 3 predictions

Fill this in before running anything.

**Date:**
**Model:**
**Hardware:**
**Context length tested:**

## Your scheme

| | keys | values |
|---|---|---|
| bits | | |
| what shares a scale (tensor / head / token / channel group) | | |
| group size | | |
| zero point? | | |
| scale dtype | | |

## Formulas you'll need

1. **Bytes per cached element** including the scale overhead, for each scheme.
2. **KV bytes per token** at bf16, int8 and int4 (reuse lab 1).
3. **Bytes read per decode step** with a quantized cache (reuse lab 2).
4. **Context length where KV reads equal weight reads**, the point where
   cache precision starts to matter for speed.

## Predictions

| quantity | bf16 | int8 | int4 |
|---|---|---|---|
| KV bytes per token | | | |
| KV memory at test context | | | |
| longest context that fits (batch 1) | | | |
| decode tok/s at test context | | | |
| mean KL vs bf16 | 0 | | |
| top-1 agreement vs bf16 | 1.0 | | |
| first differing greedy token (step) | n/a | | |

## Guesses

- Will int8 be faster, slower or the same as bf16 at short context? Why?
- Which will hurt quality more if you quantize it badly, keys or values?
