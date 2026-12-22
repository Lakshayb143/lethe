# Lab 2 predictions

Fill this in before running anything.

**Date:**
**Model:**
**Hardware and spec numbers used:**  (bandwidth GB/s, bf16 TFLOPS)

## Formulas you'll need

Write each in your own words and symbols.

1. **Bytes read per decode step** at batch 1 (what is read once per step?).
2. **Decode ceiling** in tokens/s from bytes per step and bandwidth.
3. **FLOPs per token** of a forward pass (weights part; then the attention part).
4. **Arithmetic intensity** of prefill as a function of prompt length.
5. **Ridge point** of the hardware.
6. **Prompt length where prefill becomes compute-bound**, from 4 and 5.
7. **TTFT estimate** for a long prompt once compute-bound.

## Predictions

| quantity | formula | number |
|---|---|---|
| bytes per decode step, short context | | |
| decode ceiling, short context (tok/s) | | |
| decode ceiling at 8k context (tok/s) | | |
| ridge point (FLOP/byte) | | |
| prompt length where prefill turns compute-bound | | |
| TTFT at 512 tokens (ms) | | |
| TTFT at 8,192 tokens (ms) | | |
| fraction of the decode ceiling you expect to reach | | |

## Shape of the curves

Sketch or describe what you expect TTFT vs prompt length to look like (flat?
linear? bending?), and decode tok/s vs context length.

## Confidence

Which prediction is shakiest, and what would you check first if it's off?
