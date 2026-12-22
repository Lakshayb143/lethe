# Lab 1 predictions

Fill this in before you run anything. Show the working, not just the answer.
A wrong prediction you can explain is worth more than a right one you guessed.

**Date:**
**Model:**  (e.g. Qwen/Qwen3-8B)
**Hardware:**  (spec from `lethe/specs.py`)
**KV dtype:**

## From the config

| field | value |
|---|---|
| num_hidden_layers | |
| num_attention_heads | |
| num_key_value_heads | |
| head_dim | |
| hidden_size | |
| vocab_size | |
| tie_word_embeddings | |
| torch_dtype | |

## Formulas you'll need

Write each one in your own words and symbols. Don't look them up first.

1. **Parameter count** of the whole model (embeddings, attention, MLP, norms, output head).
2. **Weight memory** from the parameter count and bytes per parameter.
3. **KV bytes per token** across all layers.
4. **KV bytes for a batch** of sequences of a given length.
5. **Longest context that fits** on the card, given weights, KV and whatever else you think needs memory.

## Predictions

| quantity | your formula | your number |
|---|---|---|
| parameters | | |
| weight memory (GB) | | |
| KV bytes per token | | |
| KV cache at 4,096 tokens (MB) | | |
| KV cache at 32,768 tokens (GB) | | |
| longest context at batch 1 | | |
| longest context at batch 8 | | |

## What else will use memory?

List anything besides weights and the KV cache that you expect to show up in
the measurement, and a guess at how big each one is.

-
-

## Confidence

Which number are you least sure of, and why?
