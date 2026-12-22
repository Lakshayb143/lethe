# How the KV cache grows: the longer version

The theory behind [lab 01](../../labs/01-kv-cache-memory/). Read it before filling in the predictions.

## The idea

A language model writes one token at a time. To pick token number 1,001 it
has to look back at the 1,000 tokens before it, through attention. Attention
compares the new token's *query* against a *key* for every earlier token, then
mixes their *values*.

The keys and values of earlier tokens never change. So instead of computing
them again on every step, the engine computes them once and stores them. That
store is the KV cache. It trades memory for speed: without it, each new token
would cost a full pass over the whole history.

The catch is that the cache grows with every token, in every layer, for every
sequence in the batch. On a single GPU, the weights take a fixed chunk of
memory, and the KV cache eats the rest. How long a context you can serve, and
how many users at once, comes down to this lab's numbers.

Two things in modern models shrink the cache, and you'll find both in the
config:

- **Grouped-query attention (GQA):** several query heads share one key/value
  head. Compare `num_attention_heads` with `num_key_value_heads`.
- **Head dimension:** the width of each key and value vector, `head_dim`.

## Words to know

- **Allocated vs reserved memory:** PyTorch keeps freed blocks for reuse, so the
  driver sees more memory in use than your tensors hold. See `lethe/memory.py`.
- **Preallocation:** reserving the cache for the maximum length up front
  instead of growing it.
- **Fragmentation:** free memory split into pieces too small to use.
- **PagedAttention:** the vLLM idea of storing the cache in fixed-size blocks,
  like pages in an operating system. Worth reading once your cache works:
  Kwon et al., *Efficient Memory Management for Large Language Model Serving
  with PagedAttention*, SOSP 2023.
