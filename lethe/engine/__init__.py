"""The engine core. This folder is yours to write.

Nothing here is implemented on purpose. Every function raises
``NotImplementedError`` until you fill it in, and the lab scripts call these
functions, so a lab runs as soon as the pieces it needs exist.

Suggested order:
1. ``accounting``: the predictions, on paper first, then as code.
2. ``kv_cache.KVCache``: the cache itself.
3. ``model.Qwen3``: a forward pass that reads and writes your cache.
4. ``decode``: prefill, one decode step, the generation loop.
5. ``kv_cache.QuantizedKVCache`` (lab 3) and ``decode.speculative_generate`` (lab 4).

Check each step against ``lethe.reference`` with ``lethe.compare`` before
measuring anything. A fast engine with wrong logits measures nothing.
"""
