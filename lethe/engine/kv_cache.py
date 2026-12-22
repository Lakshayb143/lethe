"""The KV cache. Yours to write.

Contract the rest of the repo relies on (change it if you have a better idea,
then update the lab scripts):

- one cache object per sequence batch, holding every layer
- keys and values are written once and read on every later step
- ``seq_len`` says how many positions are filled
- ``nbytes()`` says how much memory the cache really holds, so lab 1 can
  compare it with your prediction and with what the allocator reports
- ``truncate(n)`` throws away positions >= n, which speculative decoding needs
  when the target rejects drafted tokens
"""

from __future__ import annotations

import torch


class KVCache:
    """Full-precision KV cache.

    TODO, decisions to make and write down in labs/01 notes:
    - grow as you go (concatenate) or allocate ``max_seq_len`` up front?
      What does each do to memory over time, and to speed?
    - tensor layout: which dimension order makes attention reads cheap?
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        raise NotImplementedError("yours: KVCache.__init__")

    @property
    def seq_len(self) -> int:
        raise NotImplementedError("yours: KVCache.seq_len")

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write keys/values for the new positions of one layer.

        ``k`` and ``v``: (batch, num_kv_heads, new_tokens, head_dim).
        """
        raise NotImplementedError("yours: KVCache.append")

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values for all filled positions of one layer."""
        raise NotImplementedError("yours: KVCache.get")

    def advance(self, n: int) -> None:
        """Mark ``n`` more positions as filled, after every layer has appended."""
        raise NotImplementedError("yours: KVCache.advance")

    def truncate(self, n: int) -> None:
        """Keep only the first ``n`` positions."""
        raise NotImplementedError("yours: KVCache.truncate")

    def reset(self) -> None:
        raise NotImplementedError("yours: KVCache.reset")

    def nbytes(self) -> int:
        """Bytes this cache holds right now (allocated, not just filled)."""
        raise NotImplementedError("yours: KVCache.nbytes")


class QuantizedKVCache(KVCache):
    """KV cache stored in 8 or 4 bits (lab 3). Yours to write.

    TODO, decisions to make and write down in labs/03 notes:
    - what gets a scale: per tensor, per head, per token, per group of channels?
    - where do you dequantize: on read, all at once, or inside attention?
    - how do you store two 4-bit values in one byte?
    - keys and values can behave differently. Do they need the same scheme?
    """

    def __init__(self, *args, bits: int = 8, group_size: int = 64, **kwargs):
        raise NotImplementedError("yours: QuantizedKVCache.__init__")
