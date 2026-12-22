"""A Qwen3 forward pass that uses your KV cache. Yours to write.

Start from the tensors ``lethe.weights.load_state_dict`` gives you and the
fields in ``config.json``. Things the Qwen3 architecture has that a textbook
transformer may not (look each one up in the config and the weight names):
grouped-query attention, RMSNorm, rotary position embeddings, a gated MLP,
and a norm applied to queries and keys inside attention.

Check against ``lethe.reference.logits`` on the same input ids, first with no
cache (whole prompt at once), then prompt + one token with the cache.
"""

from __future__ import annotations

import torch

from lethe.engine.kv_cache import KVCache


class Qwen3:
    def __init__(self, config: dict, state_dict: dict[str, torch.Tensor]):
        raise NotImplementedError("yours: Qwen3.__init__")

    @classmethod
    def from_pretrained(cls, repo_id: str, device, dtype=torch.bfloat16) -> Qwen3:
        """Load config + weights through ``lethe.weights`` and build the model."""
        raise NotImplementedError("yours: Qwen3.from_pretrained")

    def new_cache(self, max_seq_len: int, batch: int = 1, **kwargs) -> KVCache:
        """A cache shaped for this model.

        Lab 3 calls ``new_cache(max_seq_len=..., cache_cls=QuantizedKVCache, bits=8)``,
        so accept a ``cache_cls`` (default ``KVCache``) and pass the rest through.
        """
        raise NotImplementedError("yours: Qwen3.new_cache")

    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Logits for ``input_ids`` (batch, new_tokens).

        With a cache: positions start at ``cache.seq_len``, new keys/values are
        appended, and attention covers cached + new positions.
        Returns logits of shape (batch, new_tokens, vocab).
        """
        raise NotImplementedError("yours: Qwen3.forward")

    __call__ = forward
