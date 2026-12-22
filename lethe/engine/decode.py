"""Prefill, decode, sampling and the generation loop. Yours to write.

The lab scripts pass in a ``GenerationTimer`` and a ``MemoryLogger`` (from
``lethe.timing`` and ``lethe.memory``). Call ``timer.start()`` right before
prefill and ``timer.token()`` each time a token is ready, and
``mem.mark(...)`` wherever you want a memory reading. Where you put those calls
decides what TTFT and tokens/s mean, so write that down in lab 2's notes.
"""

from __future__ import annotations

import torch

from lethe.engine.kv_cache import KVCache


def sample(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> torch.Tensor:
    """Pick the next token id from the last position's logits.

    ``temperature == 0`` means greedy. Returns (batch,) token ids.
    """
    raise NotImplementedError("yours: decode.sample")


def prefill(model, input_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """Run the whole prompt through the model once, filling the cache.

    Returns logits for the last prompt position, (batch, vocab).
    """
    raise NotImplementedError("yours: decode.prefill")


def decode_step(model, token_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
    """One step. ``token_ids`` is (batch, 1); returns next-token logits (batch, vocab)."""
    raise NotImplementedError("yours: decode.decode_step")


def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    cache: KVCache,
    *,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
    timer=None,
    mem=None,
) -> torch.Tensor:
    """Prefill, then decode until ``max_new_tokens`` or EOS.

    Returns the new token ids, (batch, n_new).
    """
    raise NotImplementedError("yours: decode.generate")


def speculative_generate(
    target,
    drafter,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    target_cache: KVCache,
    drafter_cache: KVCache,
    *,
    draft_len: int = 4,
    temperature: float = 0.0,
    timer=None,
    stats: dict | None = None,
) -> torch.Tensor:
    """Speculative decoding (lab 4).

    Each round: the drafter proposes ``draft_len`` tokens, the target scores
    them in one forward pass, you keep the accepted prefix, then fix up both
    caches.

    TODO: record into ``stats`` at least the number of rounds, drafted tokens
    and accepted tokens, so lab 4 can compute the acceptance rate. With
    ``temperature > 0`` the output distribution must match the target's; the
    acceptance rule you studied is what makes that true.
    """
    raise NotImplementedError("yours: decode.speculative_generate")
