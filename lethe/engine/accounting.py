"""Memory and compute accounting: your predictions as code.

Write each function only after you've done the same sum by hand in a lab's
``predict.md``. The code is there so the lab scripts can draw your predicted
line next to the measured one.

All functions take the model's ``config.json`` as a dict (see
``lethe.weights.load_config``). Byte counts are plain bytes, not GiB.
"""

from __future__ import annotations


def weight_bytes(config: dict, bytes_per_param: float) -> int:
    """Bytes needed to hold all the model's weights.

    TODO: count the parameters from the config (embeddings, each layer's
    attention and MLP matrices, norms, the output head; watch for
    ``tie_word_embeddings``), then convert to bytes. Check your count against
    ``sum(t.numel() for t in state_dict.values())``.
    """
    raise NotImplementedError("yours: lethe.engine.accounting.weight_bytes")


def kv_bytes_per_token(config: dict, bytes_per_element: float) -> int:
    """Bytes the KV cache grows by for one new token, across all layers.

    TODO: work out which config fields decide this, and why each one is in
    the product.
    """
    raise NotImplementedError("yours: lethe.engine.accounting.kv_bytes_per_token")


def kv_bytes(config: dict, seq_len: int, batch: int, bytes_per_element: float) -> int:
    """Total KV cache bytes for ``batch`` sequences of ``seq_len`` tokens."""
    raise NotImplementedError("yours: lethe.engine.accounting.kv_bytes")


def max_tokens_that_fit(
    config: dict, memory_bytes: int, weight_bytes_: int, bytes_per_element: float, batch: int = 1
) -> int:
    """Longest context (per sequence) that fits next to the weights.

    TODO: decide what else needs memory besides weights and KV, and say so in
    your notes. Leaving it out is a prediction too.
    """
    raise NotImplementedError("yours: lethe.engine.accounting.max_tokens_that_fit")


def bytes_read_per_decode_step(
    config: dict,
    context_len: int,
    batch: int,
    weight_bytes_per_param: float,
    kv_bytes_per_element: float,
) -> int:
    """Bytes that must come from memory to produce one decode step.

    TODO: what is read once per step, and what is read once per sequence?
    """
    raise NotImplementedError("yours: lethe.engine.accounting.bytes_read_per_decode_step")


def decode_ceiling_tokens_per_s(bytes_per_step: int, bandwidth_gbs: float, batch: int = 1) -> float:
    """Best possible decode tokens/s if memory bandwidth were the only limit."""
    raise NotImplementedError("yours: lethe.engine.accounting.decode_ceiling_tokens_per_s")


def forward_flops(config: dict, n_tokens: int, context_len: int) -> float:
    """FLOPs for one forward pass over ``n_tokens`` new tokens.

    TODO: split it into the matmuls against weights and the attention part
    that depends on ``context_len``. Which one dominates for short prompts?
    """
    raise NotImplementedError("yours: lethe.engine.accounting.forward_flops")


def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    """FLOPs per byte moved. Compare it with the hardware's ridge point."""
    raise NotImplementedError("yours: lethe.engine.accounting.arithmetic_intensity")


def expected_tokens_per_verify(acceptance_rate: float, draft_len: int) -> float:
    """Speculative decoding: expected tokens produced per target forward pass.

    TODO: derive it (assume each drafted token is accepted independently with
    the same probability). The paper to check yourself against is in
    labs/04-speculative-decoding/README.md.
    """
    raise NotImplementedError("yours: lethe.engine.accounting.expected_tokens_per_verify")


def expected_speedup(acceptance_rate: float, draft_len: int, cost_ratio: float) -> float:
    """Speculative decoding speedup over plain decoding.

    ``cost_ratio`` is drafter step time divided by target step time.
    """
    raise NotImplementedError("yours: lethe.engine.accounting.expected_speedup")
