"""Model presets. All ids were checked on Hugging Face on 2026-12-22.

Why Qwen3 and not the newer Qwen3.5 / Qwen3.8: Qwen3 is a plain dense
transformer (grouped-query attention in every layer), so every layer has a KV
cache and the textbook formulas apply. The Qwen3.5 family mixes linear-attention
layers with full-attention layers (Qwen/Qwen3.5-9B config.json: 24
"linear_attention" + 8 "full_attention" layers), so most of its layers keep a
fixed-size state instead of a growing KV cache. That's a great lab for later,
once the plain case is solid.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    target: str
    drafter: str | None
    why: str


PRESETS = {
    # Fast iteration on the M5 Air: loads in seconds, fits next to everything else.
    "mac-tiny": Preset("Qwen/Qwen3-0.6B", None, "debug your engine end to end"),
    # Main Mac runs. bf16 weights are a few GB, so long contexts still fit in 24 GB.
    "mac": Preset("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B", "development on the M5 Air"),
    # Rented RTX 5090 (32 GB). bf16 weights are about half the card, which
    # leaves real room for the KV cache to grow.
    "5090": Preset("Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "the real runs"),
}

# Drafter and target share a tokenizer within the Qwen3 family, which
# speculative decoding needs (the drafter proposes token ids the target checks).


def get(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError as err:
        raise KeyError(f"unknown preset {name!r}, pick one of {sorted(PRESETS)}") from err
