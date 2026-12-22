"""Shared glue for the lab scripts: loading, prompts, and graceful stubs."""

from __future__ import annotations

import argparse

import torch

from lethe import models
from lethe.device import default_dtype, pick_device


def base_args(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--preset", default="mac", choices=sorted(models.PRESETS))
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    p.add_argument(
        "--engine",
        default="lethe",
        choices=["lethe", "reference"],
        help="lethe = your engine; reference = Hugging Face transformers, for a baseline",
    )
    p.add_argument("--tag", default=None, help="suffix for the results folder")
    return p


def setup(args) -> tuple[torch.device, torch.dtype, models.Preset]:
    device = pick_device(args.device)
    return device, default_dtype(device), models.get(args.preset)


def load_engine_model(repo_id: str, device, dtype):
    """Your model (``lethe.engine.model.Qwen3``)."""
    from lethe.engine.model import Qwen3

    return Qwen3.from_pretrained(repo_id, device=device, dtype=dtype)


def random_prompt(vocab_size: int, n_tokens: int, device, seed: int = 0) -> torch.Tensor:
    """(1, n_tokens) random ids. Fine for memory and speed; useless for quality."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab_size, (1, n_tokens), generator=g)
    return ids.to(device)


def text_prompt(tokenizer, text: str, device) -> torch.Tensor:
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def try_predict(fn, *args, **kwargs):
    """Call one of your accounting functions; return None (and say so) if not written yet."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as err:
        print(f"[prediction skipped] {err}")
        return None


SAMPLE_TEXT = (
    "The river Lethe flowed through the underworld, and those who drank from it "
    "forgot everything they had known. Engineers who build inference systems face "
    "a smaller version of the same choice every day: what to remember, what to "
    "compress, and what to let go."
)
