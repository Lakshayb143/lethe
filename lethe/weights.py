"""Download a checkpoint and hand you its config, tokenizer and raw tensors.

This deliberately stops at a dict of tensors. Turning that dict into a forward
pass is ``lethe.engine.model``, which is yours.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def download(repo_id: str) -> Path:
    """Fetch config, tokenizer and safetensors files (cached by huggingface_hub)."""
    path = snapshot_download(
        repo_id,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model"],
    )
    return Path(path)


def load_config(repo_id: str) -> dict:
    """The raw ``config.json`` as a dict. Your predictions start from this."""
    return json.loads((download(repo_id) / "config.json").read_text())


def load_tokenizer(repo_id: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo_id)


def load_state_dict(
    repo_id: str, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    """All tensors in the checkpoint, keyed by their names in the safetensors files.

    Print the keys and shapes once (``describe_state_dict``) before writing your
    model: the names tell you the layout.
    """
    root = download(repo_id)
    tensors: dict[str, torch.Tensor] = {}
    for file in sorted(root.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype)
                tensors[name] = t.to(device)
    return tensors


def describe_state_dict(state: dict[str, torch.Tensor], limit: int = 40) -> str:
    lines = []
    for i, (name, t) in enumerate(state.items()):
        if i >= limit:
            lines.append(f"... {len(state) - limit} more")
            break
        lines.append(f"{name:<60} {tuple(t.shape)!s:<20} {t.dtype}")
    return "\n".join(lines)
