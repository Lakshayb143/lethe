"""A Hugging Face transformers baseline, for checking your engine.

Use it to answer two questions, never as your engine:
1. Are my engine's logits right? (compare with ``lethe.compare``)
2. What does a mature implementation get on this machine, as a second
   measured number next to yours?
"""

from __future__ import annotations

import torch


def load(repo_id: str, device: torch.device | str, dtype: torch.dtype = torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype).to(device).eval()
    return model, tok


@torch.inference_mode()
def logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Full-sequence logits, shape (batch, seq, vocab)."""
    return model(input_ids=input_ids).logits


@torch.inference_mode()
def greedy(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Greedy continuation token ids, shape (batch, max_new_tokens)."""
    out = model.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False)
    return out[:, input_ids.shape[1] :]


class _TimingStreamer:
    """transformers streamer that calls ``timer.token()`` for each generated token.

    ``generate`` calls ``put`` once with the prompt, then once per new token.
    """

    def __init__(self, timer):
        self.timer = timer
        self._seen_prompt = False

    def put(self, value):
        if not self._seen_prompt:
            self._seen_prompt = True
            return
        self.timer.token()

    def end(self):
        pass


@torch.inference_mode()
def timed_greedy(model, input_ids: torch.Tensor, max_new_tokens: int, timer) -> torch.Tensor:
    """Greedy generation with TTFT and per-token timestamps recorded in ``timer``.

    Batch size 1 only (the streamer API assumes it).
    """
    timer.start()
    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=_TimingStreamer(timer),
    )
    return out[:, input_ids.shape[1] :]
