"""Ways to say how much two outputs differ (lab 3, and checking your engine)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def kl_divergence(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    """Mean KL(ref || test) over positions, in nats. 0 means identical distributions."""
    ref = F.log_softmax(ref_logits.float(), dim=-1)
    test = F.log_softmax(test_logits.float(), dim=-1)
    return F.kl_div(test, ref, log_target=True, reduction="none").sum(-1).mean().item()


def top1_agreement(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    """Fraction of positions where both pick the same most likely token."""
    return (ref_logits.argmax(-1) == test_logits.argmax(-1)).float().mean().item()


def first_divergence(a: list[int] | torch.Tensor, b: list[int] | torch.Tensor) -> int | None:
    """Index of the first differing token in two greedy outputs, or None if equal."""
    a, b = list(map(int, a)), list(map(int, b))
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def perplexity(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """exp(mean cross-entropy). ``logits[:, t]`` predicts ``targets[:, t]``."""
    loss = F.cross_entropy(logits.float().flatten(0, -2), targets.flatten())
    return torch.exp(loss).item()
