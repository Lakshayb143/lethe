"""Plot helpers. Every lab ends in a predicted-vs-measured picture."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; works over SSH on a rented GPU
import matplotlib.pyplot as plt  # noqa: E402


def _finish(ax, title: str, xlabel: str, ylabel: str, path: str | Path, logx: bool, logy: bool):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logx:
        ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)
    return path


def predicted_vs_measured(
    x: Sequence[float],
    measured: Sequence[float],
    predicted: Sequence[float] | None = None,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    path: str | Path,
    ceiling: float | None = None,
    ceiling_label: str = "ceiling",
    logx: bool = False,
    logy: bool = False,
) -> Path:
    """Measured points, your predicted line, and an optional flat ceiling."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, measured, "o-", label="measured")
    if predicted is not None:
        ax.plot(x, predicted, "--", label="predicted")
    if ceiling is not None:
        ax.axhline(ceiling, color="gray", linestyle=":", label=ceiling_label)
    return _finish(ax, title, xlabel, ylabel, path, logx, logy)


def series(
    x: Sequence[float],
    ys: dict[str, Sequence[float]],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    path: str | Path,
    logx: bool = False,
    logy: bool = False,
) -> Path:
    """Several named lines on one axis."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, y in ys.items():
        ax.plot(x, y, "o-", label=name)
    return _finish(ax, title, xlabel, ylabel, path, logx, logy)


def bars(
    labels: Sequence[str],
    values: dict[str, Sequence[float]],
    *,
    title: str,
    ylabel: str,
    path: str | Path,
) -> Path:
    """Grouped bars, e.g. bf16 / int8 / int4 KV for memory and speed."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n = len(values)
    width = 0.8 / max(n, 1)
    for i, (name, vals) in enumerate(values.items()):
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(labels))]
        ax.bar(xs, vals, width=width, label=name)
    ax.set_xticks(range(len(labels)), labels)
    return _finish(ax, title, "", ylabel, path, False, False)


def roofline(
    peak_tflops: float,
    bandwidth_gbs: float,
    points: dict[str, tuple[float, float]] | None = None,
    *,
    title: str,
    path: str | Path,
) -> Path:
    """Draw a roofline from the two hardware numbers and place measured points on it.

    ``points`` maps a label to (arithmetic intensity in FLOP/byte, achieved TFLOPS).
    Working out the intensity of your own kernels is the lab; this only draws.
    """
    import numpy as np

    intensity = np.logspace(-1, 4, 200)
    roof = np.minimum(peak_tflops, bandwidth_gbs * intensity / 1e3)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(intensity, roof, label="roof")
    for name, (ai, tflops) in (points or {}).items():
        ax.plot([ai], [tflops], "o", label=name)
    ax.set_xscale("log")
    return _finish(ax, title, "arithmetic intensity (FLOP/byte)", "TFLOPS", path, False, True)
