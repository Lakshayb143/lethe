"""Tests for the plumbing only. The engine is yours, so it has no tests here (add your own)."""

from __future__ import annotations

import time

import pytest
import torch

from lethe import compare, plotting, results, specs
from lethe.device import bytes_per_element, pick_device
from lethe.memory import MemoryLogger, tensor_bytes
from lethe.timing import GenerationTimer, Timer


def test_specs_have_sources():
    for spec in specs.ALL.values():
        assert spec.source
        assert spec.bandwidth_gbs > 0
        assert spec.memory_gb > 0
    assert specs.get("RTX5090").bandwidth_gbs == 1792
    with pytest.raises(KeyError):
        specs.get("h100")


def test_bytes_per_element():
    assert bytes_per_element(torch.bfloat16) == 2
    assert bytes_per_element(torch.float32) == 4
    assert bytes_per_element(torch.int8) == 1


def test_memory_logger_records_marks():
    mem = MemoryLogger(pick_device("cpu"))
    mem.mark("a", seq_len=1)
    mem.mark("b", seq_len=2)
    rows = mem.rows()
    assert [r["label"] for r in rows] == ["a", "b"]
    assert rows[1]["seq_len"] == 2
    assert mem.delta("a", "b") == 0  # CPU reports 0


def test_tensor_bytes():
    assert tensor_bytes(torch.zeros(4, 8, dtype=torch.bfloat16)) == 64


def test_timer_measures_sleep():
    with Timer("cpu") as t:
        time.sleep(0.02)
    assert 0.015 < t.seconds < 0.5


def test_generation_timer():
    g = GenerationTimer("cpu")
    g.start()
    for _ in range(11):
        time.sleep(0.001)
        g.token()
    s = g.summary()
    assert s["n_tokens"] == 11
    assert s["ttft_ms"] > 0
    assert s["decode_tok_s"] > 0


def test_compare():
    a = torch.randn(2, 5, 10)
    assert compare.kl_divergence(a, a) == pytest.approx(0.0, abs=1e-6)
    assert compare.top1_agreement(a, a) == 1.0
    assert compare.first_divergence([1, 2, 3], [1, 2, 4]) == 2
    assert compare.first_divergence([1, 2], [1, 2]) is None


def test_plots_and_csv(tmp_path):
    p = plotting.predicted_vs_measured(
        [1, 2, 4],
        [1, 2, 3],
        [1, 2, 4],
        title="t",
        xlabel="x",
        ylabel="y",
        path=tmp_path / "a.png",
        ceiling=5,
    )
    assert p.exists()
    plotting.bars(["a", "b"], {"m": [1, 2]}, title="t", ylabel="y", path=tmp_path / "b.png")
    plotting.roofline(100, 1000, {"decode": (1.0, 1.0)}, title="r", path=tmp_path / "r.png")
    results.write_csv(tmp_path / "x.csv", [{"a": 1}, {"a": 2, "b": 3}])
    assert results.read_csv(tmp_path / "x.csv")[1]["b"] == "3"


def test_engine_is_stubbed():
    from lethe.engine import accounting

    with pytest.raises(NotImplementedError):
        accounting.kv_bytes_per_token({}, 2)
