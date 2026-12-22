# Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Lakshayb143/lethe
cd lethe
uv sync
uv run python -m lethe.env     # what machine this is
uv run python -m lethe.bench   # bandwidth and TFLOPS you actually get
uv run pytest
```

## Models

| preset | model | drafter (lab 4) | where I run it |
|---|---|---|---|
| `mac-tiny` | Qwen3-0.6B | | quick debugging |
| `mac` | Qwen3-1.7B | Qwen3-0.6B | my M5 MacBook Air |
| `5090` | Qwen3-8B | Qwen3-0.6B | rented RTX 5090 |

I'm sticking with Qwen3 for now because every layer has a normal KV cache. Qwen3.5 mixes in linear attention layers, which is a different story, maybe later.

## On a Mac

`uv sync` gets PyTorch with MPS. The Air has no fan, so long runs slow down after a while.

## On a rented 5090

Clone, `uv sync`, then run `uv run python -m lethe.env`. It should say `sm_120 in this torch build: yes`. If it says no, grab a newer CUDA build of PyTorch.

Results land in `results/`, which isn't committed, so copy it off before shutting the machine down.

## Each lab

Fill in `predict.md` before running anything, then run `run.py`, then write down in `notes.md` why the numbers didn't match. Labs 1 and 2 also take `--engine reference` to compare against Hugging Face.
