# lethe

**Predict, then measure.** Hands-on LLM inference labs for one GPU.

Every lab starts with a worksheet: from the model's `config.json` and the GPU's
spec sheet, you predict a number (KV cache size, decode tokens/s, the prompt
length where prefill turns compute-bound, the speedup from speculative
decoding). Then you measure it with an engine you wrote yourself, and explain
the gap. Tools like vLLM tell you what happened. This repo is about being able
to say why.

> Lethe is the river of forgetting in Greek myth. It fits the KV cache, which
> grows, gets evicted, offloaded and compressed.

## The labs

| lab | question | you predict |
|---|---|---|
| [01 KV cache memory](labs/01-kv-cache-memory/) | How fast does the cache grow, and how long a context fits? | weight bytes, KV bytes per token, max context |
| [02 Prefill vs decode](labs/02-prefill-vs-decode/) | Why is the first token slow and the rest bandwidth-bound? | decode ceiling, ridge point, TTFT curve |
| [03 KV cache precision](labs/03-kv-cache-precision/) | What do 8-bit and 4-bit caches buy, and what do they cost? | memory, speed, output change |
| [04 Speculative decoding](labs/04-speculative-decoding/) | When does a small drafter make a big model faster? | tokens per round, speedup vs draft length |

Each lab has a `README.md` (the idea in plain words), a `predict.md`
(fill it in before running anything), a `notes.md` (explain the gap after),
and a `run.py` that measures and plots.

## What's written and what's yours

```
lethe/
  engine/          <- yours: KV cache, Qwen3 forward pass, decode loop, accounting
  specs.py         GPU numbers with sources (RTX 5090, RTX 4090, M5 Air)
  memory.py        memory logger for CUDA and MPS
  timing.py        sync-aware timers, TTFT and inter-token latency
  bench.py         measured bandwidth and matmul TFLOPS on this machine
  plotting.py      predicted-vs-measured, bars, roofline
  weights.py       download a checkpoint, load config and raw tensors
  reference.py     Hugging Face transformers baseline, for checking your logits
  compare.py       KL divergence, top-1 agreement, first differing token
  labkit.py, results.py, models.py, device.py, env.py
labs/
results/           run outputs (git-ignored)
```

Everything in `lethe/engine/` raises `NotImplementedError` on purpose. Writing
the decode loop, the cache and the memory accounting is the point of the
project. The lab scripts call those functions, so a lab runs as soon as the
pieces it needs exist. Until then, labs 1 and 2 can run with
`--engine reference` to get a baseline.

## Models

| preset | target | drafter (lab 4) | where |
|---|---|---|---|
| `mac-tiny` | `Qwen/Qwen3-0.6B` | | debugging on the Mac |
| `mac` | `Qwen/Qwen3-1.7B` | `Qwen/Qwen3-0.6B` | development on an M5 MacBook Air (24 GB) |
| `5090` | `Qwen/Qwen3-8B` | `Qwen/Qwen3-0.6B` | the real runs, on a rented RTX 5090 (32 GB) |

Qwen3 is a plain dense transformer with grouped-query attention in every layer,
so every layer has a KV cache and the textbook formulas hold. The newer Qwen3.5
models mix linear-attention layers with full-attention ones, which changes the
cache story completely; that's a good later lab.

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Lakshayb143/lethe
cd lethe
uv sync
uv run python -m lethe.env      # what machine is this?
uv run python -m lethe.specs    # spec table
uv run python -m lethe.bench    # what the hardware really delivers
uv run pytest                   # plumbing tests
```

### On a rented RTX 5090

1. Rent a machine with one RTX 5090 and a recent NVIDIA driver.
2. Clone and `uv sync` as above.
3. Run `uv run python -m lethe.env` and check that it says `sm_120 in this
   torch build: yes`. The default PyPI wheel (torch 2.16.0+cu132 when this was
   written) includes sm_120. If it says no, install a CUDA build that does from
   the [PyTorch install page](https://pytorch.org/get-started/locally/).
4. Run the labs with `--preset 5090`. Copy `results/` back before you stop the
   machine, since it's git-ignored.

### On a Mac

`uv sync` installs PyTorch with MPS support. Use `--preset mac` or
`--preset mac-tiny`. The MacBook Air has no fan, so long runs throttle; note
how long a run took in your notes.

## How to work through a lab

1. Read the lab's README.
2. Fill in `predict.md`. No running code first.
3. Write the engine pieces it needs, and check them against
   `lethe.reference` with `lethe.compare`.
4. Run `run.py`. Look at the plot.
5. Write `notes.md`: every gap over about 5%, what causes it, and how you
   checked.

## License

MIT, see [LICENSE](LICENSE).
