"""Lab 1: measure KV cache memory as the context grows.

For each length: fresh cache, prefill a prompt of that length, record memory,
free everything. Your predicted line comes from ``lethe.engine.accounting``.
"""

from __future__ import annotations

import gc

import torch

from lethe import labkit, plotting, results, weights
from lethe.device import bytes_per_element
from lethe.engine import accounting
from lethe.memory import MemoryLogger

LAB = "01-kv-cache-memory"


def main() -> None:
    p = labkit.base_args(__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    args = p.parse_args()
    device, dtype, preset = labkit.setup(args)
    repo = preset.target
    config = weights.load_config(repo)
    bpe = bytes_per_element(dtype)
    out = results.run_dir(LAB, args.tag)

    mem = MemoryLogger(device)
    mem.mark("start")
    if args.engine == "reference":
        from lethe import reference

        model, _ = reference.load(repo, device, dtype)
    else:
        model = labkit.load_engine_model(repo, device, dtype)
    mem.mark("weights loaded")
    weights_measured = mem.delta("start", "weights loaded")

    rows = []
    for n in args.lengths:
        ids = labkit.random_prompt(config["vocab_size"], n, device)
        mem.reset_peak()
        mem.mark(f"before {n}", seq_len=n)
        with torch.inference_mode():
            if args.engine == "reference":
                outputs = model(input_ids=ids, use_cache=True)
                cache = getattr(outputs, "cache", None) or outputs.past_key_values
                logits = outputs.logits
                cache_nbytes = None  # read it yourself from the cache object if you want
            else:
                cache = model.new_cache(max_seq_len=n + 1)
                logits = model(ids, cache=cache)
                cache_nbytes = cache.nbytes()
        after = mem.mark(f"after {n}", seq_len=n)
        before_alloc = mem.samples[-2].allocated
        rows.append(
            {
                "seq_len": n,
                "cache_nbytes": cache_nbytes,
                "alloc_delta": after.allocated - before_alloc,
                "peak_delta": after.peak_allocated - before_alloc,
                "reserved": after.reserved,
                "predicted_kv": labkit.try_predict(accounting.kv_bytes, config, n, 1, bpe),
            }
        )
        print(rows[-1])
        del cache, logits, ids
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    results.write_csv(out / "memory.csv", rows)
    mem.save_csv(out / "marks.csv")
    results.write_json(
        out / "summary.json",
        results.metadata(
            lab=LAB,
            model=repo,
            engine=args.engine,
            dtype=str(dtype),
            weights_bytes_measured=weights_measured,
            weights_bytes_predicted=labkit.try_predict(accounting.weight_bytes, config, bpe),
        ),
    )

    x = [r["seq_len"] for r in rows]
    measured = [
        r["cache_nbytes"] if r["cache_nbytes"] is not None else r["alloc_delta"] for r in rows
    ]
    predicted = [r["predicted_kv"] for r in rows]
    plotting.predicted_vs_measured(
        x,
        [m / 1e6 for m in measured],
        [p_ / 1e6 for p_ in predicted] if all(v is not None for v in predicted) else None,
        title=f"KV cache memory, {repo}",
        xlabel="tokens in context",
        ylabel="MB",
        path=out / "kv_growth.png",
        logx=True,
    )
    print(mem.summary())
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
