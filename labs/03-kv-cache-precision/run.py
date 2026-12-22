"""Lab 3: bf16 vs int8 vs int4 KV cache: memory, speed, output change."""

from __future__ import annotations

import torch

from lethe import compare, labkit, plotting, results, weights
from lethe.engine import decode
from lethe.engine.kv_cache import QuantizedKVCache
from lethe.timing import GenerationTimer

LAB = "03-kv-cache-precision"


def make_cache(model, kind: str, max_len: int):
    if kind == "bf16":
        return model.new_cache(max_seq_len=max_len)
    bits = {"int8": 8, "int4": 4}[kind]
    return model.new_cache(max_seq_len=max_len, cache_cls=QuantizedKVCache, bits=bits)


@torch.inference_mode()
def teacher_forced_logits(model, prompt, tokens, cache) -> torch.Tensor:
    """Logits at each step when the same ``tokens`` are fed one by one."""
    out = [decode.prefill(model, prompt, cache)]
    for i in range(tokens.shape[1] - 1):
        out.append(decode.decode_step(model, tokens[:, i : i + 1], cache))
    return torch.stack(out, dim=1)  # (batch, steps, vocab)


def main() -> None:
    p = labkit.base_args(__doc__)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--kinds", nargs="+", default=["bf16", "int8", "int4"])
    args = p.parse_args()
    if args.engine != "lethe":
        p.error("lab 3 measures your own QuantizedKVCache, so --engine must be lethe")
    device, dtype, preset = labkit.setup(args)
    repo = preset.target
    out = results.run_dir(LAB, args.tag)

    model = labkit.load_engine_model(repo, device, dtype)
    tok = weights.load_tokenizer(repo)
    # Real text, repeated to the context length, so quality numbers mean something.
    base = labkit.text_prompt(tok, labkit.SAMPLE_TEXT, device)
    reps = args.context // base.shape[1] + 1
    prompt = base.repeat(1, reps)[:, : args.context]
    max_len = args.context + args.new_tokens

    # bf16 reference tokens and logits
    ref_cache = make_cache(model, "bf16", max_len)
    ref_tokens = decode.generate(model, prompt, args.new_tokens, ref_cache)
    ref_logits = teacher_forced_logits(
        model, prompt, ref_tokens, make_cache(model, "bf16", max_len)
    )

    rows = []
    for kind in args.kinds:
        timer = GenerationTimer(device)
        cache = make_cache(model, kind, max_len)
        free_tokens = decode.generate(model, prompt, args.new_tokens, cache, timer=timer)
        nbytes = cache.nbytes()
        logits = teacher_forced_logits(model, prompt, ref_tokens, make_cache(model, kind, max_len))
        rows.append(
            {
                "kind": kind,
                "kv_bytes": nbytes,
                "kv_bytes_per_token": nbytes / max_len,
                **timer.summary(),
                "kl_vs_bf16": compare.kl_divergence(ref_logits, logits),
                "top1_vs_bf16": compare.top1_agreement(ref_logits, logits),
                "first_divergence": compare.first_divergence(ref_tokens[0], free_tokens[0]),
            }
        )
        print(rows[-1])
        if kind == "int4":
            print("bf16:", tok.decode(ref_tokens[0][:60]))
            print("int4:", tok.decode(free_tokens[0][:60]))

    results.write_csv(out / "precision.csv", rows)
    results.write_json(
        out / "summary.json",
        results.metadata(
            lab=LAB,
            model=repo,
            context=args.context,
            new_tokens=args.new_tokens,
        ),
    )
    labels = [r["kind"] for r in rows]
    plotting.bars(
        labels,
        {"KV MB": [r["kv_bytes"] / 1e6 for r in rows]},
        title=f"KV memory at {args.context} tokens",
        ylabel="MB",
        path=out / "memory.png",
    )
    plotting.bars(
        labels,
        {"decode tok/s": [r["decode_tok_s"] for r in rows]},
        title=f"Decode speed at {args.context} tokens",
        ylabel="tokens/s",
        path=out / "speed.png",
    )
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
