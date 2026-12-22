"""Lab 2: TTFT across prompt lengths, decode tokens/s across context lengths."""

from __future__ import annotations

from lethe import labkit, plotting, results, specs, weights
from lethe.device import bytes_per_element
from lethe.engine import accounting, decode
from lethe.timing import GenerationTimer

LAB = "02-prefill-vs-decode"


def main() -> None:
    p = labkit.base_args(__doc__)
    p.add_argument("--spec", default="m5air", choices=sorted(specs.ALL))
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 2048, 4096, 8192]
    )
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()
    device, dtype, preset = labkit.setup(args)
    repo = preset.target
    config = weights.load_config(repo)
    spec = specs.get(args.spec)
    bpe = bytes_per_element(dtype)
    out = results.run_dir(LAB, args.tag)

    if args.engine == "reference":
        from lethe import reference

        model, _ = reference.load(repo, device, dtype)
    else:
        model = labkit.load_engine_model(repo, device, dtype)

    def run_once(n_prompt: int) -> GenerationTimer:
        timer = GenerationTimer(device)
        ids = labkit.random_prompt(config["vocab_size"], n_prompt, device)
        if args.engine == "reference":
            from lethe import reference

            reference.timed_greedy(model, ids, args.new_tokens, timer)
        else:
            cache = model.new_cache(max_seq_len=n_prompt + args.new_tokens)
            decode.generate(model, ids, args.new_tokens, cache, timer=timer)
        return timer

    for _ in range(args.warmup):
        run_once(args.lengths[0])

    rows = []
    for n in args.lengths:
        s = run_once(n).summary()
        bytes_step = labkit.try_predict(
            accounting.bytes_read_per_decode_step, config, n, 1, bpe, bpe
        )
        ceiling = (
            labkit.try_predict(
                accounting.decode_ceiling_tokens_per_s, bytes_step, spec.bandwidth_gbs
            )
            if bytes_step
            else None
        )
        rows.append({"prompt_len": n, **s, "predicted_decode_ceiling": ceiling})
        print(rows[-1])

    results.write_csv(out / "timing.csv", rows)
    results.write_json(
        out / "summary.json",
        results.metadata(
            lab=LAB,
            model=repo,
            engine=args.engine,
            spec=spec.name,
            new_tokens=args.new_tokens,
        ),
    )
    x = [r["prompt_len"] for r in rows]
    plotting.predicted_vs_measured(
        x,
        [r["ttft_ms"] for r in rows],
        title=f"TTFT, {repo}",
        xlabel="prompt tokens",
        ylabel="ms",
        path=out / "ttft.png",
        logx=True,
        logy=True,
    )
    pred = [r["predicted_decode_ceiling"] for r in rows]
    plotting.predicted_vs_measured(
        x,
        [r["decode_tok_s"] for r in rows],
        pred if all(v is not None for v in pred) else None,
        title=f"Decode speed, {repo} on {spec.name}",
        xlabel="context tokens",
        ylabel="tokens/s",
        path=out / "decode.png",
        logx=True,
    )
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
