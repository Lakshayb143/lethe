"""Lab 4: speculative decoding, acceptance rate and speedup across draft lengths."""

from __future__ import annotations

from lethe import labkit, plotting, results, weights
from lethe.engine import accounting, decode
from lethe.timing import GenerationTimer

LAB = "04-speculative-decoding"


def main() -> None:
    p = labkit.base_args(__doc__)
    p.add_argument("--draft-lens", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    p.add_argument("--new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()
    if args.engine != "lethe":
        p.error("lab 4 measures your own speculative_generate, so --engine must be lethe")
    device, dtype, preset = labkit.setup(args)
    if preset.drafter is None:
        p.error(f"preset {args.preset} has no drafter")
    out = results.run_dir(LAB, args.tag)

    target = labkit.load_engine_model(preset.target, device, dtype)
    drafter = labkit.load_engine_model(preset.drafter, device, dtype)
    tok = weights.load_tokenizer(preset.target)
    prompt = labkit.text_prompt(tok, labkit.SAMPLE_TEXT, device)
    max_len = prompt.shape[1] + args.new_tokens + max(args.draft_lens) + 1

    def plain(model) -> tuple[GenerationTimer, object]:
        timer = GenerationTimer(device)
        toks = decode.generate(
            model,
            prompt,
            args.new_tokens,
            model.new_cache(max_seq_len=max_len),
            temperature=args.temperature,
            timer=timer,
        )
        return timer, toks

    plain(target)  # warm-up
    t_target, base_tokens = plain(target)
    t_drafter, _ = plain(drafter)
    target_step = 1 / t_target.decode_tokens_per_s
    drafter_step = 1 / t_drafter.decode_tokens_per_s
    cost_ratio = drafter_step / target_step
    print(
        f"target {t_target.decode_tokens_per_s:.1f} tok/s, drafter "
        f"{t_drafter.decode_tokens_per_s:.1f} tok/s, cost ratio {cost_ratio:.3f}"
    )

    rows = []
    for k in args.draft_lens:
        stats: dict = {}
        timer = GenerationTimer(device)
        spec_tokens = decode.speculative_generate(
            target,
            drafter,
            prompt,
            args.new_tokens,
            target.new_cache(max_seq_len=max_len),
            drafter.new_cache(max_seq_len=max_len),
            draft_len=k,
            temperature=args.temperature,
            timer=timer,
            stats=stats,
        )
        drafted = stats.get("drafted", 0)
        alpha = stats.get("accepted", 0) / drafted if drafted else float("nan")
        speed = timer.decode_tokens_per_s
        rows.append(
            {
                "draft_len": k,
                **stats,
                "acceptance_rate": alpha,
                "decode_tok_s": speed,
                "speedup": speed * target_step,
                "predicted_speedup": labkit.try_predict(
                    accounting.expected_speedup, alpha, k, cost_ratio
                ),
                "matches_greedy": (
                    bool((spec_tokens == base_tokens).all()) if args.temperature == 0 else None
                ),
            }
        )
        print(rows[-1])

    results.write_csv(out / "spec.csv", rows)
    results.write_json(
        out / "summary.json",
        results.metadata(
            lab=LAB,
            target=preset.target,
            drafter=preset.drafter,
            temperature=args.temperature,
            cost_ratio=cost_ratio,
            target_tok_s=t_target.decode_tokens_per_s,
            drafter_tok_s=t_drafter.decode_tokens_per_s,
        ),
    )
    x = [r["draft_len"] for r in rows]
    pred = [r["predicted_speedup"] for r in rows]
    plotting.predicted_vs_measured(
        x,
        [r["speedup"] for r in rows],
        pred if all(v is not None for v in pred) else None,
        title="Speculative decoding speedup",
        xlabel="draft length k",
        ylabel="x plain decode",
        path=out / "speedup.png",
        ceiling=1.0,
        ceiling_label="no gain",
    )
    plotting.predicted_vs_measured(
        x,
        [r["acceptance_rate"] for r in rows],
        title="Acceptance rate",
        xlabel="draft length k",
        ylabel="accepted / drafted",
        path=out / "acceptance.png",
    )
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
