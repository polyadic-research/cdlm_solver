"""Calibrate and search decoding settings for a model."""

import argparse
import json
from pathlib import Path
from .cli import load_adapter
from .evaluation import TokenScorer
from .profiling import CalibrationOptions
from .presets import load_preset
from .tuning import autotune, SearchSpace


FLOORS = dict(
    lf_owt=5.45, lf_lm1b=4.30, flm_owt=5.20, flm_lm1b=4.30, internal_a=5.40, internal_b=5.40
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(FLOORS), required=True)
    p.add_argument("--source")
    p.add_argument("--checkpoint")
    p.add_argument("--loader")
    p.add_argument("--precision", choices=["fp32", "bf16"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--candidates", type=int, default=24, help="Maximum candidates per NFE budget")
    p.add_argument("--samples", type=int, default=64, help="Development samples per candidate")
    p.add_argument("--validation-samples", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--entropy-min", type=float)
    p.add_argument("--rep4-max", type=float)
    p.add_argument("--reference-texts", type=Path, help="One reference text per line")
    p.add_argument("--tail", choices=["auto", "off", "on"], default="auto")
    p.add_argument("--window", type=float, nargs=2, help="Use a supplied collective window")
    p.add_argument("--calibration", type=Path, help="JSON fields for CalibrationOptions")
    p.add_argument("--search-space", type=Path, help="JSON fields for SearchSpace")
    p.add_argument("--seed", type=int, default=26460000)
    p.add_argument("--validation-seed", type=int, default=26470000)
    p.add_argument("--calibration-dir", type=Path, help="Share calibration between searches")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    adapter = load_adapter(args, p)
    dataset = "internal" if args.model.startswith("internal") else args.model.split("_")[1]
    scorer = TokenScorer(getattr(adapter, "tokenizer", None), dataset=dataset, device=args.device)
    # Tokenizer loading also supplies sentence-boundary IDs for calibration.
    from transformers import AutoTokenizer

    tokenizer = (
        scorer.source
        if not isinstance(scorer.source, str)
        else AutoTokenizer.from_pretrained(scorer.source)
    )
    reference = args.reference_texts.read_text().splitlines() if args.reference_texts else None
    entropy_min = args.entropy_min
    if entropy_min is None and reference is None:
        entropy_min = FLOORS[args.model]
    cfg, _, _ = load_preset(args.model, 16)
    initial = dict(
        lead=cfg.lead,
        temperature=cfg.temperature,
        withdrawal=cfg.noise_withdrawal,
        copy_scale=0.87 if args.model == "internal_b" else 1.0,
        tail_fraction=0.25 if cfg.cutoff is not None else 0.0,
        tail_eta=cfg.tail_eta if cfg.cutoff is not None else 0.0,
    )

    def progress(event):
        stage = event["stage"]
        if stage == "candidate":
            m = event["metrics"]
            print(
                f"{event['num_inference_steps']} NFE: {event['completed']}/{event['total']} "
                f"Gen-PPL {m['gen_ppl']:.3f}, entropy {m['entropy']:.3f}, Rep4 {m['rep4']:.3%}",
                flush=True,
            )
        elif stage in ("calibration", "cached"):
            print(f"{stage}: {event['name']}", flush=True)
        elif stage == "selected":
            print(f"Saved {event['num_inference_steps']}-NFE recipe", flush=True)

    autotune(
        adapter,
        tokenizer=tokenizer,
        scorer=scorer,
        num_inference_steps=args.steps,
        candidates_per_budget=args.candidates,
        samples_per_candidate=args.samples,
        validation_samples=args.validation_samples,
        batch_size=args.batch_size,
        entropy_min=entropy_min,
        rep4_max=args.rep4_max,
        reference_texts=reference,
        tail=args.tail,
        window=args.window,
        initial_parameters=initial,
        calibration=CalibrationOptions(**json.loads(args.calibration.read_text()))
        if args.calibration
        else None,
        search_space=SearchSpace(**json.loads(args.search_space.read_text()))
        if args.search_space
        else None,
        seed=args.seed,
        validation_seed=args.validation_seed,
        output_dir=args.output,
        calibration_dir=args.calibration_dir,
        progress=progress,
    )
    print(f"Search complete: {args.output}")


if __name__ == "__main__":
    main()
