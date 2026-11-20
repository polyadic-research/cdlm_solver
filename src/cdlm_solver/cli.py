"""Generate token banks with a paper preset or a saved solver configuration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import torch
from .configuration import SolverConfig
from .models import LangFlowAdapter, FLMAdapter, InternalAAdapter, InternalBAdapter
from .presets import load_preset
from .scheduler import CDLMSolver
from .calibration import estimate_prior
from .initialization import SamplingPrior
from .baselines import sample_baseline
from .recipe import SamplingRecipe


def load_adapter(args, p):
    torch.set_float32_matmul_precision("highest")
    precision = args.precision or ("bf16" if args.model.startswith("internal") else "fp32")
    if args.model.startswith("internal"):
        if not args.loader or not args.checkpoint:
            p.error("internal models require --loader and --checkpoint")
        cls = InternalAAdapter if args.model == "internal_a" else InternalBAdapter
        a = cls.from_checkpoint(
            args.checkpoint, loader=args.loader, device=args.device, precision=precision
        )
    else:
        if not args.source:
            p.error("provide --source pointing to the upstream model repository")
        cls = LangFlowAdapter if args.model.startswith("lf_") else FLMAdapter
        a = cls.from_pretrained(
            args.model.split("_")[1],
            source=args.source,
            checkpoint=args.checkpoint,
            device=args.device,
            precision=precision,
        )
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=["lf_owt", "lf_lm1b", "flm_owt", "flm_lm1b", "internal_a", "internal_b"],
        required=True,
    )
    p.add_argument("--source", help="Path to the upstream model source")
    p.add_argument("--checkpoint")
    p.add_argument("--loader", help="Internal model inference module exposing load_checkpoint")
    p.add_argument("--steps", type=int)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=26470000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["fp32", "bf16"])
    configs = p.add_mutually_exclusive_group()
    configs.add_argument("--config", type=Path)
    configs.add_argument("--recipe", type=Path, help="Exported autotune recipe directory")
    p.add_argument("--prior", type=Path)
    p.add_argument(
        "--estimate-prior",
        action="store_true",
        help="Estimate and save a prior when no saved prior is supplied",
    )
    p.add_argument(
        "--method",
        choices=["solver", "native", "dpm2m", "dpm3m", "laddim", "higs", "mg", "clamp"],
        default="solver",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    recipe = SamplingRecipe.load(args.recipe) if args.recipe else None
    if recipe is not None:
        if args.method != "solver":
            p.error("--recipe is used with --method solver")
        if args.steps is not None and args.steps != len(recipe.timesteps):
            p.error("--steps differs from the exported recipe budget")
        args.steps = len(recipe.timesteps)
    else:
        args.steps = 16 if args.steps is None else args.steps
    if min(args.samples, args.batch_size) < 1 or args.steps < 2:
        p.error("samples and batch-size must be positive; steps must be at least two")
    a = load_adapter(args, p)
    config, prior, timesteps = None, None, None
    if args.method == "solver":
        if recipe is not None:
            config, prior, timesteps = recipe.config, recipe.prior, recipe.timesteps
        elif args.config:
            config = SolverConfig.load(args.config)
        else:
            config, prior, timesteps = load_preset(args.model, args.steps, device=args.device)
        if args.prior:
            prior = SamplingPrior.load(args.prior, device=args.device)
        if prior is None:
            if not args.estimate_prior:
                p.error("this preset needs a prior: pass --prior prior.npz or --estimate-prior")
            # LF/FLM paper prior uses the first native label; internal models use the window start.
            lam0 = -5.0 if args.model.startswith("flm") else float(a.native_timesteps(2)[0])
            if args.model.startswith("internal"):
                lam0 = config.window[0]
            prior = SamplingPrior(
                probabilities=estimate_prior(a, a.length, lam0, batch_size=args.batch_size)
            )
    args.output.mkdir(parents=True, exist_ok=True)
    if prior is not None:
        prior.save(args.output / "prior.npz")
    if recipe is not None:
        SamplingRecipe(config, prior, timesteps).save(args.output)
    if config is not None:
        config.save(args.output / "solver_config.json")
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    banks = []
    for offset in range(0, args.samples, args.batch_size):
        noise = a.noise(min(args.batch_size, args.samples - offset), a.length, args.seed, offset)
        if args.method == "solver":
            tokens = CDLMSolver(a, config, prior).sample(
                noise,
                args.steps,
                timesteps=timesteps,
                seed=args.seed + offset if recipe else args.seed,
            )
        else:
            tokens = sample_baseline(
                a,
                noise,
                a.native_timesteps(args.steps),
                args.method,
                self_conditioning=not args.model.startswith("flm"),
            )
        banks.append(tokens.cpu())
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    torch.save(torch.cat(banks), args.output / "tokens.pt")
    metadata = dict(
        model=args.model,
        method=args.method,
        steps=args.steps,
        samples=args.samples,
        seed=args.seed,
        batch_size=args.batch_size,
        precision=args.precision or ("bf16" if args.model.startswith("internal") else "fp32"),
        seconds=elapsed,
        seconds_per_sample=elapsed / args.samples,
        torch_version=torch.__version__,
        config=asdict(config) if config else None,
        timesteps=list(timesteps) if timesteps is not None else None,
    )
    (args.output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {args.samples} samples to {args.output} ({elapsed:.2f} seconds)")


if __name__ == "__main__":
    main()
