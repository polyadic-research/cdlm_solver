"""Automatic calibration and staged, resumable parameter search."""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from .configuration import SolverConfig
from .evaluation import TokenScorer
from .initialization import SamplingPrior
from .profiling import (
    CalibrationOptions,
    native_grid,
    probe_response,
    commitment_window,
    measure_priors,
    measure_composition,
)
from .recipe import SamplingRecipe


@dataclass
class SearchSpace:
    leads: tuple = (0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
    temperatures: tuple = (0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0)
    withdrawals: tuple = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5)
    copy_scales: tuple = (0.85, 0.87, 0.9, 0.93, 0.95, 1.0)
    tail_fractions: tuple = (0.125, 0.25, 0.375)
    tail_etas: tuple = (0.0, 0.5, 1.0)

    def __post_init__(self):
        for key, values in asdict(self).items():
            if not values or not all(math.isfinite(v) for v in values):
                raise ValueError(f"{key} must contain finite values")
            if len(set(values)) != len(values):
                raise ValueError(f"{key} must not contain duplicates")
            low = 0 if key in ("withdrawals", "tail_etas") else 1e-12
            if min(values) < low:
                raise ValueError(f"{key} is out of range")
        if max(self.tail_fractions) >= 1:
            raise ValueError("tail fractions must lie strictly between zero and one")


def _json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _read(path):
    return json.loads(Path(path).read_text())


def _key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[
        :20
    ]


def _tensor_hash(tensor, h):
    t = tensor.detach().cpu().contiguous()
    h.update(str((tuple(t.shape), t.dtype)).encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())


def model_fingerprint(adapter, model_id=None):
    """Hash model weights, or an explicit immutable identity for a custom wrapper."""
    h = hashlib.sha256()
    if model_id is not None:
        h.update(str(model_id).encode())
    elif getattr(adapter, "model", None) is not None:
        for name, value in sorted(adapter.model.state_dict().items()):
            h.update(name.encode())
            _tensor_hash(value, h)
    else:
        raise ValueError("provide model_id identifying the weights of your custom adapter")
    if adapter.embedding is not None:
        _tensor_hash(adapter.embedding, h)
    h.update(str((adapter.vocab_size, adapter.state_dim, adapter.schedule.kind)).encode())
    return h.hexdigest()


class _CountedAdapter:
    def __init__(self, adapter):
        self.adapter, self.calls, self.sample_evaluations = adapter, 0, 0

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def predict_logits(self, z, lam, draft):
        self.calls += 1
        self.sample_evaluations += len(z)
        return self.adapter.predict_logits(z, lam, draft)


def _sync(adapter):
    if torch.device(adapter.device).type == "cuda":
        torch.cuda.synchronize(adapter.device)


def _quality(metrics, entropy_min, rep4_max):
    return metrics["entropy"] >= entropy_min and (rep4_max is None or metrics["rep4"] <= rep4_max)


def _rank(row, entropy_min, rep4_max):
    m = row["metrics"]
    if _quality(m, entropy_min, rep4_max):
        return (0, m["gen_ppl"], -m["entropy"], m["rep4"])
    return (1, -m["entropy"], m["rep4"], m["gen_ppl"])


def _metrics(scorer, tokens):
    m = dict(scorer(tokens))
    for name in ("gen_ppl", "entropy", "rep4"):
        if name not in m or not math.isfinite(float(m[name])):
            raise ValueError(f"scorer must return finite {name}")
        m[name] = float(m[name])
    if m["gen_ppl"] <= 0 or m["entropy"] < 0 or not 0 <= m["rep4"] <= 1:
        raise ValueError(
            "scorer must return positive Gen-PPL, nonnegative entropy and Rep4 in [0,1]"
        )
    return {k: m[k] for k in ("gen_ppl", "entropy", "rep4")}


def build_recipe(params, budget, windows, native_end, composition, prior, *, self_conditioning):
    onset, end = windows[params["lead"]]
    frac = params["tail_fraction"]
    n_tail = min(budget - 2, max(1, round(budget * frac))) if frac else 0
    if n_tail and native_end <= end:
        raise ValueError("tail endpoint must follow the collective window")
    if n_tail:
        grid = np.concatenate(
            (np.linspace(onset, end, budget - n_tail), np.linspace(end, native_end, n_tail + 1)[1:])
        ).tolist()
    else:
        grid = np.linspace(onset, end, budget).tolist()
    comp = deepcopy(composition)
    for key in ("copy", "copy_local", "copy_bigram"):
        if key in comp:
            comp[key][1] = [min(1.0, max(0.0, v * params["copy_scale"])) for v in comp[key][1]]
    config = SolverConfig(
        window=(onset, grid[-1]),
        lead=params["lead"],
        temperature=params["temperature"],
        noise_withdrawal=params["withdrawal"],
        self_conditioning=self_conditioning,
        composition=comp,
        history_span=(end - onset) / 15,
        cutoff=end if n_tail else None,
        tail_sampler="ddpm" if n_tail and params["tail_eta"] > 0 else "ddim",
        tail_eta=params["tail_eta"] if n_tail else 1.0,
    )
    return SamplingRecipe(config, prior, grid)


def _generate(adapter, recipe, *, length, samples, batch_size, seed, directory, emit):
    """Checkpoint complete batches; identical seeds make a stopped batch replayable."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    banks, seconds = [], 0.0
    for offset in range(0, samples, batch_size):
        n = min(batch_size, samples - offset)
        path = directory / f"batch_{offset:08d}.pt"
        if path.exists():
            data = torch.load(path, map_location="cpu", weights_only=True)
            tokens = data["tokens"]
            if tuple(tokens.shape) != (n, length):
                raise ValueError(f"cached batch shape differs: {path}")
            seconds += data["seconds"]
        else:
            _sync(adapter)
            started = time.perf_counter()
            noise = adapter.noise(n, length, seed, offset)
            tokens = recipe.sample(adapter, noise, seed=seed + offset).cpu()
            _sync(adapter)
            elapsed = time.perf_counter() - started
            seconds += elapsed
            tmp = path.with_suffix(".tmp")
            torch.save(dict(tokens=tokens, seconds=elapsed), tmp)
            tmp.replace(path)
            emit("batch", completed=offset + n, total=samples, directory=str(directory))
        banks.append(tokens)
    return torch.cat(banks), seconds


@dataclass
class TuningResult:
    output_dir: Path
    selections: dict
    recipes: dict = field(default_factory=dict)

    def for_steps(self, steps):
        if steps not in self.recipes:
            self.recipes[steps] = SamplingRecipe.load(self.output_dir / f"{steps}_nfe")
        return self.recipes[steps]

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls(directory, _read(directory / "summary.json")["selections"])


def autotune(
    adapter,
    *,
    tokenizer=None,
    scorer=None,
    scorer_id=None,
    model_id=None,
    num_inference_steps=(8, 16, 32),
    candidates_per_budget=24,
    samples_per_candidate=64,
    validation_samples=256,
    batch_size=1,
    length=None,
    entropy_min=None,
    rep4_max=None,
    reference_texts=None,
    tail="auto",
    self_conditioning=None,
    calibration=None,
    search_space=None,
    window=None,
    initial_parameters=None,
    token_sets=None,
    seed=26460000,
    validation_seed=26470000,
    calibration_seed=26340000,
    output_dir="recipes/model",
    calibration_dir=None,
    progress=None,
):
    """Calibrate once, search 16 NFE first, and export a complete recipe per budget.

    A custom scorer accepts a CPU token bank and returns gen_ppl, entropy, rep4.
    Its scorer_id and a custom adapter's model_id identify resumable work.
    Repeating the same call resumes completed calibration stages and sample batches.
    """
    budgets = list(num_inference_steps)
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or any(not isinstance(n, int) or n < 4 for n in budgets)
    ):
        raise ValueError("num_inference_steps must contain distinct integer budgets >= 4")
    for name, value in dict(
        candidates_per_budget=candidates_per_budget,
        samples_per_candidate=samples_per_candidate,
        validation_samples=validation_samples,
        batch_size=batch_size,
    ).items():
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if tail not in ("auto", "off", "on"):
        raise ValueError("tail must be auto, off, or on")
    if tail == "auto" and candidates_per_budget < 3:
        raise ValueError("tail='auto' needs at least three candidates")
    if rep4_max is not None and (not math.isfinite(rep4_max) or not 0 <= rep4_max <= 1):
        raise ValueError("rep4_max must lie in [0, 1]")
    calibration = calibration or CalibrationOptions()
    space = search_space or SearchSpace()
    if initial_parameters:
        allowed = {"lead", "temperature", "withdrawal", "copy_scale", "tail_fraction", "tail_eta"}
        if set(initial_parameters) - allowed:
            raise ValueError("unknown initial_parameters field")
        for name, value in initial_parameters.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid initial {name}")
            if name in ("lead", "temperature", "copy_scale") and value == 0:
                raise ValueError(f"initial {name} must be positive")
        if initial_parameters.get("tail_fraction", 0) >= 1:
            raise ValueError("initial tail_fraction must be less than one")
    length = getattr(adapter, "length", None) if length is None else length
    if not isinstance(length, int) or length < 4:
        raise ValueError("provide a sequence length >= 4")
    if abs(seed - validation_seed) < max(samples_per_candidate, validation_samples):
        raise ValueError("development and validation sample seeds must not overlap")
    if self_conditioning is None:
        config = getattr(getattr(adapter, "model", None), "config", None)
        self_conditioning = getattr(adapter, "supports_self_conditioning", None)
        if self_conditioning is None:
            self_conditioning = bool(getattr(config, "self_conditioning", False))
    if scorer is None:
        scorer = TokenScorer(tokenizer, device=adapter.device)
    score_key = scorer_id if scorer_id is not None else getattr(scorer, "cache_key", None)
    if score_key is None:
        raise ValueError("provide scorer_id for a custom scoring function")
    if entropy_min is None:
        if reference_texts is None or not hasattr(scorer, "reference_entropy"):
            raise ValueError("provide entropy_min or reference_texts with a TokenScorer")
        entropy_min = scorer.reference_entropy(reference_texts)
    if not math.isfinite(entropy_min) or entropy_min < 0:
        raise ValueError("entropy_min must be finite and nonnegative")
    if isinstance(tokenizer, str):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    boundary_ids = []
    if token_sets is None and tokenizer is not None:
        encoded = [tokenizer.encode(t, add_special_tokens=False) for t in (".", "!", "?")]
        boundary_ids = sorted(
            {v[0] for v in encoded if len(v) == 1 and 0 <= v[0] < adapter.vocab_size}
        )
    root = Path(output_dir)
    native = native_grid(adapter, calibration.prior_steps)
    identity = dict(
        format_version=1,
        model=model_fingerprint(adapter, model_id),
        scorer=score_key,
        geometry=[adapter.vocab_size, adapter.state_dim, length, adapter.schedule.kind],
        native_grid=native.tolist(),
        device=str(adapter.device),
        torch_version=str(torch.__version__),
        precision=getattr(adapter, "precision", None),
        draft_mode=getattr(adapter, "draft_mode", None),
        adapter_type=type(adapter).__module__ + "." + type(adapter).__qualname__,
        matmul_precision=torch.get_float32_matmul_precision(),
        budgets=budgets,
        candidates_per_budget=candidates_per_budget,
        samples_per_candidate=samples_per_candidate,
        validation_samples=validation_samples,
        batch_size=batch_size,
        entropy_min=entropy_min,
        rep4_max=rep4_max,
        tail=tail,
        self_conditioning=bool(self_conditioning),
        calibration=asdict(calibration),
        space=asdict(space),
        window=window,
        initial_parameters=initial_parameters,
        token_sets=token_sets,
        boundary_ids=boundary_ids,
        seed=seed,
        validation_seed=validation_seed,
        calibration_seed=calibration_seed,
    )
    identity = json.loads(json.dumps(identity, allow_nan=False))
    manifest = root / "manifest.json"
    if manifest.exists() and _read(manifest) != identity:
        raise ValueError("output_dir belongs to a different search; choose a new directory")
    if not manifest.exists() and root.exists() and any(root.iterdir()):
        raise ValueError("output_dir is not empty and has no search manifest")
    _json(manifest, identity)

    def emit(stage, **data):
        event = dict(stage=stage, **data)
        if progress is not None:
            progress(event)

    counted = _CountedAdapter(adapter)
    calibration_identity = {
        k: identity[k]
        for k in (
            "format_version",
            "model",
            "geometry",
            "native_grid",
            "device",
            "torch_version",
            "precision",
            "adapter_type",
            "matmul_precision",
            "calibration",
            "window",
            "token_sets",
            "calibration_seed",
            "batch_size",
        )
    }
    calibration_identity["leads"] = list(space.leads)
    calibration_identity["boundary_ids"] = boundary_ids
    cache = (
        Path(calibration_dir) / _key(calibration_identity)
        if calibration_dir is not None
        else root / "calibration"
    )
    cache.mkdir(parents=True, exist_ok=True)

    def measured(name, fn):
        path = cache / f"{name}.json"
        if path.exists():
            emit("cached", name=name)
            return _read(path)["data"]
        before, samples_before = counted.calls, counted.sample_evaluations
        emit("calibration", name=name)
        _sync(adapter)
        started = time.perf_counter()
        data = fn()
        _sync(adapter)
        _json(
            path,
            dict(
                data=data,
                network_calls=counted.calls - before,
                sample_evaluations=counted.sample_evaluations - samples_before,
                seconds=time.perf_counter() - started,
            ),
        )
        return data

    if window is None:
        probe = measured(
            "response", lambda: probe_response(counted, length, calibration, seed=calibration_seed)
        )
        windows = {h: commitment_window(probe, h) for h in space.leads}
        windows = {h: w for h, w in windows.items() if w is not None}
        native_end = probe["native_range"][1]
    else:
        if len(window) != 2 or not native[0] <= window[0] < window[1] <= native[-1]:
            raise ValueError("window must be an increasing pair within the native range")
        windows = {h: tuple(window) for h in space.leads}
        native_end = float(native[-1])
    if not windows:
        raise ValueError(
            "no measured commitment window for these leads; expand leads or supply window"
        )
    tails_available = all(w[1] < native_end - 1e-9 for w in windows.values())
    if tail == "on" and not tails_available:
        raise ValueError("the window ends at the native endpoint, leaving no tail interval")
    use_tail = tail != "off" and tails_available
    _json(cache / "windows.json", {str(h): list(w) for h, w in windows.items()})
    onsets = sorted(set(w[0] for w in windows.values()))

    def priors_stage():
        items = measure_priors(
            counted,
            length,
            onsets,
            calibration,
            batch_size=batch_size,
            seed=calibration_seed + 610000,
        )
        # Frequency sets use the middle lead's onset. The means stay position-dependent.
        central = min(windows, key=lambda h: abs(h - 1.0))
        marginal = items[windows[central][0]][1]
        for onset, (prior, _) in items.items():
            path = cache / ("prior_" + _key(onset) + ".npz")
            prior.save(path)
        return dict(marginal=marginal.tolist())

    # A prior stage is complete only when all its binary outputs are present.
    if (cache / "priors.json").exists() and any(
        not (cache / ("prior_" + _key(t) + ".npz")).exists() for t in onsets
    ):
        raise ValueError("cached calibration is missing a prior archive")
    prior_data = measured("priors", priors_stage)
    sets = deepcopy(token_sets) if token_sets is not None else {}
    if token_sets is None:
        ranked = np.argsort(-np.asarray(prior_data["marginal"]))
        if adapter.vocab_size > 1000:
            sets["head"] = ranked[:1000].tolist()
        if adapter.vocab_size > 10000:
            sets["head10k"] = ranked[:10000].tolist()
        if boundary_ids:
            sets["bound"] = boundary_ids
    comp = measured(
        "composition",
        lambda: measure_composition(
            counted,
            length,
            calibration,
            token_sets=sets,
            batch_size=batch_size,
            seed=calibration_seed + 20000,
        ),
    )
    priors = {t: SamplingPrior.load(cache / ("prior_" + _key(t) + ".npz")) for t in onsets}
    result = TuningResult(root, {})
    warm = initial_parameters
    order = ([16] if 16 in budgets else []) + [n for n in budgets if n != 16]
    for budget in order:
        emit("search", num_inference_steps=budget)
        trials = []
        seen = set()
        base = dict(
            lead=min(windows, key=lambda h: abs(h - 1.0)),
            temperature=0.65,
            withdrawal=1.0 if adapter.embedding is not None else 0.0,
            copy_scale=1.0,
            tail_fraction=0.0,
            tail_eta=0.0,
        )
        if warm:
            if set(warm) - set(base):
                raise ValueError("unknown initial_parameters field")
            base.update(warm)
        base["lead"] = min(windows, key=lambda h: abs(h - base["lead"]))
        if not use_tail:
            base.update(tail_fraction=0.0, tail_eta=0.0)
        elif tail == "on" and not base["tail_fraction"]:
            base.update(tail_fraction=0.25, tail_eta=0.5 if adapter.schedule.kind == "vp" else 0.0)
        choices = dict(
            lead=list(windows),
            temperature=list(space.temperatures),
            withdrawal=list(space.withdrawals) if adapter.embedding is not None else [0.0],
            copy_scale=list(space.copy_scales),
        )
        for key, values in choices.items():
            base[key] = min(values, key=lambda v: abs(v - base[key]))

        def trial(params):
            params = dict(params)
            if not params["tail_fraction"]:
                params["tail_eta"] = 0.0
            if adapter.schedule.kind != "vp":
                params["tail_eta"] = 0.0
            recipe = build_recipe(
                params,
                budget,
                windows,
                native_end,
                comp,
                priors[windows[params["lead"]][0]],
                self_conditioning=self_conditioning,
            )
            signature = _key(dict(config=asdict(recipe.config), grid=recipe.timesteps))
            if signature in seen or len(trials) >= candidates_per_budget:
                return
            seen.add(signature)
            folder = root / "trials" / f"{budget}_nfe" / signature
            path = folder / "result.json"
            if path.exists():
                row = _read(path)
            else:
                tokens, seconds = _generate(
                    counted,
                    recipe,
                    length=length,
                    samples=samples_per_candidate,
                    batch_size=batch_size,
                    seed=seed,
                    directory=folder,
                    emit=emit,
                )
                started = time.perf_counter()
                metrics = _metrics(scorer, tokens)
                row = dict(
                    id=signature,
                    parameters=params,
                    metrics=metrics,
                    seed=seed,
                    n=samples_per_candidate,
                    num_inference_steps=budget,
                    network_calls=math.ceil(samples_per_candidate / batch_size) * budget,
                    sample_evaluations=samples_per_candidate * budget,
                    generation_seconds=seconds,
                    scoring_seconds=time.perf_counter() - started,
                )
                _json(path, row)
            trials.append(row)
            emit(
                "candidate",
                num_inference_steps=budget,
                completed=len(trials),
                total=candidates_per_budget,
                metrics=row["metrics"],
                parameters=params,
            )

        # Compare completion strategies before refining the winning branch.
        trial(base)
        if use_tail:
            fraction = min(space.tail_fractions, key=lambda v: abs(v - 0.25))
            if tail == "auto":
                trial(dict(base, tail_fraction=0.0, tail_eta=0.0))
            trial(dict(base, tail_fraction=fraction, tail_eta=0.0))
            if adapter.schedule.kind == "vp":
                trial(
                    dict(
                        base,
                        tail_fraction=fraction,
                        tail_eta=min(space.tail_etas, key=lambda v: abs(v - 0.5)),
                    )
                )
        coarse = max(len(trials), math.ceil(candidates_per_budget / 2))
        coarse_pool = [dict(base, lead=h) for h in windows]
        coarse_pool += [dict(base, temperature=t) for t in space.temperatures]
        for params in coarse_pool:
            if len(trials) >= coarse:
                break
            trial(params)
        best = min(trials, key=lambda row: _rank(row, entropy_min, rep4_max))["parameters"]
        pool = []
        for key, values in choices.items():
            for value in sorted(values, key=lambda v: abs(v - best[key])):
                if value != best[key]:
                    pool.append(dict(best, **{key: value}))
        if best["tail_fraction"]:
            for fraction in space.tail_fractions:
                for eta in space.tail_etas if adapter.schedule.kind == "vp" else [0.0]:
                    pool.append(dict(best, tail_fraction=fraction, tail_eta=eta))
        rng = np.random.default_rng(seed + budget)
        # Interleave nearby coordinate moves before broader joint candidates.
        rng.shuffle(pool)
        for params in pool:
            trial(params)
        for _ in range(candidates_per_budget * 50):
            if len(trials) >= candidates_per_budget:
                break
            params = dict(best)
            for key, values in choices.items():
                params[key] = float(rng.choice(values))
            if best["tail_fraction"]:
                params["tail_fraction"] = float(rng.choice(space.tail_fractions))
                params["tail_eta"] = (
                    float(rng.choice(space.tail_etas)) if adapter.schedule.kind == "vp" else 0.0
                )
            trial(params)
        winner = min(trials, key=lambda row: _rank(row, entropy_min, rep4_max))
        params = winner["parameters"]
        recipe = build_recipe(
            params,
            budget,
            windows,
            native_end,
            comp,
            priors[windows[params["lead"]][0]],
            self_conditioning=self_conditioning,
        )
        destination = root / f"{budget}_nfe"
        recipe.save(destination)
        validation_path = destination / "validation.json"
        if validation_path.exists():
            validation = _read(validation_path)
        else:
            tokens, seconds = _generate(
                counted,
                recipe,
                length=length,
                samples=validation_samples,
                batch_size=batch_size,
                seed=validation_seed,
                directory=destination / "validation",
                emit=emit,
            )
            validation = dict(
                metrics=_metrics(scorer, tokens),
                seed=validation_seed,
                n=validation_samples,
                generation_seconds=seconds,
                network_calls=math.ceil(validation_samples / batch_size) * budget,
                sample_evaluations=validation_samples * budget,
            )
            _json(validation_path, validation)
        selection = dict(
            candidate=winner["id"],
            parameters=params,
            development=winner["metrics"],
            validation=validation["metrics"],
            candidates_evaluated=len(trials),
            quality_met=_quality(winner["metrics"], entropy_min, rep4_max),
            validation_quality_met=_quality(validation["metrics"], entropy_min, rep4_max),
        )
        _json(destination / "selection.json", selection)
        _json(destination / "candidates.json", trials)
        result.selections[str(budget)] = selection
        result.recipes[budget] = recipe
        if budget == 16 or 16 not in budgets:
            warm = params
        _json(
            root / "summary.json",
            dict(selections=result.selections, entropy_min=entropy_min, rep4_max=rep4_max),
        )
        emit("selected", num_inference_steps=budget, **selection)
    return result
