"""Measure commitment windows, position-dependent priors, and composition curves."""

from dataclasses import dataclass
import math
import numpy as np
import torch
from .initialization import SamplingPrior
from .projection import comp_masses, local_copy_mass, bigram_copy_mass


@dataclass
class CalibrationOptions:
    trajectory_steps: int = 512
    probe_nodes: int = 24
    power_iterations: int = 16
    probe_samples: int = 4
    finite_difference: float = 1e-3
    prior_steps: int = 1024
    samples: int = 64
    composition_steps: int = 256
    entropy_bins: int = 60
    local_window: int = 16

    def __post_init__(self):
        for name in ("trajectory_steps", "prior_steps", "composition_steps"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 3:
                raise ValueError(f"{name} must be an integer >= 3")
        for name in (
            "probe_nodes",
            "power_iterations",
            "probe_samples",
            "samples",
            "entropy_bins",
            "local_window",
        ):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.finite_difference) or self.finite_difference <= 0:
            raise ValueError("finite_difference must be positive")


def native_grid(adapter, steps):
    if adapter.native_timesteps is None:
        raise ValueError("autotune needs adapter.native_timesteps(num_steps)")
    grid = np.asarray(adapter.native_timesteps(steps), dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or (np.diff(grid) <= 0).any():
        raise ValueError("native timesteps must be finite and strictly increasing")
    return grid


def probe_response(adapter, length, options, *, seed=26340000):
    with adapter.calibration_context():
        return _probe_response(adapter, length, options, seed=seed)


@torch.inference_mode()
def _probe_response(adapter, length, options, *, seed=26340000):
    """Finite-difference power iteration along a draft-free native trajectory."""
    ends = native_grid(adapter, options.trajectory_steps)[[0, -1]]
    grid = np.linspace(*ends, options.trajectory_steps)
    chosen = set(np.linspace(1, len(grid) - 2, options.probe_nodes).astype(int))
    z = adapter.native_init(adapter.noise(options.probe_samples, length, seed), float(grid[0]))
    gen = torch.Generator(device=adapter.device).manual_seed(seed + 1)
    rows = []
    for k, lam in enumerate(grid):
        lam = float(lam)
        p = torch.softmax(adapter.predict_logits(z, lam, None).float(), -1)
        if k in chosen:

            def jv(v):
                delta = adapter.schedule.alpha(lam) * options.finite_difference * v
                plus = torch.softmax(adapter.predict_logits(z + delta, lam, None).float(), -1)
                minus = torch.softmax(adapter.predict_logits(z - delta, lam, None).float(), -1)
                return (adapter.mean(plus) - adapter.mean(minus)) / (2 * options.finite_difference)

            v = torch.randn(z.shape, generator=gen, device=z.device)
            v /= v.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            for _ in range(options.power_iterations):
                w = jv(v)
                v = w / w.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            w = jv(v)
            ev = adapter.dot_tokens(v)
            covariance = p * (ev - (p * ev).sum(-1, keepdim=True))
            diagonal = math.exp(2 * lam) * adapter.mean(covariance)
            rq = (v * w).sum((1, 2))
            dq = (v * diagonal).sum((1, 2))
            # A zero response never crosses the opening threshold.
            share = torch.where(rq.abs() > 1e-10, dq / rq, torch.zeros_like(rq))
            if not torch.isfinite(rq).all() or not torch.isfinite(share).all():
                raise FloatingPointError("nonfinite window probe; increase finite_difference")
            rows.append(
                dict(
                    lam=lam,
                    top_rq=rq.cpu().tolist(),
                    top_diag_share=share.cpu().tolist(),
                    posterior_entropy=float(-(p * p.clamp_min(1e-30).log()).sum(-1).mean()),
                )
            )
        if k + 1 < len(grid):
            z = adapter.step(z, adapter.mean(p), lam, float(grid[k + 1]))
    return dict(native_range=ends.tolist(), rows=rows)


def commitment_window(probe, lead):
    """First rho >= 1/H crossing, followed by same-position contribution >= 0.5."""
    if not math.isfinite(lead) or lead <= 0:
        raise ValueError("lead must be positive for a measured window")
    rows = probe["rows"]
    threshold = 1 / lead
    for i, row in enumerate(rows):
        rho = float(np.median(row["top_rq"]))
        if rho < threshold:
            continue
        onset = row["lam"]
        if i:
            prev = rows[i - 1]
            lower = float(np.median(prev["top_rq"]))
            onset = prev["lam"] + (row["lam"] - prev["lam"]) * (threshold - lower) / (rho - lower)
        for end in rows[i:]:
            if end["lam"] > onset and np.median(end["top_diag_share"]) >= 0.5:
                return float(onset), float(end["lam"])
        return None
    return None


@torch.inference_mode()
def measure_priors(adapter, length, onsets, options, *, batch_size=1, seed=26950000):
    """Share native prefixes while measuring a separate positional mean at each onset.

    Queries branch from the preceding native node, so adding an onset does not
    change another onset's trajectory. Only the clean means and vocabulary marginals
    are accumulated; the full per-position vocabulary tensor is not stored.
    """
    onsets = sorted(set(float(t) for t in onsets))
    grid = native_grid(adapter, options.prior_steps)
    if not onsets or onsets[0] < grid[0] or onsets[-1] > grid[-1]:
        raise ValueError("prior onsets must lie within the native range")
    means, marginals = {}, {}
    for offset in range(0, options.samples, batch_size):
        n = min(batch_size, options.samples - offset)
        z = adapter.native_init(adapter.noise(n, length, seed, offset), float(grid[0]))
        qi = 0
        for k, lam in enumerate(grid):
            lam = float(lam)
            p = torch.softmax(adapter.predict_logits(z, lam, None).float(), -1)
            while qi < len(onsets) and (k == len(grid) - 1 or onsets[qi] < grid[k + 1]):
                onset = onsets[qi]
                pq = p
                if onset != lam:
                    state = adapter.step(z, adapter.mean(p), lam, onset)
                    pq = torch.softmax(adapter.predict_logits(state, onset, None).float(), -1)
                mean = adapter.mean(pq).double().sum(0, keepdim=True).cpu()
                marginal = pq.double().sum((0, 1)).cpu()
                means[onset] = means.get(onset, 0) + mean
                marginals[onset] = marginals.get(onset, 0) + marginal
                qi += 1
            if qi == len(onsets):
                break
            z = adapter.step(z, adapter.mean(p), lam, float(grid[k + 1]))
    return {
        t: (
            SamplingPrior(mean=(means[t] / options.samples).float()),
            (marginals[t] / (options.samples * length)).float(),
        )
        for t in onsets
    }


def bin_composition(records, *, bins, local_window, token_sets):
    """Equal-population bins over per-sample posterior entropy, as in the paper."""
    if not records:
        raise ValueError("composition records are empty")
    keys = [k for k in records[0] if k != "entropy"]
    ordered = sorted(records, key=lambda r: r["entropy"])
    groups = np.array_split(np.arange(len(ordered)), min(bins, len(ordered)))
    points = [
        dict((k, float(np.mean([ordered[i][k] for i in g]))) for k in ["entropy"] + keys)
        for g in groups
    ]
    merged = {}
    for row in points:
        merged.setdefault(row["entropy"], []).append(row)
    knots = sorted(merged)
    result = {"W": local_window}
    for key in keys:
        result[key] = [knots, [float(np.mean([r[key] for r in merged[h]])) for h in knots]]
    names = {"bound": "bset", "head": "hset", "head10k": "hset10k", "freq": "fset"}
    for key, ids in token_sets.items():
        result[names[key]] = list(ids)
    return result


@torch.inference_mode()
def measure_composition(adapter, length, options, *, token_sets=None, batch_size=1, seed=26360000):
    token_sets = token_sets or {}
    if set(token_sets) - {"bound", "head", "head10k", "freq"}:
        raise ValueError("unknown composition token set")
    for ids in token_sets.values():
        if any(not isinstance(i, int) or i < 0 or i >= adapter.vocab_size for i in ids):
            raise ValueError("composition token IDs must be in the model vocabulary")
    ends = native_grid(adapter, options.composition_steps)[[0, -1]]
    grid = np.linspace(*ends, options.composition_steps)
    rows = []
    for offset in range(0, options.samples, batch_size):
        n = min(batch_size, options.samples - offset)
        z = adapter.native_init(adapter.noise(n, length, seed, offset), float(grid[0]))
        for k, lam in enumerate(grid):
            p = torch.softmax(adapter.predict_logits(z, float(lam), None).float(), -1)
            a = p.argmax(-1)
            columns = dict(
                entropy=-(p * p.clamp_min(1e-30).log()).sum(-1).mean(1),
                copy=comp_masses(p, a).mean(1),
                copy_local=local_copy_mass(p, a, options.local_window).mean(1),
                copy_bigram=bigram_copy_mass(p, a).mean(1),
            )
            for key, ids in token_sets.items():
                columns[key] = p[..., ids].sum(-1).mean(1)
            rows.extend({key: float(value[i]) for key, value in columns.items()} for i in range(n))
            if k + 1 < len(grid):
                z = adapter.step(z, adapter.mean(p), float(lam), float(grid[k + 1]))
    return bin_composition(
        rows, bins=options.entropy_bins, local_window=options.local_window, token_sets=token_sets
    )
