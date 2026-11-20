"""Estimate a prior and repetition targets from a model's native predictions."""

import numpy as np
import torch
from .projection import comp_masses, local_copy_mass, bigram_copy_mass


@torch.inference_mode()
def estimate_prior(adapter, length, log_snr, *, num_samples=64, batch_size=16, seed=97531):
    total = torch.zeros(adapter.vocab_size, device=adapter.device)
    for offset in range(0, num_samples, batch_size):
        n = min(batch_size, num_samples - offset)
        noise = adapter.noise(n, length, seed, offset)
        z = adapter.native_init(noise, log_snr)
        logits = adapter.predict_logits(z, log_snr, None)
        total += torch.softmax(logits.float(), -1).mean((0, 1)) * n
    return total / num_samples


@torch.inference_mode()
def calibrate_composition(
    adapter, noise, timesteps, *, local_window=16, self_conditioning=True, token_sets=None
):
    """Record native composition at each entropy level, then sort the interpolation knots.

    token_sets can contain bound, head, head10k, or freq, mapped to tokenizer IDs.
    Each sample remains independent; only the target curves are averaged.
    """
    token_sets = token_sets or {}
    names = {"bound": "bset", "head": "hset", "head10k": "hset10k", "freq": "fset"}
    if set(token_sets) - set(names):
        raise ValueError("supported token sets: bound, head, head10k, freq")
    z = adapter.native_init(noise, float(timesteps[0]))
    draft, records = None, []
    for k, lam in enumerate(timesteps):
        p = torch.softmax(adapter.predict_logits(z, float(lam), draft).float(), -1)
        a = p.argmax(-1)
        row = dict(
            entropy=float(-(p * p.clamp_min(1e-38).log()).sum(-1).mean()),
            copy=float(comp_masses(p, a).mean()),
            copy_local=float(local_copy_mass(p, a, local_window).mean()),
            copy_bigram=float(bigram_copy_mass(p, a).mean()),
        )
        for key, ids in token_sets.items():
            row[key] = float(p[..., ids].sum(-1).mean())
        records.append(row)
        if k < len(timesteps) - 1:
            if self_conditioning:
                draft = adapter.draft(p)
            z = adapter.step(z, adapter.mean(p), float(lam), float(timesteps[k + 1]))
    # Average repeated entropy knots to keep interpolation well defined.
    groups = {}
    for row in records:
        groups.setdefault(row["entropy"], []).append(row)
    knots = sorted(groups)
    result = {"W": local_window}
    for key in records[0]:
        if key != "entropy":
            result[key] = [knots, [float(np.mean([r[key] for r in groups[h]])) for h in knots]]
    for key, ids in token_sets.items():
        result[names[key]] = list(ids)
    return result
