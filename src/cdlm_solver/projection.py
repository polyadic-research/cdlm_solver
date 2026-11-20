"""Composition constraints fitted to native posterior statistics."""

import numpy as np
import torch


def comp_masses(p, a):
    """Per position: copy mass (posterior on tokens that are the current argmax at some OTHER position of the same sample)."""
    n, L, V = p.shape
    cnt = torch.zeros(n, V, device=p.device).scatter_add_(
        1, a, torch.ones_like(a, dtype=torch.float)
    )
    w = 1.0 / cnt.gather(1, a)  # dedup weight per position j
    psel = p.gather(-1, a[:, None, :].expand(n, L, L))  # p_i(a_j)
    m = (psel * w[:, None, :]).sum(-1)  # sum over distinct tokens present
    own_unique = (cnt.gather(1, a) == 1).float()
    return m - own_unique * p.gather(-1, a[..., None])[..., 0]


def local_present(a, V, W):
    """present[b, i, v] = some position j != i with |i - j| <= W has argmax a_j = v."""
    n, L = a.shape
    oh = torch.zeros(n, L + 1, V, device=a.device, dtype=torch.float16)
    oh[:, 1:].scatter_(-1, a[..., None], 1.0)
    cs = oh.cumsum(1, dtype=torch.float32)  # prefix counts, cs[:, k] = sum_{j<k}
    idx = torch.arange(L, device=a.device)
    hi = (idx + W + 1).clamp(max=L)
    lo = (idx - W).clamp(min=0)
    cnt = cs[:, hi] - cs[:, lo]  # counts in [i-W, i+W]
    cnt.scatter_add_(
        -1, a[..., None], -torch.ones_like(a[..., None], dtype=cnt.dtype)
    )  # remove own position
    return cnt > 0.5


def local_copy_mass(p, a, W):
    return (p * local_present(a, p.shape[-1], W)).sum(-1)


def bigram_present(a, V):
    """present[b, i, v] = the bigram (a_{i-1}, v) occurs at some other place j != i in the sample (phrase continuation copy)."""
    n, L = a.shape
    left = torch.cat(
        [torch.full((n, 1), -1, device=a.device, dtype=a.dtype), a[:, :-1]], 1
    )  # a_{i-1}; -1 at i = 0
    E = (left[:, :, None] == left[:, None, :]) & (left[:, :, None] >= 0)
    E &= ~torch.eye(L, dtype=torch.bool, device=a.device)[None]
    b, i, j = E.nonzero(as_tuple=True)
    present = torch.zeros(n, L, V, device=a.device, dtype=torch.bool)
    present[b, i, a[b, j]] = True
    return present


def bigram_copy_mass(p, a):
    return (p * bigram_present(a, p.shape[-1])).sum(-1)


def log_project(logp, mask, target, iters=40, bmax=200.0):
    """Exact I-projection in log space: per sample the smallest beta >= 0 with mean_i P'(mask) <= target, where
    P' ∝ exp(logp - beta * mask).  Works even when nearly all mass is on the masked set."""
    neg = torch.finfo(logp.dtype).min
    lm = torch.logsumexp(torch.where(mask, logp, torch.full_like(logp, neg)), -1)
    ln = torch.logsumexp(torch.where(mask, torch.full_like(logp, neg), logp), -1)
    mass = torch.sigmoid(lm - ln).mean(1)
    need = mass > target
    if not bool(need.any()):
        return logp
    lo = torch.zeros_like(target)
    hi = torch.full_like(target, bmax)
    for _ in range(iters):
        b = (lo + hi) / 2
        mm = torch.sigmoid(lm - b[:, None] - ln).mean(1)
        hi = torch.where(mm > target, hi, b)
        lo = torch.where(mm > target, b, lo)
    beta = torch.where(need, hi, torch.zeros_like(hi))
    return torch.log_softmax(logp - beta[:, None, None] * mask.to(logp.dtype), -1)


def composition_project(p, comp, lam_k=None):
    """Project each sample's posterior so its copy mass / frequent-set mass does not exceed the native record at the same
    mean posterior entropy (the decision progress).  comp = {'copy': [[H],[m]], 'freq': [[H],[m]], 'fset': [ids]}."""
    logp = torch.log(p.clamp_min(1e-38))
    n, L, V = p.shape
    H = (-(p * logp).sum(-1)).mean(1)
    if comp.get("index") == "batch":  # decision progress of the population, not self-reported
        H = H.mean().expand_as(H)
    Hc = H.cpu().numpy()
    if comp.get("index") == "lam":  # decision progress = noise level (commitment cannot rewrite it)

        def tg(key):
            return torch.full(
                (n,),
                float(np.interp(lam_k, *comp["lam_" + key])),
                device=p.device,
                dtype=logp.dtype,
            )
    else:

        def tg(key):
            return torch.tensor(np.interp(Hc, *comp[key]), device=p.device, dtype=logp.dtype)

    if "copy" in comp:
        a = p.argmax(-1)
        cnt = torch.zeros(n, V, device=p.device).scatter_add_(
            1, a, torch.ones_like(a, dtype=torch.float)
        )
        present = (
            (cnt > 0)[:, None, :].expand(n, L, V).clone()
        )  # token is the argmax somewhere in the sample
        own_unique = cnt.gather(1, a) == 1  # ... but only at position i itself
        present.scatter_(-1, a[..., None], ~own_unique[..., None])
        logp = log_project(logp, present, tg("copy"))
    if "copy_local" in comp:  # local copy: tokens argmax within +-W positions
        a = p.argmax(-1)
        logp = log_project(logp, local_present(a, V, comp["W"]), tg("copy_local"))
    if "copy_bigram" in comp:  # phrase continuation copies
        a = p.argmax(-1)
        logp = log_project(logp, bigram_present(a, V), tg("copy_bigram"))
    if "freq" in comp:
        fs = torch.as_tensor(comp["fset"], device=p.device)
        mask = torch.zeros(V, dtype=torch.bool, device=p.device)
        mask[fs] = True
        logp = log_project(logp, mask[None, None, :].expand(n, L, V), tg("freq"))
    sets = [("bound", "bset")] + [(k, "hset" + k[4:]) for k in comp if k.startswith("head")]
    for key, sk in sets:  # sentence-boundary mass (. ? !); head mass at rank cut(s) of the prior
        if key in comp:
            mask = torch.zeros(V, dtype=torch.bool, device=p.device)
            mask[torch.as_tensor(comp[sk], device=p.device)] = True
            logp = log_project(logp, mask[None, None, :].expand(n, L, V), tg(key))
    return logp.exp()
