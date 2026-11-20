"""Frozen research implementation used only for CPU regression checks."""

import math
import numpy as np, torch


def alpha(lam):
    return math.sqrt(1 / (1 + math.exp(-2 * lam)))


def sigma(lam):
    return math.sqrt(1 / (1 + math.exp(2 * lam)))


def local_present(a, V, W):
    """present[b, i, v]: some j != i with |i - j| <= W has argmax a_j = v."""
    n, L = a.shape
    idx = torch.arange(L, device=a.device)
    off = torch.tensor([o for o in range(-W, W + 1) if o != 0], device=a.device)
    j = idx[:, None] + off[None, :]  # [L, 2W]
    ok = (j >= 0) & (j < L)
    src = torch.where(
        ok[None], a[:, j.clamp(0, L - 1)], torch.full_like(a[:, j.clamp(0, L - 1)], V)
    )  # out of range -> dummy column V
    m = torch.zeros(n, L, V + 1, device=a.device, dtype=torch.bool).scatter_(-1, src, True)
    return m[..., :V]


def bigram_present(a, V):
    n, L = a.shape
    left = torch.cat([torch.full((n, 1), -1, device=a.device, dtype=a.dtype), a[:, :-1]], 1)
    E = (left[:, :, None] == left[:, None, :]) & (left[:, :, None] >= 0)
    E &= ~torch.eye(L, dtype=torch.bool, device=a.device)[None]
    b, i, j = E.nonzero(as_tuple=True)
    present = torch.zeros(n, L, V, device=a.device, dtype=torch.bool)
    present[b, i, a[b, j]] = True
    return present


def global_present(a, V):
    n, L = a.shape
    cnt = torch.zeros(n, V, device=a.device).scatter_add_(
        1, a, torch.ones_like(a, dtype=torch.float)
    )
    present = (cnt > 0)[:, None, :].expand(n, L, V).clone()
    own_unique = cnt.gather(1, a) == 1
    present.scatter_(-1, a[..., None], ~own_unique[..., None])
    return present


def log_project(logp, mask, target, iters=40, bmax=200.0):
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


def set_mask(ids, V, device):
    m = torch.zeros(V, dtype=torch.bool, device=device)
    m[torch.as_tensor(ids, device=device)] = True
    return m


def composition_project(p, comp):
    logp = torch.log(p.clamp_min(1e-38))
    n, L, V = p.shape
    Hc = (-(p * logp).sum(-1)).mean(1).cpu().numpy()
    tg = lambda key: torch.tensor(np.interp(Hc, *comp[key]), device=p.device, dtype=logp.dtype)
    if "copy" in comp:
        logp = log_project(logp, global_present(p.argmax(-1), V), tg("copy"))
    if "copy_local" in comp:
        logp = log_project(logp, local_present(p.argmax(-1), V, comp["W"]), tg("copy_local"))
    if "copy_bigram" in comp:
        logp = log_project(logp, bigram_present(p.argmax(-1), V), tg("copy_bigram"))
    for key, sk in [("bound", "bset"), ("head", "hset"), ("head10k", "hset10k")]:
        if key in comp:
            if "_m_" + sk not in comp:
                comp["_m_" + sk] = set_mask(comp[sk], V, p.device)
            logp = log_project(logp, comp["_m_" + sk][None, None, :].expand(n, L, V), tg(key))
    return logp.exp()


def tilt(p, dc, ez):
    return torch.softmax(torch.log(p.clamp_min(1e-38)) + dc * ez, -1)


def gains(lam, task):
    g = np.zeros(len(lam))
    for k in range(1, len(lam) - 1):
        hn = lam[k + 1] - lam[k]
        hp = lam[k] - lam[k - 1]
        g[k] = (task["H"] + (hn / 2 if task.get("solver", True) else 0.0)) / hp
    return g


@torch.inference_mode()
def inscribe(eng, eps, lam, task, prior=None, trace=None):
    """task keys: H, T, nv_atten, comp (or None), span, sc ('roll'|'off'), extrap (bool), untilt ('noise'), c1 ('model'|'exact')."""
    lam = [float(x) for x in lam]
    K = len(lam)
    g = gains(lam, task)
    T = task.get("T", 1.0)
    c1 = eng.c1 if task.get("c1", "model") == "model" else eng.c1_exact
    s0 = sigma(lam[0])
    c0 = alpha(lam[0])
    if prior is not None:  # start inside the window: noise part + data part at the prior mean
        z = s0 * eps + c0 * eng.mean(prior.expand(eps.shape[0], eps.shape[1], -1))
        eps0 = s0 * eps
    else:  # native convention: pure noise at the first label
        z = eps.clone()
        eps0 = eps
    ez0 = eng.ez(eps0)  # <eps0 part, e_v>: noise part is sigma_k/sigma_0 * eps0 on DDIM paths
    hint = None
    prev = None
    hist = []
    sc = task.get("sc", "roll")
    R = None
    nsc = 1.0
    for k in range(K):
        lg = eng.logits(z, lam[k], hint if sc == "roll" else None)
        if k == K - 1:
            if (
                task.get("comp_final") and task.get("comp") is not None
            ):  # readout of the composition-projected final posterior
                return composition_project(torch.softmax(lg / T, -1), task["comp"]).argmax(-1).cpu()
            return lg.argmax(-1).cpu()
        p = torch.softmax(lg / T, -1)
        cutk = task.get("cutoff") is not None and lam[k] > task["cutoff"] - 1e-9
        if R is not None:
            ezk = nsc * ez0 + eng.ez(
                R
            )  # tail_nv 'track': noise part = nsc * eps0 + fresh ancestral noise R
        else:
            ezk = (sigma(lam[k]) / s0) * ez0
        if task.get("nv_atten") and not (cutk and task.get("tail_nv") == "off"):
            p = tilt(p, -task["nv_atten"] * c1(lam[k]), ezk)
        if task.get("comp") is not None:
            p = composition_project(p, task["comp"])
        if trace is not None:
            lp = torch.log(p.clamp_min(1e-38))
            trace.append(
                dict(
                    lam=lam[k],
                    H=float((-(p * lp).sum(-1)).mean()),
                    pmax=float(p.max(-1).values.mean()),
                )
            )
        xp = eng.mean(p)
        if sc == "roll" and k % task.get("hint_every", 1) == 0:
            hint = eng.hint_of(p)  # refresh the draft every hint_every nodes
        q = xp
        cut = (
            task.get("cutoff") is not None and lam[k] > task["cutoff"] - 1e-9
        )  # past the collective band: plain DDIM, no lead
        if task.get("extrap", True) and prev is not None and g[k] != 0.0 and not cut:
            lref, xref = prev
            if task.get("span"):
                for t_ in range(len(hist) - 1, -1, -1):
                    if lam[k] - hist[t_][0] >= task["span"] - 1e-9:
                        lref, xref = hist[t_]
                        break
                else:
                    lref, xref = hist[0]
                gk = (task["H"] + (lam[k + 1] - lam[k]) / 2) / (lam[k] - lref)
            else:
                gk = g[k]
            ut = (
                eng.mean(tilt(p, c1(lref) - c1(lam[k]), ezk))
                if task.get("untilt", "noise") == "noise"
                else xp
            )
            q = xp + gk * (ut - xref)
        if (
            cut and task.get("tail_sampler") == "ddpm"
        ):  # local decisions by ancestral sampling past the band
            gt, gs = -2.0 * lam[k], -2.0 * lam[k + 1]
            at, as_ = alpha(lam[k]), alpha(lam[k + 1])
            c = -math.expm1(gs - gt)
            sd = math.sqrt(max(c * (1 - as_**2), 0.0)) * task.get("tail_eta", 1.0)
            gen = torch.Generator(device="cpu").manual_seed(int(task.get("seed", 0)) * 7 + 1000 + k)
            rn = torch.randn(z.shape, device="cpu", dtype=torch.float64, generator=gen)
            z = ((1 - c) * (as_ / at) * z.double() + c * as_ * q.double() + sd * rn).float()
            if task.get("tail_nv") == "track":
                if R is None:
                    nsc = sigma(lam[k]) / s0
                    R = torch.zeros_like(z)
                f_ = (1 - c) * (as_ / at)
                nsc *= f_
                R = (f_ * R.double() + sd * rn).float()
        else:
            z = eng.step(z, q, lam[k], lam[k + 1])
        prev = (lam[k], xp)
        if task.get("span"):
            hist.append((lam[k], xp))
            while len(hist) > 1 and lam[k + 1] - hist[1][0] >= task["span"] - 1e-9:
                hist.pop(0)
