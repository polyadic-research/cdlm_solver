"""Fused LangFlow backend from the paper runtime implementation. Requires CUDA and Triton."""

import numpy as np, torch, triton, triton.language as tl
from . import _fast_compat as xr
from ._sparse import _dedup

NEG = tl.constexpr(-1.0e30)


@triton.jit
def _k1(
    L0, SK, CS, EZ, Q, HOUT, ZOUT, AOUT, V, L, T, R_, DC, SKDT: tl.constexpr, BLOCK: tl.constexpr
):
    """s = (l0 + cs*skip)/T + DC*R_*ez  (== log of the tilted tempered posterior, up to a constant);  Q <- softmax(s);  H = entropy, Z = fp64 sum, A = argmax."""
    row = tl.program_id(0).to(tl.int64)
    base = row * V
    offs = tl.arange(0, BLOCK)
    cs = tl.load(CS + row // L)
    m = tl.full([BLOCK], NEG, tl.float32)
    sm = tl.zeros([BLOCK], tl.float32)
    bv = tl.full([BLOCK], NEG, tl.float32)
    bi = tl.zeros([BLOCK], tl.int32)
    for st in range(0, V, BLOCK):
        o = st + offs
        mk = o < V
        sk = tl.load(SK + base + o, mask=mk, other=0.0)
        if SKDT == 1:
            sk = sk.to(tl.bfloat16).to(
                tl.float32
            )  # reference: skip_logits.to(logits.dtype) (bf16) before the add
        elif SKDT == 2:
            sk = sk.to(tl.float16).to(tl.float32)
        lg = tl.load(L0 + base + o, mask=mk, other=0.0).to(tl.float32) + cs * sk
        x = lg / T + DC * (R_ * tl.load(EZ + base + o, mask=mk, other=0.0))
        x = tl.where(mk, x, NEG)
        tl.store(Q + base + o, x, mask=mk)
        nm = tl.maximum(m, x)
        sm = sm * tl.exp(m - nm) + tl.where(mk, tl.exp(x - nm), 0.0)
        m = nm
        up = x > bv
        bv = tl.where(up, x, bv)
        bi = tl.where(up, o.to(tl.int32), bi)
    M = tl.max(m, 0)
    S = tl.sum(sm * tl.exp(m - M), 0)
    BM = tl.max(bv, 0)
    AI = tl.min(tl.where(bv == BM, bi, 2147483647), 0)
    hacc = tl.zeros([BLOCK], tl.float32)
    zacc = tl.zeros([BLOCK], tl.float64)
    for st in range(0, V, BLOCK):
        o = st + offs
        mk = o < V
        p2 = tl.where(mk, tl.exp(tl.load(Q + base + o, mask=mk, other=NEG) - M) / S, 0.0)
        tl.store(Q + base + o, p2, mask=mk)
        hacc += tl.where(p2 > 0.0, -p2 * tl.log(p2), 0.0)
        zacc += p2.to(tl.float64)
    tl.store(HOUT + row, tl.sum(hacc, 0))
    tl.store(ZOUT + row, tl.sum(zacc, 0))
    tl.store(AOUT + row, AI.to(tl.int64))


@triton.jit
def _k3(Q, EZ, U, SOUT, V, R_, DC, BLOCK: tl.constexpr):
    """U <- Q * exp(DC*R_*ez) (unnormalised untilt weights);  SOUT = row sum.  (softmax(log q + DC*R_*ez) = U / SOUT)"""
    row = tl.program_id(0).to(tl.int64)
    base = row * V
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for st in range(0, V, BLOCK):
        o = st + offs
        mk = o < V
        w = tl.load(Q + base + o, mask=mk, other=0.0) * tl.exp(
            DC * (R_ * tl.load(EZ + base + o, mask=mk, other=0.0))
        )
        tl.store(U + base + o, w, mask=mk)
        acc += w
    tl.store(SOUT + row, tl.sum(acc, 0))


@triton.jit
def _kmass(Q, GI, GV, M, V, K, SHARED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float64)
    for st in range(0, K, BLOCK):
        o = st + offs
        mk = o < K
        if SHARED:
            idx = tl.load(GI + o, mask=mk, other=0)
        else:
            idx = tl.load(GI + row * K + o, mask=mk, other=0)
            mk = mk & (tl.load(GV + row * K + o, mask=mk, other=0) != 0)
        acc += tl.load(Q + row * V + idx, mask=mk, other=0.0).to(tl.float64)
    tl.store(M + row, tl.sum(acc, 0))


@triton.jit
def _kscale(Q, GI, GV, F, M2, V, K, L, SHARED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float64)
    f = tl.load(F + row // L)
    for st in range(0, K, BLOCK):
        o = st + offs
        mk = o < K
        if SHARED:
            idx = tl.load(GI + o, mask=mk, other=0)
        else:
            idx = tl.load(GI + row * K + o, mask=mk, other=0)
            mk = mk & (tl.load(GV + row * K + o, mask=mk, other=0) != 0)
        v = tl.load(Q + row * V + idx, mask=mk, other=0.0) * f
        tl.store(Q + row * V + idx, v, mask=mk)
        acc += tl.where(mk, v, 0.0).to(tl.float64)
    tl.store(M2 + row, tl.sum(acc, 0))


@triton.jit
def _kbisect(LM, LN, TGT, BETA, L: tl.constexpr, ITERS: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, L)
    lm = tl.load(LM + s * L + o)
    ln = tl.load(LN + s * L + o)
    tgt = tl.load(TGT + s)
    mass = tl.sum(1.0 / (1.0 + tl.exp(-(lm - ln))), 0) / L
    z = tl.sum(tl.zeros([L], tl.float64), 0)
    lo = z
    hi = z + 200.0
    for _ in range(ITERS):
        b = (lo + hi) / 2
        mm = tl.sum(1.0 / (1.0 + tl.exp(-((lm - b) - ln))), 0) / L
        c = mm > tgt
        hi = tl.where(c, hi, b)
        lo = tl.where(c, b, lo)
    tl.store(BETA + s, tl.where(mass > tgt, hi, z))


def _interp(x, xs, ys):
    """np.interp on device: x (n,) float32 -> float64."""
    xs = torch.as_tensor(xs, dtype=torch.float64, device=x.device)
    ys = torch.as_tensor(ys, dtype=torch.float64, device=x.device)
    x = x.double()
    j = torch.searchsorted(xs, x, right=True).clamp(1, len(xs) - 1)
    x0, x1, y0, y1 = xs[j - 1], xs[j], ys[j - 1], ys[j]
    y = y0 + (y1 - y0) / (x1 - x0) * (x - x0)
    return torch.where(x <= xs[0], ys[0], torch.where(x >= xs[-1], ys[-1], y))


class Fast:
    def __init__(self, eng, task, V=50257):
        self.eng, self.task, self.V = eng, task, V
        self.comp = task["comp"]
        self.E = eng.m._get_embedding_matrix().float()
        self.W = self.comp["W"]
        self.glob = {}
        for key, sk in [("bound", "bset")] + [
            (k, "hset" + k[4:]) for k in self.comp if k.startswith("head")
        ]:
            if key in self.comp:
                self.glob[key] = torch.unique(torch.as_tensor(self.comp[sk], device="cuda")).to(
                    torch.int32
                )

    def mean(self, p):
        return torch.einsum("blv,ve->ble", p, self.E)

    def project(self, q, Z, H, n, L):
        """q (n*L, V) fp32 in place, Z (n*L,) fp64, H (n*L,) fp32 -> new Z. Same sets, order and targets as fastproj.composition_project_fast."""
        comp, V, dev = self.comp, self.V, q.device
        Hs = H.view(n, L).mean(1)
        tg = lambda key: _interp(Hs, *comp[key]).float().double()
        a = self._a.view(n, L)
        idx = torch.arange(L, device=dev)

        def apply(gi, gv, target, shared):
            nonlocal Z
            K = gi.shape[-1]
            R = n * L
            m = torch.empty(R, dtype=torch.float64, device=dev)
            _kmass[(R,)](q, gi, gv, m, V, K, SHARED=shared, BLOCK=1024)
            u = (Z - m).clamp_min(0.0)
            lm = torch.log(m).view(n, L)
            ln = torch.log(u).view(n, L)
            beta = torch.empty(n, dtype=torch.float64, device=dev)
            _kbisect[(n,)](lm, ln, target, beta, L=L, ITERS=40)
            f = torch.exp(-beta).float()
            m2 = torch.empty(R, dtype=torch.float64, device=dev)
            _kscale[(R,)](q, gi, gv, f, m2, V, K, L, SHARED=shared, BLOCK=1024)
            Z = u + m2

        if "copy" in comp:
            C = a[:, None, :].expand(n, L, L).clone()
            C[:, idx, idx] = V
            gi, gv = _dedup(C, V)
            apply(
                gi.reshape(n * L, -1).to(torch.int32).contiguous(),
                gv.reshape(n * L, -1).to(torch.int8).contiguous(),
                tg("copy"),
                False,
            )
        if "copy_local" in comp:
            W = self.W
            off = torch.tensor([d for d in range(-W, W + 1) if d != 0], device=dev)
            j = idx[:, None] + off[None, :]
            ok = (j >= 0) & (j < L)
            aj = a[:, j.clamp(0, L - 1)]
            C = torch.where(ok[None], aj, torch.full_like(aj, V))
            gi, gv = _dedup(C, V)
            apply(
                gi.reshape(n * L, -1).to(torch.int32).contiguous(),
                gv.reshape(n * L, -1).to(torch.int8).contiguous(),
                tg("copy_local"),
                False,
            )
        if "copy_bigram" in comp:
            left = torch.cat([torch.full((n, 1), -1, device=dev, dtype=a.dtype), a[:, :-1]], 1)
            E = (left[:, :, None] == left[:, None, :]) & (left[:, :, None] >= 0)
            E[:, idx, idx] = False
            C = torch.where(
                E,
                a[:, None, :].expand(n, L, L),
                torch.full((n, L, L), V, device=dev, dtype=a.dtype),
            )
            gi, gv = _dedup(C, V)
            apply(
                gi.reshape(n * L, -1).to(torch.int32).contiguous(),
                gv.reshape(n * L, -1).to(torch.int8).contiguous(),
                tg("copy_bigram"),
                False,
            )
        for key in ("bound", "head", "head10k"):
            if key in self.glob:
                apply(self.glob[key], self.glob[key], tg(key), True)
        return Z


_EB = {}


def _Ebf(E):
    if id(E) not in _EB:
        _EB[id(E)] = E.bfloat16().contiguous()
    return _EB[id(E)]


def _skdt(t):
    return {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[t.dtype]


def _net(eng, E, z, lam_k, n):
    """Backbone + skip matmul of LangFlow.forward without the final fp32 add (that add is fused into K1)."""
    import torch.nn.functional as Fn

    m = eng.m
    lab = torch.full((n,), -2.0 * lam_k, device="cuda", dtype=torch.float32)
    hint = getattr(eng, "roll_hint", None)
    if hint is not None and hint.shape[0] != n:
        hint = None
    zf = z.float()
    l0, _ = (
        m.backbone.forward_from_embed if hasattr(m.backbone, "forward_from_embed") else m.backbone
    )(zf, lab, x_self_cond=hint, output_hidden_states=False)
    assert l0.dtype in (torch.bfloat16, torch.float16, torch.float32)
    cs = (m.bias_scale * ((Fn.softplus(-lab) - lab) / 2).exp()).float().contiguous()
    import os

    if (
        os.environ.get("SKIP_BF16") == "1" and l0.dtype == torch.bfloat16
    ):  # the reference rounds the skip logits to bf16 anyway: do the GEMM in bf16 directly
        return l0.contiguous(), torch.matmul(zf.bfloat16(), _Ebf(E).t()), cs
    return l0.contiguous(), torch.matmul(zf, E.t()).contiguous(), cs


def _sample(F, eng, eps, lam, task, timing=None):
    g = xr.gains(lam, task)
    T = task["T"]
    n, L, _ = eps.shape
    V = F.V
    R = n * L
    M = len(lam)
    from .initialization import SamplingPrior

    p0 = task["prior"]
    if not isinstance(p0, SamplingPrior):
        p0 = SamplingPrior(probabilities=p0)
    s0 = xr.noise_scale(eng, float(lam[0]))
    c0 = xr.data_scale(eng, float(lam[0]))
    eps0 = s0 * eps
    z = eps0 + c0 * p0.materialize(eng.mean, eps, V)
    eng.roll_hint = None
    ez0 = (eps0.float() @ F.E.T).view(R, V).contiguous()  # (n*L, V) fp32, once per batch
    prev = None
    hist = []
    Hb = torch.empty(R, device="cuda")
    Zb = torch.empty(R, dtype=torch.float64, device="cuda")
    Ab = torch.empty(R, dtype=torch.int64, device="cuda")
    Sb = torch.empty(R, device="cuda")
    for k in range(M):
        l0, sk, cs = _net(eng, F.E, z, float(lam[k]), n)
        if k == M - 1:
            tok = (l0 + cs[:, None, None] * sk.to(l0.dtype)).argmax(-1)
            break
        r = xr.noise_scale(eng, float(lam[k])) / xr.noise_scale(eng, float(lam[0]))
        dc = -task["nv_atten"] * xr.c1(eng, float(lam[k]))
        lg = torch.empty(R, V, device="cuda")
        _k1[(R,)](
            l0.view(R, V),
            sk.view(R, V),
            cs,
            ez0,
            lg,
            Hb,
            Zb,
            Ab,
            V,
            L,
            float(T),
            float(r),
            float(dc),
            SKDT=(0 if sk.dtype == torch.bfloat16 else _skdt(l0)),
            BLOCK=4096,
        )
        del sk
        F._a = Ab
        Z = F.project(lg, Zb, Hb, n, L)
        lref = None
        if task.get("span") and prev is not None and g[k] != 0.0:
            sp = task["span"]
            jj = 0
            for t_ in range(len(hist) - 1, -1, -1):
                if float(lam[k]) - hist[t_][0] >= sp - 1e-9:
                    jj = t_
                    break
            lref, prev_sel = hist[jj]
            hn = float(lam[k + 1]) - float(lam[k])
            g[k] = (task["H"] + (hn / 2 if task.get("solver", True) else 0.0)) / (
                float(lam[k]) - lref
            )
        xp = F.mean(lg.view(n, L, V)) / Z.float().view(n, L, 1)
        if lref is not None:
            dcu = xr.c1(eng, lref) - xr.c1(eng, float(lam[k]))
            U = torch.empty_like(lg)
            _k3[(R,)](lg, ez0, U, Sb, V, float(r), float(dcu), BLOCK=4096)
            ut = F.mean(U.view(n, L, V)) / Sb.view(n, L, 1)
            del U
            q = xp + float(g[k]) * (ut - prev_sel)
            del ut
        else:
            q = xp
        eng.roll_hint = xp
        z = eng.step(z, q, float(lam[k]), float(lam[k + 1]))
        prev = xp
        hist.append((float(lam[k]), xp))
        while len(hist) > 1 and float(lam[k + 1]) - hist[1][0] >= task["span"] - 1e-9:
            hist.pop(0)
        del lg, l0
    return tok


@torch.inference_mode()
def sample_fast(adapter, noise, config, prior, num_inference_steps=16):
    """Run the fused LangFlow decoder with the supplied frozen settings."""
    from types import SimpleNamespace
    from .models import LangFlowAdapter

    if not isinstance(adapter, LangFlowAdapter) or noise.device.type != "cuda":
        raise ValueError("the fused backend requires LangFlow on CUDA")
    if (
        not config.state_only
        or not config.self_conditioning
        or config.hint != "processed"
        or config.hint_every != 1
    ):
        raise ValueError(
            "the fused backend uses state-only extrapolation and a processed rolling draft"
        )
    if (
        config.tilt_scale is not None
        or config.cutoff is not None
        or config.project_final
        or not config.composition
    ):
        raise ValueError("use the torch backend for these settings")
    if prior is None or num_inference_steps < 2:
        raise ValueError("provide a prior and at least two evaluations")
    lam = np.linspace(*config.window, num_inference_steps)
    task = dict(
        method="lead",
        H=config.lead,
        T=config.temperature,
        nv_atten=config.noise_withdrawal,
        solver=config.second_order,
        comp=config.composition,
        prior=prior,
        span=config.history_span or float(np.min(np.diff(lam))),
    )
    model = adapter.model
    if not hasattr(model, "_get_embedding_matrix"):
        model._get_embedding_matrix = lambda: adapter.embedding
    eng = SimpleNamespace(m=model, mean=adapter.mean, step=adapter.step, roll_hint=None)
    engine = Fast(eng, task, V=adapter.vocab_size)
    return _sample(engine, eng, noise, lam, task)
