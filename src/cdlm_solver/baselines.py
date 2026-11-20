"""Native sampling and the few-step update rules used in the paper comparisons."""

import math
import torch


@torch.inference_mode()
def sample_baseline(
    adapter,
    noise,
    timesteps,
    method="native",
    *,
    temperature=1.0,
    self_conditioning=True,
    eta=1.0,
    weight=1.0,
    decay=0.9,
    t0=0.4,
    momentum_alpha=1.0,
    momentum_beta=0.9,
):
    methods = {"native", "dpm2m", "dpm3m", "laddim", "higs", "mg", "clamp"}
    if method not in methods:
        raise ValueError(f"choose one of {sorted(methods)}")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if method == "mg" and adapter.schedule.kind != "linear":
        raise ValueError("momentum guidance uses the linear flow schedule")
    lam = [float(t) for t in timesteps]
    z = adapter.native_init(noise, lam[0])
    draft, history, ema, momentum = None, [], None, None
    for k, current in enumerate(lam):
        logits = adapter.predict_logits(z, current, draft)
        if k == len(lam) - 1:
            return logits.argmax(-1)
        p = torch.softmax(logits.float() / temperature, -1)
        x = adapter.mean(p)
        if self_conditioning:
            draft = adapter.draft(p)
        h = lam[k + 1] - current
        q = x
        if method in ("dpm2m", "dpm3m") and history:
            if method == "dpm2m" or len(history) == 1:
                q = x + h / (2 * (current - lam[k - 1])) * (x - history[-1])
            else:
                r0, r1 = (current - lam[k - 1]) / h, (lam[k - 1] - lam[k - 2]) / h
                d10, d11 = (x - history[-1]) / r0, (history[-1] - history[-2]) / r1
                d1 = d10 + r0 / (r0 + r1) * (d10 - d11)
                d2 = (d10 - d11) / (r0 + r1)
                e = math.exp(-h)
                q = (
                    x
                    + ((e - 1) / h + 1) / (1 - e) * d1
                    - ((e - 1 + h) / (h * h) - 0.5) / (1 - e) * d2
                )
        elif method == "laddim" and history:
            q = x + eta / (-math.expm1(-h)) * (x - history[-1])
        elif method == "higs":
            t = 1 / (1 + math.exp(current))
            omega = 0 if t <= t0 else math.sqrt((t - t0) / (1 - t0))
            if ema is None and history:
                ema = history[-1].clone()
            if ema is not None:
                q = x + weight * omega * (x - ema)
            if history:
                ema = decay * ema + (1 - decay) * x
        elif method == "mg":
            t = adapter.schedule.alpha(current)
            velocity = (x - z) / (1 - t + 1e-5)
            if momentum is None:
                momentum = velocity.clone()
            q = x + momentum_alpha * (1 - t) * (velocity - momentum)
            momentum = (1 - momentum_beta) * velocity + momentum_beta * momentum
        elif method == "clamp":
            q = adapter.mean(torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype))
        history.append(x)
        history = history[-2:]
        z = adapter.step(z, q, current, lam[k + 1])
