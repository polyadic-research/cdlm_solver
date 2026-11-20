from types import SimpleNamespace
import numpy as np
import pytest
import torch
from cdlm_solver import (
    CDLMSolver,
    CDLMScheduler,
    TokenEmbeddingAdapter,
    NoiseSchedule,
    SolverConfig,
    SamplingPrior,
)
from cdlm_solver.projection import log_project, local_present, bigram_present
from cdlm_solver.evaluation import text_metrics, aggregate
from cdlm_solver.presets import load_preset
from reference_sampler import inscribe

torch.set_num_threads(1)


def fixture():
    gen = torch.Generator().manual_seed(81)
    e = torch.randn(11, 4, generator=gen) * 0.15
    w = torch.randn(4, 11, generator=gen) * 0.2
    calls = []

    def predict(z, lam, hint):
        calls.append((z.clone(), None if hint is None else hint.clone()))
        return z @ w + 0.2 * z.roll(1, 1) @ w + (0 if hint is None else 0.1 * hint @ w) + lam * 0.03

    a = TokenEmbeddingAdapter(predict, e)
    return a, calls


@pytest.mark.parametrize(
    "steps,span,tail", [(8, None, False), (16, 0.15, False), (32, 0.15, False), (16, 0.15, True)]
)
def test_reference_trajectory(steps, span, tail):
    a, calls = fixture()
    noise = a.noise(2, 9, 7)
    prior = torch.softmax(torch.arange(11).float() * 0.01, 0)
    comp = {
        "W": 2,
        "copy": [[-2, 4], [0.25, 0.4]],
        "copy_local": [[-2, 4], [0.2, 0.3]],
        "copy_bigram": [[-2, 4], [0.1, 0.2]],
        "bound": [[-2, 4], [0.1, 0.2]],
        "bset": [0, 1],
    }
    c = SolverConfig(
        window=(-1, 0.8),
        lead=0.5,
        temperature=0.7,
        noise_withdrawal=0.8,
        self_conditioning=True,
        composition=comp,
        history_span=span,
        cutoff=0.2 if tail else None,
        tail_sampler="ddpm" if tail else "ddim",
        tail_eta=0.5,
    )
    ts = np.linspace(*c.window, steps)
    actual = CDLMSolver(a, c, prior).sample(noise, steps, seed=42)
    actual_calls = calls.copy()
    calls.clear()
    eng = SimpleNamespace(
        logits=a.predict_logits,
        mean=a.mean,
        ez=a.dot_tokens,
        hint_of=a.draft,
        c1=a.c1,
        c1_exact=a.c1,
        step=a.step,
    )
    task = dict(
        H=0.5,
        T=0.7,
        nv_atten=0.8,
        comp=comp,
        span=span,
        seed=42,
        cutoff=c.cutoff,
        tail_sampler=c.tail_sampler,
        tail_eta=0.5,
    )
    expected = inscribe(eng, noise, ts, task, prior)
    assert len(calls) == steps
    torch.testing.assert_close(actual, expected)
    for (za, ha), (ze, he) in zip(actual_calls, calls):
        torch.testing.assert_close(za, ze, atol=3e-6, rtol=3e-5)
        if ha is not None:
            torch.testing.assert_close(ha, he, atol=3e-6, rtol=3e-5)


def test_step_interface_and_restart():
    a, calls = fixture()
    c = SolverConfig(window=(-2, 0), self_conditioning=True)
    noise = a.noise(1, 7)
    expected = CDLMSolver(a, c).sample(noise, 8)
    s = CDLMScheduler(a, c)
    for _ in range(2):
        s.set_timesteps(8)
        z = s.initialize(noise)
        for t in s.timesteps:
            out = s.step(a.predict_logits(z, float(t), s.draft), t, z)
            z = out.prev_sample
        torch.testing.assert_close(out.tokens, expected)
    with pytest.raises(ValueError):
        s.step(torch.zeros(1, 7, 11), 0, z)


def test_projection_constraint_and_inactive_identity():
    p = torch.tensor([[[0.99, 0.005, 0.005], [0.9, 0.05, 0.05]]])
    mask = torch.tensor([[[True, False, False], [True, False, False]]])
    target = torch.tensor([0.3])
    q = log_project(p.log(), mask, target).exp()
    torch.testing.assert_close(q[..., 0].mean(1), target, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(q.sum(-1), torch.ones(1, 2))
    torch.testing.assert_close(log_project(p.log(), mask, torch.tensor([1.0])), p.log())


def test_copy_masks_exclude_same_position():
    a = torch.tensor([[1, 2, 1, 3]])
    local = local_present(a, 5, 1)
    assert not local[0, 1, 2] and local[0, 1, 1]
    b = bigram_present(torch.tensor([[1, 2, 1, 2]]), 4)
    assert b[0, 1, 2] and b[0, 3, 2] and not b[0, 0].any()


def test_seed_independent_of_batch():
    a, _ = fixture()
    torch.testing.assert_close(
        a.noise(3, 8, 29), torch.cat([a.noise(1, 8, 29, i) for i in range(3)])
    )


def test_metrics_and_weighted_ppl():
    assert text_metrics([1, 1, 1]) == {"entropy": -0.0, "rep4": 0.0}
    assert text_metrics([1] * 8)["rep4"] == 0.8
    rows = [dict(nll=2.0, ntok=1, entropy=1, rep4=0), dict(nll=6.0, ntok=3, entropy=3, rep4=0.2)]
    assert aggregate(rows)["gen_ppl"] == pytest.approx(np.exp(2))


@pytest.mark.parametrize("kind", ["vp", "linear"])
def test_schedule_preserves_forward_path(kind):
    s = NoiseSchedule(kind)
    x = torch.randn(2, 3, 4)
    eps = torch.randn_like(x)
    z = s.alpha(-1) * x + s.sigma(-1) * eps
    torch.testing.assert_close(s.step(z, x, -1, 0.4), s.alpha(0.4) * x + s.sigma(0.4) * eps)


def test_all_packaged_presets():
    for model in ["lf_owt", "lf_lm1b", "flm_owt", "flm_lm1b", "internal_a", "internal_b"]:
        for n in [8, 16, 32] if not model.startswith("internal") else [16, 32]:
            cfg, prior, t = load_preset(model, n)
            assert cfg.composition
            assert prior is not None
            value = prior.probabilities if prior.mean is None else prior.mean
            assert torch.isfinite(value).all()
            if prior.probabilities is not None:
                torch.testing.assert_close(value.sum(-1), torch.ones(value.shape[:-1]))
            if t is not None:
                assert len(t) == n


def test_invalid_settings():
    with pytest.raises(ValueError):
        SolverConfig(window=(1, -1))
    with pytest.raises(ValueError):
        SolverConfig(window=(-1, 1), temperature=0)
    a, _ = fixture()
    s = CDLMScheduler(a, SolverConfig(window=(-1, 1)))
    with pytest.raises(ValueError):
        s.set_timesteps(timesteps=[0, 0])
    s.set_timesteps(8)
    with pytest.raises(ValueError):
        s.initialize(a.noise(1, 4), torch.zeros(11))


@pytest.mark.parametrize("shape", [(11,), (9, 11), (1, 9, 11)])
def test_prior_position_information_and_roundtrip(shape, tmp_path):
    a, _ = fixture()
    noise = a.noise(2, 9, 14)
    p = torch.softmax(torch.randn(shape), -1)
    prior = SamplingPrior(probabilities=p)
    mean = a.mean(p.expand(2, 9, 11))
    cached = SamplingPrior(mean=mean[:1])
    cached.save(tmp_path / "prior.npz")
    loaded = SamplingPrior.load(tmp_path / "prior.npz")
    sched = CDLMScheduler(a, SolverConfig(window=(-2, 0)))
    sched.set_timesteps(8)
    expected = a.schedule.sigma(-2) * noise + a.schedule.alpha(-2) * mean
    torch.testing.assert_close(sched.initialize(noise, prior), expected)
    torch.testing.assert_close(sched.initialize(noise, loaded), expected)
    if len(shape) > 1:
        with pytest.raises(ValueError, match="length"):
            sched.initialize(a.noise(1, 7), prior)
