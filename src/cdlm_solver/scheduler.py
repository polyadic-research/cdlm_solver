"""CDLM-Solver's stateful step interface, independent of network implementation."""

from dataclasses import dataclass
import math
import numpy as np
import torch
from .configuration import SolverConfig
from .projection import composition_project
from .initialization import SamplingPrior


@dataclass
class SolverOutput:
    prev_sample: torch.Tensor
    pred_original_sample: torch.Tensor | None
    draft: torch.Tensor | None
    tokens: torch.Tensor | None = None


def tilt(p, coefficient, evidence):
    return torch.softmax(torch.log(p.clamp_min(1e-38)) + coefficient * evidence, -1)


class CDLMScheduler:
    """set_timesteps -> initialize -> repeated step(logits, timestep, sample).

    Timesteps are increasing log(alpha/sigma). The final evaluation reads out tokens;
    it does not perform another state update. Each scheduler owns one sampling run.
    """

    def __init__(self, adapter, config: SolverConfig):
        self.adapter, self.config = adapter, config
        self.timesteps = None
        self._initialized = False

    def set_timesteps(self, num_inference_steps=None, *, timesteps=None):
        if timesteps is not None and num_inference_steps is not None:
            raise ValueError("pass num_inference_steps or timesteps, not both")
        if timesteps is None:
            if not isinstance(num_inference_steps, int) or num_inference_steps < 2:
                raise ValueError("num_inference_steps must be an integer >= 2")
            timesteps = np.linspace(*self.config.window, num_inference_steps)
        t = np.asarray(timesteps, dtype=float)
        if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("timesteps must be finite, strictly increasing log-SNR values")
        self.timesteps = t
        self._initialized = False

    def initialize(self, noise, prior=None, *, seed=0):
        if self.timesteps is None:
            raise RuntimeError("call set_timesteps before initialize")
        a = self.adapter
        if noise.ndim != 3 or noise.shape[-1] != a.state_dim:
            raise ValueError("noise must have shape [batch, length, state_dimension]")
        self._k, self._history, self.draft, self._seed = 0, [], None, seed
        self._fresh_noise, self._noise_coefficient = None, 1.0
        self._sigma0 = a.schedule.sigma(float(self.timesteps[0]))
        if prior is None:
            z = a.native_init(noise, float(self.timesteps[0]))
            self._eps0 = z.clone()
        else:
            if not isinstance(prior, SamplingPrior):
                prior = SamplingPrior(probabilities=prior)
            initial_mean = prior.materialize(a.mean, noise, a.vocab_size)
            self._eps0 = self._sigma0 * noise
            z = self._eps0 + a.schedule.alpha(float(self.timesteps[0])) * initial_mean
        self._initialized = True
        self._shape = z.shape
        return z

    @torch.inference_mode()
    def step(self, model_output, timestep, sample):
        if not self._initialized:
            raise RuntimeError("initialize the scheduler before stepping")
        k, ts, a, c = self._k, self.timesteps, self.adapter, self.config
        if k >= len(ts) or not math.isclose(float(timestep), float(ts[k]), abs_tol=1e-8):
            raise ValueError("step must be called once at each timestep, in order")
        if sample.shape != self._shape or model_output.shape != (*sample.shape[:2], a.vocab_size):
            raise ValueError("model_output must have shape [batch, length, vocabulary]")
        lam = float(ts[k])
        logits = model_output.float()
        p = torch.log_softmax(logits / c.temperature, -1).exp()
        if k == len(ts) - 1:
            if c.project_final and c.composition is not None:
                tokens = composition_project(p, c.composition, lam).argmax(-1)
            else:
                tokens = logits.argmax(-1)
            self._k += 1
            return SolverOutput(sample, None, self.draft, tokens)

        cut = c.cutoff is not None and lam > c.cutoff - 1e-9
        noise_ratio = a.schedule.sigma(lam) / self._sigma0
        noise_part = noise_ratio * self._eps0
        if self._fresh_noise is not None:
            noise_part = self._noise_coefficient * self._eps0 + self._fresh_noise
        evidence = a.dot_tokens(noise_part)
        scale = 1.0 if c.tilt_scale is None else float(np.interp(lam, *c.tilt_scale))
        if c.noise_withdrawal and not (cut and c.tail_noise == "off"):
            p = tilt(p, -c.noise_withdrawal * scale * a.c1(lam), evidence)
        withdrawn = p
        if c.composition is not None:
            p = composition_project(p, c.composition, lam)
        prediction = a.mean(p)
        if c.self_conditioning and k % c.hint_every == 0:
            draft_p = p
            if c.hint == "raw":
                draft_p = torch.softmax(logits, -1)
            elif c.hint == "temperature":
                draft_p = torch.softmax(logits / c.temperature, -1)
            elif c.hint == "withdrawn":
                draft_p = withdrawn
            elif c.hint == "hard":
                draft_p = torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype)
            self.draft = a.draft(draft_p)

        next_lam = float(ts[k + 1])
        target = prediction
        if self._history and not cut:
            ref_lam, ref_prediction = self._history[-1]
            if c.history_span is not None:
                ref_lam, ref_prediction = self._history[0]
                for item in reversed(self._history):
                    if lam - item[0] >= c.history_span - 1e-9:
                        ref_lam, ref_prediction = item
                        break
            gain = (c.lead + ((next_lam - lam) / 2 if c.second_order else 0)) / (lam - ref_lam)
            corrected = prediction
            if c.state_only and gain != 0:
                corrected = a.mean(tilt(p, scale * (a.c1(ref_lam) - a.c1(lam)), evidence))
            target = prediction + gain * (corrected - ref_prediction)

        if cut and c.tail_sampler == "ddpm":
            if a.schedule.kind != "vp":
                raise ValueError("ancestral tails use the VP schedule")
            at, an = a.schedule.alpha(lam), a.schedule.alpha(next_lam)
            weight = -math.expm1(-2 * (next_lam - lam))
            sd = math.sqrt(max(weight * (1 - an**2), 0.0)) * c.tail_eta
            generator = torch.Generator(device=sample.device).manual_seed(self._seed * 7 + 1000 + k)
            rn = torch.randn(
                sample.shape, device=sample.device, dtype=torch.float64, generator=generator
            )
            f = (1 - weight) * an / at
            updated = (f * sample.double() + weight * an * target.double() + sd * rn).float()
            if c.tail_noise == "track":
                if self._fresh_noise is None:
                    self._noise_coefficient = noise_ratio
                    self._fresh_noise = torch.zeros_like(sample)
                self._noise_coefficient *= f
                self._fresh_noise = (f * self._fresh_noise.double() + sd * rn).float()
        else:
            updated = a.step(sample, target, lam, next_lam)
        self._history.append((lam, prediction))
        if c.history_span is None:
            self._history = self._history[-1:]
        else:
            while (
                len(self._history) > 1 and next_lam - self._history[1][0] >= c.history_span - 1e-9
            ):
                self._history.pop(0)
        self._k += 1
        return SolverOutput(updated, prediction, self.draft)


class CDLMSolver:
    """High-level sampling with the same adapter and settings as CDLMScheduler."""

    def __init__(self, adapter, config, prior=None):
        self.adapter, self.config, self.prior = adapter, config, prior

    @torch.inference_mode()
    def sample(self, noise, num_inference_steps=16, *, timesteps=None, seed=0, callback=None):
        scheduler = CDLMScheduler(self.adapter, self.config)
        scheduler.set_timesteps(
            None if timesteps is not None else num_inference_steps, timesteps=timesteps
        )
        z = scheduler.initialize(noise, self.prior, seed=seed)
        result = None
        for k, lam in enumerate(scheduler.timesteps):
            logits = self.adapter.predict_logits(z, float(lam), scheduler.draft)
            result = scheduler.step(logits, lam, z)
            z = result.prev_sample
            if callback is not None:
                callback(k, float(lam), result)
        return result.tokens
