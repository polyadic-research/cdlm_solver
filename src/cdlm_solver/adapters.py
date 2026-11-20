"""Model adapters: logits, token embeddings, forward-noise schedule, and draft map."""

from dataclasses import dataclass
from contextlib import nullcontext
import math
from typing import Callable
import torch


@dataclass(frozen=True)
class NoiseSchedule:
    """Gaussian forward process z = alpha(lambda) x + sigma(lambda) epsilon."""

    kind: str = "vp"

    def __post_init__(self):
        if self.kind not in ("vp", "linear"):
            raise ValueError("kind must be vp or linear")

    def alpha(self, lam):
        if self.kind == "linear":
            return 1.0 / (1.0 + math.exp(-lam))
        return math.sqrt(1.0 / (1.0 + math.exp(-2.0 * lam)))

    def sigma(self, lam):
        if self.kind == "linear":
            return 1.0 - self.alpha(lam)
        return math.sqrt(1.0 / (1.0 + math.exp(2.0 * lam)))

    def c1(self, lam):
        return self.alpha(lam) / self.sigma(lam) ** 2

    def step(self, sample, prediction, lam, next_lam):
        if self.kind == "linear":
            t, tn = self.alpha(lam), self.alpha(next_lam)
            return sample + (tn - t) * (prediction - sample) / (1.0 - t)
        # Match the VP reference's coefficient arithmetic.
        q = prediction.double()
        return (
            self.alpha(next_lam) * q
            + self.sigma(next_lam) * (sample.double() - self.alpha(lam) * q) / self.sigma(lam)
        ).to(sample.dtype)


class TokenEmbeddingAdapter:
    """Wrap one model call as predict_logits(sample, log_snr, draft).

    embedding is the clean token table [vocabulary, state_dimension], including
    its trained scale. For one-hot/simplex states, pass embedding=None and vocab_size.
    Optional callbacks preserve a model's own draft map, step, and logit calibration.
    """

    def __init__(
        self,
        predict_logits: Callable,
        embedding=None,
        *,
        vocab_size=None,
        schedule=None,
        draft_fn=None,
        c1_fn=None,
        step_fn=None,
        mean_fn=None,
        native_timesteps=None,
        native_init=None,
        calibration_context=None,
        device=None,
    ):
        self.predict_logits = predict_logits
        self.embedding = embedding.detach().float() if embedding is not None else None
        if embedding is None:
            if not isinstance(vocab_size, int) or vocab_size < 2:
                raise ValueError("simplex adapters require vocab_size >= 2")
            self.vocab_size = self.state_dim = vocab_size
        else:
            if embedding.ndim != 2:
                raise ValueError("embedding must have shape [vocabulary, state_dimension]")
            self.vocab_size, self.state_dim = embedding.shape
        self.device = torch.device(device or (embedding.device if embedding is not None else "cpu"))
        if self.embedding is not None:
            self.embedding = self.embedding.to(self.device)
        self.schedule = schedule or NoiseSchedule()
        self._draft_fn, self._c1_fn, self._step_fn = draft_fn, c1_fn, step_fn
        self._mean_fn = mean_fn
        self.native_timesteps = native_timesteps
        self._native_init = native_init
        self._calibration_context = calibration_context

    def calibration_context(self):
        """Optional full-precision context for finite-difference window probes."""
        return self._calibration_context() if self._calibration_context else nullcontext()

    def mean(self, probabilities):
        if self._mean_fn is not None:
            return self._mean_fn(probabilities)
        if self.embedding is None:
            return probabilities
        return probabilities.float() @ self.embedding

    def dot_tokens(self, state):
        return state.float() if self.embedding is None else state.float() @ self.embedding.T

    def draft(self, probabilities):
        return self.mean(probabilities) if self._draft_fn is None else self._draft_fn(probabilities)

    def c1(self, lam):
        return self.schedule.c1(lam) if self._c1_fn is None else self._c1_fn(lam)

    def step(self, state, prediction, lam, next_lam):
        fn = self._step_fn or self.schedule.step
        return fn(state, prediction, lam, next_lam)

    def native_init(self, noise, lam):
        if self._native_init is not None:
            return self._native_init(noise, lam)
        return noise.clone() if self.schedule.kind == "vp" else self.schedule.sigma(lam) * noise

    def noise(self, batch_size, length, seed=0, offset=0):
        return torch.stack(
            [
                torch.randn(
                    (length, self.state_dim),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(seed + i),
                )
                for i in range(offset, offset + batch_size)
            ]
        )
