"""Serializable decoding settings. All time values are log(alpha / sigma)."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass
class SolverConfig:
    window: tuple[float, float]
    lead: float = 1.0
    temperature: float = 1.0
    noise_withdrawal: float = 0.0
    state_only: bool = True
    second_order: bool = True
    history_span: float | None = None
    self_conditioning: bool = False
    hint_every: int = 1
    hint: str = "processed"
    composition: dict | None = None
    project_final: bool = False
    tilt_scale: list | None = None
    cutoff: float | None = None
    tail_sampler: str = "ddim"
    tail_eta: float = 1.0
    tail_noise: str = "untracked"

    def __post_init__(self):
        self.window = tuple(self.window)
        if len(self.window) != 2 or not all(map(math.isfinite, self.window)):
            raise ValueError("window must contain two finite log-SNR values")
        if self.window[0] >= self.window[1]:
            raise ValueError("window must run from lower to higher log-SNR")
        for name in ("lead", "temperature", "noise_withdrawal", "tail_eta"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.temperature <= 0 or self.noise_withdrawal < 0 or self.tail_eta < 0:
            raise ValueError("temperature must be positive; withdrawal and tail_eta nonnegative")
        if self.history_span is not None and (
            not math.isfinite(self.history_span) or self.history_span <= 0
        ):
            raise ValueError("history_span must be positive")
        if not isinstance(self.hint_every, int) or self.hint_every < 1:
            raise ValueError("hint_every must be a positive integer")
        if self.hint not in ("processed", "raw", "temperature", "withdrawn", "hard"):
            raise ValueError("unknown draft type")
        if self.tail_sampler not in ("ddim", "ddpm"):
            raise ValueError("tail_sampler must be ddim or ddpm")
        if self.tail_noise not in ("track", "off", "untracked"):
            raise ValueError("tail_noise must be track, off, or untracked")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
