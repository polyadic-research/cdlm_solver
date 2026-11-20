"""Portable sampling recipes: configuration, explicit grid, and initialization."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import numpy as np
from .configuration import SolverConfig
from .initialization import SamplingPrior
from .scheduler import CDLMSolver


@dataclass
class SamplingRecipe:
    config: SolverConfig
    prior: SamplingPrior
    timesteps: list[float]

    def __post_init__(self):
        grid = np.asarray(self.timesteps, dtype=float)
        if (
            grid.ndim != 1
            or len(grid) < 2
            or not np.isfinite(grid).all()
            or (np.diff(grid) <= 0).any()
        ):
            raise ValueError("recipe timesteps must be finite and strictly increasing")
        self.timesteps = grid.tolist()

    def sample(self, adapter, noise, *, seed=0, callback=None):
        return CDLMSolver(adapter, self.config, self.prior).sample(
            noise, timesteps=self.timesteps, seed=seed, callback=callback
        )

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.prior.save(directory / "prior.tmp.npz")
        (directory / "prior.tmp.npz").replace(directory / "prior.npz")
        data = dict(
            format_version=1,
            config=asdict(self.config),
            prior="prior.npz",
            timesteps=self.timesteps,
            num_inference_steps=len(self.timesteps),
        )
        tmp = directory / "recipe.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        tmp.replace(directory / "recipe.json")

    @classmethod
    def load(cls, directory, *, device="cpu"):
        path = Path(directory)
        if path.is_dir():
            path /= "recipe.json"
        data = json.loads(path.read_text())
        if data.get("format_version") != 1:
            raise ValueError("unsupported recipe version")
        return cls(
            SolverConfig(**data["config"]),
            SamplingPrior.load(path.parent / data["prior"], device=device),
            data["timesteps"],
        )
