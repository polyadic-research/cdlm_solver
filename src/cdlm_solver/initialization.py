"""Initialization from token probabilities or their precomputed clean-state mean."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch


@dataclass
class SamplingPrior:
    probabilities: torch.Tensor | None = None
    mean: torch.Tensor | None = None

    def __post_init__(self):
        if (self.probabilities is None) == (self.mean is None):
            raise ValueError("provide probabilities or a precomputed mean")

    def materialize(self, mean_fn, noise, vocab_size):
        """Broadcast a shared or position-dependent prior to this sampling batch."""
        value = self.probabilities if self.mean is None else self.mean
        value = torch.as_tensor(value, dtype=torch.float32, device=noise.device)
        dim = vocab_size if self.mean is None else noise.shape[-1]
        if value.ndim not in (1, 2, 3) or value.shape[-1] != dim:
            raise ValueError("prior has the wrong vocabulary or embedding dimension")
        if not torch.isfinite(value).all():
            raise ValueError("prior must be finite")
        try:
            value = value.expand(*noise.shape[:2], dim)
        except RuntimeError as exc:
            raise ValueError("prior does not match the sample length or batch size") from exc
        if self.mean is not None:
            return value
        if (value < 0).any() or not torch.allclose(
            value.sum(-1), torch.ones(noise.shape[:2], device=noise.device), atol=1e-4, rtol=0
        ):
            raise ValueError(
                "prior probabilities must be nonnegative and sum to one at each position"
            )
        return mean_fn(value)

    def save(self, path):
        key = "probabilities" if self.mean is None else "mean"
        value = self.probabilities if self.mean is None else self.mean
        np.savez_compressed(path, **{key: value.detach().cpu().numpy()})

    @classmethod
    def load(cls, path, *, device="cpu"):
        path = Path(path)
        if path.suffix == ".json":
            return cls(probabilities=torch.tensor(json.loads(path.read_text()), device=device))
        if path.suffix == ".pt":
            return cls(probabilities=torch.load(path, map_location=device, weights_only=True))
        with np.load(path, allow_pickle=False) as data:
            return cls(**{k: torch.tensor(data[k], device=device) for k in data.files})
