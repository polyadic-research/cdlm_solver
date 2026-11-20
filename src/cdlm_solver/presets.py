"""Load the frozen paper settings, composition profiles, and prior probabilities."""

from importlib.resources import files
import json
from importlib.resources import as_file
from .initialization import SamplingPrior
from .configuration import SolverConfig


def load_preset(name, num_inference_steps=16, *, device="cpu"):
    root = files("cdlm_solver").joinpath("configs")
    path = root.joinpath(f"{name}_{num_inference_steps}.json")
    if not path.is_file():
        raise ValueError(f"No frozen preset for {name} at {num_inference_steps} evaluations")
    data = json.loads(path.read_text())
    cfg = data["config"]
    cfg["composition"] = json.loads(root.joinpath(data["composition"]).read_text())
    prior_path = root.joinpath("priors", data["prior"])
    prior = None
    if prior_path.is_file():
        with as_file(prior_path) as path:
            prior = SamplingPrior.load(path, device=device)
    return SolverConfig(**cfg), prior, data.get("timesteps")
