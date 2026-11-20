"""Adapters for the paper's model families. Model weights live in their own repositories."""

from contextlib import contextmanager
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import textwrap
import types
import numpy as np
import torch
import torch.nn.functional as F
from .adapters import NoiseSchedule, TokenEmbeddingAdapter


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _disable_autocast(obj, method, old):
    """The upstream networks enable autocast internally; paper evaluation uses fp32."""
    fn = inspect.unwrap(getattr(type(obj), method))
    source = textwrap.dedent(inspect.getsource(fn))
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("@"))
    if old not in source:
        raise RuntimeError(f"upstream {method} changed; use the source revision in docs/models.md")
    if old.startswith("enabled="):
        replacement = "enabled=False,"
    else:
        replacement = 'with torch.autocast(device_type="cuda", enabled=False):'
    namespace = dict(fn.__globals__)
    exec(compile(source.replace(old, replacement), inspect.getfile(fn), "exec"), namespace)
    setattr(obj, method, types.MethodType(namespace[fn.__name__], obj))


@contextmanager
def _fp32_context(obj, method, old, *, enabled, owner):
    if not enabled:
        yield
        return
    original = getattr(obj, method)
    was_probing = getattr(owner, "_probing_fp32", False)
    _disable_autocast(obj, method, old)
    owner._probing_fp32 = True
    try:
        yield
    finally:
        setattr(obj, method, original)
        owner._probing_fp32 = was_probing


class LangFlowAdapter(TokenEmbeddingAdapter):
    def __init__(self, model, *, precision="fp32"):
        self.precision = precision
        self.supports_self_conditioning = True
        model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        if precision == "fp32":
            method = (
                "forward_from_embed" if hasattr(model.backbone, "forward_from_embed") else "forward"
            )
            _disable_autocast(
                model.backbone,
                method,
                "with torch.autocast(device_type='cuda', dtype=torch.bfloat16):",
            )
        embedding = (
            (
                model._get_embedding_matrix()
                if hasattr(model, "_get_embedding_matrix")
                else model.backbone.vocab_embed._get_embedding()
            )
            .detach()
            .float()
        )

        def predict(z, lam, draft):
            label = torch.full((len(z),), -2.0 * lam, device=device, dtype=torch.float32)
            return model(
                noisy_embeds=z.float(), timesteps=label, x_self_cond=draft, return_dict=False
            ).float()

        def step(z, q, lo, hi):
            fn = getattr(model, "_euler_edm_step", None) or model._euler_step
            return fn(
                z,
                q,
                torch.tensor(-2 * lo, device=device, dtype=torch.float64),
                torch.tensor(-2 * hi, device=device, dtype=torch.float64),
            )

        def grid(n):
            q = torch.linspace(1 - 1e-5, 1e-5, n, device=device)
            return (-0.5 * model.proposal(q).double()).detach().cpu().numpy()

        super().__init__(
            predict,
            embedding,
            step_fn=step,
            mean_fn=model._embed_tokens,
            native_timesteps=grid,
            device=device,
        )
        self.model = model
        self.length = model.config.model_length
        self._calibration_context = lambda: _fp32_context(
            model.backbone,
            "forward_from_embed" if hasattr(model.backbone, "forward_from_embed") else "forward",
            "with torch.autocast(device_type='cuda', dtype=torch.bfloat16):",
            enabled=precision != "fp32",
            owner=self,
        )

    @classmethod
    def from_pretrained(
        cls, dataset="owt", *, source, checkpoint=None, device="cuda", precision="fp32"
    ):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if dataset not in ("owt", "lm1b"):
            raise ValueError("dataset must be owt or lm1b")
        sys.path.insert(0, str(Path(source).resolve()))
        from langflow.model import LangFlow
        from langflow.config import LangFlowConfig

        path = checkpoint or hf_hub_download(
            f"Continuous-Rivals-Discrete/langflow-{dataset}", "model.safetensors"
        )
        state = load_file(str(path))
        config = LangFlowConfig(
            model_length=1024 if dataset == "owt" else 128,
            vocab_size=50257 if dataset == "owt" else 30522,
            hidden_size=768,
            cond_dim=128,
            n_blocks=12,
            n_heads=12,
            dropout=0.1,
        )
        model = LangFlow(config)
        # The same released parameter has two names across source revisions.
        expected = model.state_dict()
        if "proposal.scale" in expected and "proposal.raw_scale" in state:
            state["proposal.scale"] = state.pop("proposal.raw_scale")
        elif "proposal.raw_scale" in expected and "proposal.scale" in state:
            state["proposal.raw_scale"] = state.pop("proposal.scale")
        model.load_state_dict(state, strict=True)
        model.config.use_bias, model.bias_scale = True, 1.0
        return cls(model.to(device), precision=precision)


class FLMAdapter(TokenEmbeddingAdapter):
    def __init__(self, network, tau_to_t, t_to_tau, *, vocab_size, length=1024, precision="fp32"):
        self.precision = precision
        self.supports_self_conditioning = False
        network.eval().requires_grad_(False)
        device = next(network.parameters()).device
        if precision == "fp32":
            _disable_autocast(
                network,
                "forward",
                "with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):",
            )

        def predict(z, lam, draft):
            t = 1 / (1 + np.exp(-lam))
            tau = float(np.clip(t_to_tau(np.array([t]))[0], 0, 1))
            label = torch.full((len(z),), tau, device=z.device, dtype=torch.float32)
            out = network(
                z,
                label,
                None,
                **(
                    {"use_jvp_attn": True}
                    if precision == "fp32" or getattr(self, "_probing_fp32", False)
                    else {}
                ),
            )
            return torch.log_softmax(30 * torch.tanh(out.float() / 30), -1)

        def grid(n):
            t = np.clip(tau_to_t(np.linspace(0, 1, n + 1)[:n]), 1e-6, 1 - 1e-6)
            return np.log(t / (1 - t))

        super().__init__(
            predict,
            vocab_size=vocab_size,
            schedule=NoiseSchedule("linear"),
            native_timesteps=grid,
            device=device,
        )
        self.model, self.length = network, length
        self.tau_to_t, self.t_to_tau = tau_to_t, t_to_tau
        self._calibration_context = lambda: _fp32_context(
            network,
            "forward",
            "with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):",
            enabled=precision != "fp32",
            owner=self,
        )

    @classmethod
    def from_pretrained(
        cls, dataset="owt", *, source, checkpoint=None, device="cuda", precision="fp32"
    ):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from omegaconf import OmegaConf

        if dataset not in ("owt", "lm1b"):
            raise ValueError("dataset must be owt or lm1b")
        folder = Path(
            checkpoint
            or snapshot_download(
                f"david3684/FLM-B-{dataset.upper()}",
                allow_patterns=["config.json", "model.safetensors"],
            )
        )
        source = Path(source).resolve()
        dit = _module(source / "models/dit.py", "_cdlm_flm_dit")
        utils = _module(source / "utils.py", "_cdlm_flm_utils")
        config = json.loads((folder / "config.json").read_text())["config"]
        config["algo"]["name"] = "flm"
        vocab = 50258 if dataset == "owt" else 30522
        net = dit.DIT(OmegaConf.create(config), vocab_size=vocab)
        net.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
        a2g, g2a = utils.build_luts(K=vocab)
        return cls(
            net.to(device),
            a2g,
            g2a,
            vocab_size=vocab,
            length=1024 if dataset == "owt" else 128,
            precision=precision,
        )


class InternalAAdapter(TokenEmbeddingAdapter):
    """LangFlow-derived embedding model; the paper uses a 192-dimensional codebook."""

    def __init__(self, model, *, draft_mode="native", precision="bf16"):
        self.draft_mode = draft_mode
        self.precision = precision
        self.supports_self_conditioning = True
        model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        if precision == "fp32":
            _disable_autocast(model, "_denoise_logits", "enabled=backbone_autocast_enabled,")
        normalized = model.normalized_embedding().detach().float().contiguous()
        embedding = (normalized * float(model.config.clean_embedding_scale)).contiguous()

        def predict(z, lam, draft):
            gamma = torch.full((len(z),), -2 * lam, device=device, dtype=torch.float32)
            return model._denoise_logits(
                z.float(), gamma, None, normalized, bias_scale=1.0, self_condition=draft
            ).float()

        def draft(p):
            if draft_mode == "native":
                return p.float() @ embedding
            if draft_mode != "gated":
                raise ValueError("draft_mode must be native or gated")
            return model._self_condition_from_probabilities(p, embedding).detach()

        def c1(lam):
            gamma = torch.tensor([-2 * lam], device=device, dtype=torch.float32)
            cond = F.silu(model.time(gamma))
            return float(model._calibrate_skip_coefficient(model._skip_coefficient(gamma), cond)[0])

        def grid(n):
            s = model.schedule
            q = torch.linspace(1 - s.cutoff, s.cutoff, n, device=device)
            return (-0.5 * s(q, detach_gamma=True)).detach().cpu().numpy()

        super().__init__(
            predict, embedding, draft_fn=draft, c1_fn=c1, native_timesteps=grid, device=device
        )
        self.model, self.length = model, 1024
        self._calibration_context = lambda: _fp32_context(
            model,
            "_denoise_logits",
            "enabled=backbone_autocast_enabled,",
            enabled=precision != "fp32",
            owner=self,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint, *, loader, weights="ema", device="cuda", **kwargs):
        module = _module(Path(loader).resolve(), "_cdlm_internal_a_loader")
        model, tokenizer, metadata = module.load_checkpoint(
            str(checkpoint), weights=weights, device=device
        )
        adapter = cls(model, **kwargs)
        adapter.tokenizer = tokenizer
        return adapter


class InternalBAdapter(TokenEmbeddingAdapter):
    """Plaid-derived model with a spherical token embedding (16 dimensions in the paper)."""

    def __init__(self, model, *, draft_mode="standard", precision="bf16"):
        self.draft_mode = draft_mode
        self.precision = precision
        self.supports_self_conditioning = True
        model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        if precision == "fp32":
            _disable_autocast(model, "_backbone_hidden", "enabled=autocast_enabled,")
        embedding = model.normalized_embedding().detach().float().contiguous()

        def predict(z, lam, draft):
            gamma = torch.full((len(z),), -2 * lam, device=device, dtype=torch.float64)
            return model(
                z.float(),
                gamma,
                torch.zeros_like(z) if draft is None else draft,
                normalized_embedding=embedding,
            ).float()

        def draft(p):
            return model._sampling_self_condition_from_probabilities(
                p, embedding, draft_mode
            ).detach()

        def grid(n):
            g = model.gamma_at(torch.linspace(1, 0, n, device=device, dtype=torch.float64))
            return (-0.5 * g).detach().cpu().numpy()

        super().__init__(predict, embedding, draft_fn=draft, native_timesteps=grid, device=device)
        self.model, self.length = model, 1024
        self._calibration_context = lambda: _fp32_context(
            model,
            "_backbone_hidden",
            "enabled=autocast_enabled,",
            enabled=precision != "fp32",
            owner=self,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint, *, loader, weights="ema", device="cuda", **kwargs):
        module = _module(Path(loader).resolve(), "_cdlm_internal_b_loader")
        model, tokenizer, metadata = module.load_checkpoint(
            str(checkpoint), weights=weights, device=device
        )
        adapter = cls(model, **kwargs)
        adapter.tokenizer = tokenizer
        return adapter
