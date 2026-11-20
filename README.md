# CDLM-Solver

**Better text in fewer model calls.** CDLM-Solver is a training-free decoder for continuous diffusion language models. It strengthens the response between token positions, spends its evaluations in the part of the trajectory where decisions form, and controls repetition as the text settles.

The same decoder works with learned token embeddings and one-hot states. This repository contains the PyTorch solver, a fused CUDA/Triton implementation for LangFlow, model adapters, paper configurations, and generation and evaluation tools.

## Install

Use Python 3.10 or newer and install PyTorch for your device, then:

```bash
pip install -e ".[models]"
```

The solver itself only needs PyTorch and NumPy: `pip install -e .`. Model weights and model source stay in their upstream repositories. See [model setup](docs/models.md).

## Generate text

For LangFlow–OpenWebText:

```bash
git clone https://github.com/nealchen2003/LangFlow.git external/LangFlow
git -C external/LangFlow checkout f3eabc3e3df40939dce9d086836d4da56c420cee
cdlm-sample --model lf_owt --source external/LangFlow \
  --steps 16 --samples 4 --batch-size 1 --output outputs/lf_owt_16
cdlm-score outputs/lf_owt_16/tokens.pt --dataset owt \
  --output outputs/lf_owt_16/evaluation
```

Weights download from Hugging Face on the first run. The output directory contains token IDs, the settings used, and generation time; evaluation adds decoded text, per-sample scores, and aggregate scores.

The frozen LF and FLM presets cover 8, 16, and 32 evaluations. Internal A/B presets cover 16 and 32. Each budget includes the final readout call. A 16-evaluation run makes 16 network calls, including when rolling self-conditioning is enabled.

## Use your own model

The interface follows the model-wrapper and scheduler separation used by image diffusion libraries. Wrap one forward pass, provide the clean token embedding table, and choose a sampling configuration:

```python
from cdlm_solver import TokenEmbeddingAdapter, NoiseSchedule, SolverConfig, CDLMSolver

# predict_logits(z, log_snr, draft) returns [batch, length, vocabulary].
adapter = TokenEmbeddingAdapter(
    predict_logits,
    embedding=token_embeddings,       # [vocabulary, embedding_dimension]
    schedule=NoiseSchedule("vp"),
)
config = SolverConfig(
    window=(-3.5, -1.9),              # choose the window for your model
    lead=1.0,
    temperature=0.7,
    self_conditioning=True,
)
noise = adapter.noise(batch_size=1, length=1024, seed=42)
solver = CDLMSolver(adapter, config, prior=prior_probabilities)
tokens = solver.sample(noise, num_inference_steps=16)
```

The values above illustrate the interface. For a paper model, use `load_preset` from `cdlm_solver.presets`. For a new model, follow [adaptation and calibration](docs/adapting_models.md): determine its sampling window, estimate its prior, fit repetition targets, then tune temperature and lead on a small development set. Save the resulting `SolverConfig` and reuse it.

For direct control of the loop:

```python
from cdlm_solver import CDLMScheduler

scheduler = CDLMScheduler(adapter, config)
scheduler.set_timesteps(16)
z = scheduler.initialize(noise, prior_probabilities)
for log_snr in scheduler.timesteps:
    logits = predict_logits(z, float(log_snr), scheduler.draft)
    result = scheduler.step(logits, log_snr, z)
    z = result.prev_sample
tokens = result.tokens
```

`step` returns the updated continuous state, the current predicted embedding, and the next draft. The final step returns token IDs. A fresh sampling run resets the history and draft.

## Find settings automatically

`autotune` measures a model's commitment window and calibration data, searches decoding parameters, and saves a ready-to-use recipe for each call budget. It compares window-only generation with a short completion tail and reuses calibration across budgets.

```python
from cdlm_solver import autotune

result = autotune(
    adapter,
    tokenizer=tokenizer,
    model_id="my-model/checkpoint-100000",
    num_inference_steps=[8, 16, 32],
    candidates_per_budget=24,
    samples_per_candidate=64,
    entropy_min=5.4,
    self_conditioning=True,
    output_dir="recipes/my_model",
)
tokens = result.for_steps(16).sample(adapter, noise, seed=42)
```

The search selects the lowest Gen-PPL among candidates meeting your entropy target and optional Rep4 limit, then evaluates the selected recipe on fresh seeds. Repeat the call to resume an interrupted search. Paper models also have a `cdlm-tune` command. See [automatic tuning](docs/autotuning.md) for scoring, search budgets, and loading the result.

## Paper experiments

[Reproduction instructions](docs/reproduction.md) cover the frozen settings, evaluation protocol, baselines, ablations, and runtime measurements. The recorded LF/FLM experiment results are in [paper_results.json](docs/paper_results.json).

Four model adapters are included:

| Adapter | State representation | Self-conditioning |
| --- | --- | --- |
| `LangFlowAdapter` | learned token embeddings | rolling draft |
| `FLMAdapter` | one-hot vocabulary states | none |
| `InternalAAdapter` | LangFlow-derived embeddings, 192 dimensions in the paper | model draft map |
| `InternalBAdapter` | Plaid-derived spherical embeddings, 16 dimensions in the paper | model draft map |

Internal A/B model implementations and weights are distributed separately. Their adapters accept a model object or an external checkpoint loader; no model weights are stored here.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The tests cover sampling trajectories, projection, initialization, metrics, and configuration loading.

## Credits and license

Our code is released under the [MIT license](LICENSE). We build on [LangFlow](https://github.com/nealchen2003/LangFlow) and [FLM](https://github.com/david3684/flm); their model code and weights retain their original licenses. The public API takes inspiration from [DPM-Solver](https://github.com/LuChengTHU/dpm-solver) and [Diffusers schedulers](https://huggingface.co/docs/diffusers/using-diffusers/schedulers).
