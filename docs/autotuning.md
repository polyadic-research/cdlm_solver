# Automatic tuning

`autotune` measures the model, searches decoding settings, and saves a complete sampling recipe for each requested budget. A recipe contains its solver configuration, evaluation grid, composition curves, and initialization mean.

## Start a search

For the paper models, use the command line:

```bash
cdlm-tune --model lf_owt --source external/LangFlow \
  --steps 8 16 32 --candidates 24 --samples 64 \
  --validation-samples 256 --batch-size 1 --output recipes/lf_owt
```

Model loading uses the same `--source`, `--checkpoint`, `--loader`, and `--precision` options as `cdlm-sample`. The command starts from the model's 16-call paper settings, measures its window and calibration data, then searches the requested budgets. See [model setup](models.md) for the source repositories and weights.

For your own adapter:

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
    tail="auto",
    self_conditioning=True,
    output_dir="recipes/my_model",
)
```

The adapter supplies `native_timesteps(num_steps)` in increasing `log(alpha / sigma)` coordinates, in addition to its forward pass and embedding map. Provide `length` if it has no `length` attribute. Set `self_conditioning` to match the model; the four built-in adapters expose this automatically. A custom `model_id` identifies the exact weights and adapter behavior. When an adapter exposes a PyTorch `model`, omitting `model_id` hashes its state dictionary.

## What gets measured

The window probe follows a draft-free native trajectory. Finite-difference power iteration measures the leading response and the same-position contribution. For each lead `H`, the window opens where the median response first reaches `1/H`, interpolating between probe nodes. It closes at the first later probe node whose median same-position contribution reaches 0.5. All candidate leads share the probe records. The built-in adapters run these finite differences in fp32 and restore the sampling precision afterward. Custom wrappers can provide a `calibration_context` factory to do the same.

Initialization is measured at each candidate onset by averaging clean predictions over native trajectories. The mean is retained separately at every sequence position. Different onsets share native prefixes; querying one onset does not change the trajectory used for another.

Composition calibration records each sample's posterior entropy, global-copy mass, local-copy mass, and repeated-bigram mass. Equal-population entropy bins produce the target curves. The tokenizer supplies single-token sentence boundaries, and the measured prior supplies the frequent-token sets. Pass `token_sets` to choose these sets yourself.

`CalibrationOptions` controls the work: by default the window probe uses 4 samples, 24 nodes and 16 power iterations along a 512-node trajectory; priors use 64 samples and a 1,024-node native grid; composition uses 64 samples and 256 nodes. The local-copy window is 16 positions and the composition curves use 60 entropy bins.

```python
from cdlm_solver import CalibrationOptions

calibration = CalibrationOptions(probe_samples=4, samples=64)
```

Pass this object as `calibration=calibration`. In the command line, `--calibration settings.json` accepts the same fields. A supplied `window=(start, end)` skips the window probe and uses that fixed interval for every lead.

## How the search proceeds

When 16 calls are requested, that budget runs first. Its selected parameters start each other budget's search. Each budget first compares completion strategies, then explores leads and temperatures, and refines the strongest candidate by varying temperature, lead, noise withdrawal, and copy-target scale. The remaining budget explores joint combinations. Duplicate recipes are skipped.

`candidates_per_budget` is the maximum number of distinct candidates per budget. The default 24 candidates with 64 samples each use up to 1,536 development samples per budget. The selected recipe is then evaluated on 256 fresh samples. Validation results are reported separately and do not select the winner. Calibration is shared across budgets and its measured call counts and time are saved separately.

`SearchSpace` exposes the parameter choices. Pass it as `search_space=SearchSpace(...)`, or use `--search-space settings.json`. `initial_parameters` can supply `lead`, `temperature`, `withdrawal`, `copy_scale`, `tail_fraction`, and `tail_eta` as the starting point.

### Window and tail

`tail="auto"` compares reading out at the window end with continuing to the native endpoint. It tests a deterministic tail and, for VP models, an ancestral tail. If a tail wins, the refinement also searches its call allocation and noise strength. `tail="off"` keeps every call inside the window; `tail="on"` always includes a tail. Total NFE includes the final readout and all tail calls.

This captures the Internal B setup: its collective window is followed by a non-extrapolated tail. The paper's 16-call recipe uses 12 window calls and 4 tail calls. Temperature, projection, and rolling self-conditioning remain active in the tail.

### Choosing a recipe

Among candidates meeting `entropy_min` and the optional `rep4_max`, the search selects the lowest Gen-PPL. Rep4 is a fraction, so `rep4_max=0.05` means 5%. Every candidate's three metrics are saved. If none reaches the target, the highest-entropy candidate is returned with `quality_met=false` in the selection record.

The command line uses the paper's entropy floors unless overridden: LF–OWT 5.45, LF–LM1B 4.30, FLM–OWT 5.20, FLM–LM1B 4.30, and Internal A/B 5.40. The Python interface takes an explicit floor, or `reference_texts` whose mean within-text entropy supplies the floor. The command-line equivalent is `--reference-texts texts.txt`, with one text per line.

## Scoring

The default Python scorer decodes with your tokenizer and computes Gen-PPL with GPT-2 Large. Entropy and Rep4 use the generated source tokens. `TokenScorer(metric_tokens="scorer")` computes them on the retokenized GPT-2 sequence instead. The command line uses the paper's LF, FLM, and internal-model scoring protocols. The scoring model stays loaded throughout the search.

A custom scorer receives a CPU tensor of token IDs and returns three values:

```python
def score(tokens):
    return {"gen_ppl": ..., "entropy": ..., "rep4": ...}

result = autotune(
    adapter,
    scorer=score,
    scorer_id="my-evaluation-v1",
    model_id="my-model/checkpoint-100000",
    length=1024,
    entropy_min=5.4,
    output_dir="recipes/my_model",
)
```

The scorer and model identities are part of the saved search settings. Use a new identity when the weights, adapter behavior, or scoring protocol changes.

## Resume and reuse

Repeat the same call or command with the same output directory to resume. Completed calibration stages, candidate scores, and generated batches are reused. A stopped batch is replayed with the same seed. Changing search settings requires a new output directory.

For multiple searches with different quality targets or budgets, set `calibration_dir="cache/my_model"` to share matching calibration data between output directories (`--calibration-dir` in the command line). Calibration records are keyed by model, geometry, measurement settings, and candidate onsets.

`progress=callback` receives calibration, batch, candidate, and selection events. The command-line tool prints candidate metrics as it runs.

## Generate with the result

```python
recipe = result.for_steps(16)
noise = adapter.noise(batch_size=1, length=1024, seed=42)
tokens = recipe.sample(adapter, noise, seed=42)
```

Reload the recipe in a later process:

```python
from cdlm_solver import SamplingRecipe

recipe = SamplingRecipe.load("recipes/my_model/16_nfe")
tokens = recipe.sample(adapter, noise, seed=42)
```

Or use the generation command:

```bash
cdlm-sample --model lf_owt --source external/LangFlow \
  --recipe recipes/lf_owt/16_nfe --samples 4 --output outputs/tuned_16
```

Each budget directory contains `recipe.json`, `prior.npz`, `selection.json`, `candidates.json`, and `validation.json`. The top-level `summary.json` collects selected results. `trials/` contains candidate metrics and batch checkpoints; `calibration/` contains measured response, window, prior, and composition records when no shared calibration directory is supplied.
