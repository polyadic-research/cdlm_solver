# Adapting a token-embedding model

The solver operates on a Gaussian forward process `z = alpha * x + sigma * noise`, indexed by `lambda = log(alpha / sigma)`. A model adapter translates this coordinate to the network's own time label. For VP models, the common gamma label is `-2 * lambda`. The `linear` schedule uses `alpha=t`, `sigma=1-t` for vocabulary-space flow models.

Pass the actual clean embedding matrix, including its trained scale. Token IDs, embedding rows, logits, the prior, and composition token sets must use the same vocabulary order. One-hot models can pass `embedding=None, vocab_size=...` without allocating an identity matrix.

`predict_logits(z, lambda, draft)` makes exactly one network call. If the model has no self-conditioning input, ignore `draft` and set `self_conditioning=False`. If it uses a gated or normalized draft, pass a `draft_fn(probabilities)` callback. A learned calibration of the local evidence coefficient can be supplied as `c1_fn(lambda)`. `step_fn` and `mean_fn` preserve specialized model arithmetic where needed.

## Choose a recipe

Use [`autotune`](autotuning.md) to run the measurements and parameter search below automatically. It exports a complete recipe, including the grid and initialization data.

1. Run the native sampler and locate the interval where token decisions form. Use that interval as the sampling window. Window values are model coordinates, so an LF window should not be copied to a differently scaled embedding model.
2. Estimate the initial prior with `estimate_prior` in `calibration.py`, or load an existing prior. Save the vector once and reuse it.
3. Record native posterior composition with `calibrate_composition`. It produces entropy-indexed global-copy, local-copy, and repeated-bigram targets. Optional tokenizer-specific sets track sentence boundaries and frequent tokens. Set `config.composition` to this profile.
4. Tune `temperature`, `lead`, and, for embedding models, `noise_withdrawal` on a development set. Compare Gen-PPL, within-text entropy, and Rep4 together. Adjust the window if the model commits substantially earlier or later.
5. Freeze the recipe and evaluate on new seeds. `config.save("solver.json")` stores all decoding settings and composition curves.

The calibration is reusable model data; it is separate from per-call sampling. The number of network calls reported by `sample` covers generation after calibration.

Image diffusion samplers also choose settings by task: DPM-Solver recommends different orders and time spacing for different sampling regimes, and Diffusers exposes scheduler spacing and guidance controls. Here the corresponding choices are public configuration fields, with frozen presets for the paper models.

## Main settings

| Setting | What it controls |
| --- | --- |
| `window` | where the network is evaluated |
| `lead` | how far to extrapolate the change in predictions |
| `temperature` | sharpness of the predicted token distribution |
| `noise_withdrawal` | removal of the initial noise's local vote |
| `state_only` | correction of the noise-related label change before extrapolation |
| `history_span` | separation between predictions used in the finite difference |
| `composition` | native-statistic targets that control repetition and token composition |
| `self_conditioning` | whether the processed prediction is fed back as a draft |

`lead=0` with `second_order=True` retains the second-order term. Disable both to remove extrapolation. The prediction-space interface accepts any embedding dimension. Obtaining a good recipe for a new model requires the calibration and development-set comparison above.
