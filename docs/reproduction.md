# Reproducing experiments

## Frozen configurations

`src/cdlm_solver/configs` contains final LF/FLM settings for 8, 16, and 32 network evaluations, and Internal A/B settings for 16 and 32. Composition profiles are shared across budgets where appropriate. LF uses a fixed history span at 32 evaluations. Internal B's explicit grids include its ancestral tail.

The final LF/FLM results use 256 samples starting at seed 26470000. Each sample's initial noise uses `seed + sample_index`. Use batch size 16 for OWT and 32 for LM1B to match the recorded generation setup. Internal-model runs use batch size 8. Internal B's tail noise follows the original batched seed convention; keep its batch size fixed for exact replay.

Run each model and budget with `cdlm-sample`, then score the resulting `tokens.pt` with `cdlm-score`. The CLI saves the resolved settings with each token bank. See `models.md` for prior files and model dependencies.

## Evaluation

Gen-PPL is computed with GPT-2 Large, using `exp(total NLL / total target tokens)`. OWT token IDs are passed directly to GPT-2 after clamping the extra FLM token to 50256. LM1B samples are decoded with BERT and retokenized with GPT-2. Evaluation uses up to 1,024 GPT-2 tokens per sample. CUDA scoring uses fp16 model weights and fp32 cross-entropy for LF/FLM.

For Internal A/B, use `--dataset internal --tokenizer /path/to/model/tokenizer`. This decodes with the model tokenizer (skipping special tokens), retokenizes with GPT-2, and scores up to 1,024 tokens using bf16 GPT-2 Large. Its entropy and Rep4 are computed on these GPT-2 tokens, matching the internal-model tables.

Entropy is the entropy of the token-frequency distribution within each generated sample, in nats. Rep4 is `1 - distinct 4-grams / total 4-grams`, averaged over samples. Rep4 is stored as a fraction; multiply by 100 for a percentage.

## Baselines and ablations

`cdlm-sample --method native --steps 1024 ...` uses the LF/FLM native grid and rolling self-conditioning for LF. For Internal A/B native comparisons, use their separately released native samplers. `baselines.sample_baseline` also implements the paper's DPM++ 2M/3M, LA-DDIM, HIGS, momentum-guidance, and rounding update rules. Their adjustable parameters are explicit function arguments. Selected development settings and measured results are in `paper_results.json`.

For ablations, load a preset, edit a copy of its `SolverConfig`, and save it. Pass `--config solver.json --prior prior.npz` to generate with that exact configuration. Remove `composition` to disable projection, disable `state_only` for ordinary extrapolation, or disable `self_conditioning` to remove the draft.

## Runtime

Generation time in the CLI excludes model loading and prior calibration. It synchronizes CUDA around generation and includes transferring generated token IDs to the CPU. Use the same batch size, precision, compilation settings, hardware, and warmup for a timing comparison.

The optional `triton_backend.sample_fast(adapter, noise, config, prior, num_inference_steps)` contains the fused LangFlow runtime kernels. Install Triton on Linux/CUDA. It supports the processed rolling draft and state-only extrapolation used by the LangFlow presets. The default PyTorch sampler is the reference implementation.
