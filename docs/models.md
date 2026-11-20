# Model setup

## LangFlow

Clone `https://github.com/nealchen2003/LangFlow` and check out `f3eabc3e3df40939dce9d086836d4da56c420cee`. Pass that checkout as `--source`. The loader downloads `model.safetensors` from `Continuous-Rivals-Discrete/langflow-owt` or `Continuous-Rivals-Discrete/langflow-lm1b`. You can instead pass a local safetensors file with `--checkpoint`.

OWT uses 1,024 positions and the GPT-2 vocabulary; LM1B uses 128 positions and the BERT vocabulary. The paper's LF initialization means are included, preserving the prior at each position.

## FLM

Clone `https://github.com/david3684/flm` and check out `904468af4d5be949b488e79cfdcde1aa51b0d1cd`. Install its inference dependencies, including `flash-attn`, `lightning`, and `timm`, in a CUDA environment. Pass the checkout as `--source`. Weights load from `david3684/FLM-B-OWT` or `david3684/FLM-B-LM1B`; `--checkpoint` can point to a directory containing `config.json` and `model.safetensors`.

```bash
cdlm-sample --model flm_owt --source external/flm --steps 16 \
  --samples 4 --output outputs/flm_owt_16
```

All six paper settings include initialization data. LF and Internal A/B store the clean embedding mean of their position-dependent priors; FLM stores its vocabulary probability vector. These are loaded with each preset.

For your own settings, `--prior` accepts a probability tensor (`.pt`), a JSON array, or a `SamplingPrior` archive (`.npz`). `--estimate-prior` estimates a shared vocabulary prior from 64 draws and saves it for reuse.

## Internal A and B

Use `InternalAAdapter(model)` or `InternalBAdapter(model)` for an already-loaded model. To load from an external inference module:

```bash
cdlm-sample --model internal_a --loader /path/to/inference.py \
  --checkpoint /path/to/checkpoint \
  --steps 16 --samples 4 --output outputs/internal_a_16
```

The module must export `load_checkpoint(path, weights="ema", device="cuda")`, returning `(model, tokenizer, metadata)`. The model methods used by each adapter are explicit in `models.py`. These interfaces contain no checkpoint locations or model weights.

The paper uses fp32 LF/FLM inference and bf16 internal-model backbones. `--precision` selects either mode. The adapters preserve the embedding scale and draft map used by the model.
