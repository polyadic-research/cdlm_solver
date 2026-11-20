"""GPT-2 Large generative perplexity, within-text entropy, and repeated 4-grams."""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch


def text_metrics(ids):
    ids = list(map(int, ids))
    if not ids:
        raise ValueError("cannot score an empty token sequence")
    _, counts = np.unique(ids, return_counts=True)
    p = counts / len(ids)
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    return dict(
        entropy=float(-(p * np.log(p)).sum()),
        rep4=1 - len(set(grams)) / len(grams) if grams else 0.0,
    )


def aggregate(rows):
    if not rows:
        raise ValueError("no samples to aggregate")
    nll = sum(r["nll"] for r in rows)
    count = sum(r["ntok"] for r in rows)
    if not count:
        raise ValueError("no next-token targets to score")
    return dict(
        n=len(rows),
        gen_ppl=math.exp(nll / count),
        entropy=float(np.mean([r["entropy"] for r in rows])),
        rep4=float(np.mean([r["rep4"] for r in rows])),
        nll_sum=nll,
        ntok=count,
    )


@torch.inference_mode()
def score_tokens(tokens, dataset, *, device="cuda", scorer="gpt2-large", source_tokenizer=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dataset not in ("owt", "lm1b", "internal"):
        raise ValueError("dataset must be owt, lm1b, or internal")
    tokenizer = AutoTokenizer.from_pretrained(scorer)
    source_name = (
        source_tokenizer
        or {"owt": scorer, "lm1b": "bert-base-uncased", "internal": "Qwen/Qwen3-0.6B"}[dataset]
    )
    source_tok = AutoTokenizer.from_pretrained(source_name)
    dtype = torch.float32
    if torch.device(device).type == "cuda":
        dtype = torch.bfloat16 if dataset == "internal" else torch.float16
    lm = AutoModelForCausalLM.from_pretrained(scorer, torch_dtype=dtype).to(device).eval()
    rows, texts = [], []
    for i, ids in enumerate(tokens.tolist()):
        if dataset == "owt":
            evaluated = [min(int(t), 50256) for t in ids]
            text = tokenizer.decode(evaluated)
        else:
            text = source_tok.decode(ids, skip_special_tokens=(dataset == "internal"))
            evaluated = tokenizer(text, add_special_tokens=False)["input_ids"]
        x = torch.tensor([evaluated[:1024]], device=device, dtype=torch.long)
        n, nll = max(0, x.shape[1] - 1), 0.0
        if n:
            logits = lm(x).logits.float()[0, :-1]
            nll = float(torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum"))
        rows.append(
            dict(
                i=i,
                nll=nll,
                ntok=n,
                **text_metrics(evaluated[:1024] if dataset == "internal" else ids),
            )
        )
        texts.append(text)
    return texts, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokens", type=Path)
    p.add_argument("--dataset", choices=["owt", "lm1b", "internal"], required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tokenizer", help="Source tokenizer repository or checkpoint directory")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    t = torch.load(args.tokens, map_location="cpu", weights_only=True)
    texts, rows = score_tokens(t, args.dataset, device=args.device, source_tokenizer=args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "texts.jsonl").write_text("".join(json.dumps({"text": s}) + "\n" for s in texts))
    (args.output / "per_sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = aggregate(rows)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
