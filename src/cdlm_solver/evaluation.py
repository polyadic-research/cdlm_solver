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


class TokenScorer:
    """Reusable Gen-PPL scorer. Load the language model once across a search."""

    def __init__(
        self,
        tokenizer=None,
        *,
        dataset="custom",
        device="cuda",
        model_name="gpt2-large",
        metric_tokens=None,
    ):
        if dataset not in ("owt", "lm1b", "internal", "custom"):
            raise ValueError("unknown dataset protocol")
        self.dataset, self.device, self.model_name = dataset, device, model_name
        self.source = (
            tokenizer
            or {
                "owt": model_name,
                "lm1b": "bert-base-uncased",
                "internal": "Qwen/Qwen3-0.6B",
                "custom": None,
            }[dataset]
        )
        if self.source is None:
            raise ValueError("provide your model's tokenizer")
        self.metric_tokens = metric_tokens or ("scorer" if dataset == "internal" else "source")
        if self.metric_tokens not in ("source", "scorer"):
            raise ValueError("metric_tokens must be source or scorer")
        self.lm = None

    @property
    def cache_key(self):
        source = (
            self.source
            if isinstance(self.source, str)
            else getattr(self.source, "name_or_path", "")
        )
        if not source:
            raise ValueError("provide scorer_id for a tokenizer without a stable name")
        return dict(
            model=self.model_name,
            source=source,
            dataset=self.dataset,
            metric_tokens=self.metric_tokens,
            device=str(self.device),
        )

    def _load(self):
        if self.lm is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.source_tok = (
            AutoTokenizer.from_pretrained(self.source)
            if isinstance(self.source, str)
            else self.source
        )
        dtype = torch.float32
        if torch.device(self.device).type == "cuda":
            dtype = torch.bfloat16 if self.dataset == "internal" else torch.float16
        self.lm = (
            AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype)
            .to(self.device)
            .eval()
        )

    def reference_entropy(self, texts):
        self._load()
        tok = self.tokenizer if self.metric_tokens == "scorer" else self.source_tok
        rows = [tok(text, add_special_tokens=False)["input_ids"][:1024] for text in texts]
        values = [text_metrics(row)["entropy"] for row in rows if row]
        if not values:
            raise ValueError("reference texts contain no tokens")
        return float(np.mean(values))

    @torch.inference_mode()
    def details(self, tokens):
        self._load()
        rows, texts = [], []
        for i, ids in enumerate(tokens.tolist()):
            if self.dataset == "owt":
                evaluated = [min(int(t), 50256) for t in ids]
                text = self.tokenizer.decode(evaluated)
            else:
                text = self.source_tok.decode(
                    ids, skip_special_tokens=self.dataset in ("internal", "custom")
                )
                evaluated = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            evaluated = evaluated[:1024]
            x = torch.tensor([evaluated], device=self.device, dtype=torch.long)
            n, nll = max(0, len(evaluated) - 1), 0.0
            if n:
                logits = self.lm(x).logits.float()[0, :-1]
                nll = float(torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum"))
            metric_ids = evaluated if self.metric_tokens == "scorer" else ids
            metrics = text_metrics(metric_ids) if metric_ids else dict(entropy=0.0, rep4=0.0)
            rows.append(dict(i=i, nll=nll, ntok=n, **metrics))
            texts.append(text)
        return texts, rows

    def __call__(self, tokens):
        return aggregate(self.details(tokens)[1])


def score_tokens(tokens, dataset, *, device="cuda", scorer="gpt2-large", source_tokenizer=None):
    return TokenScorer(source_tokenizer, dataset=dataset, device=device, model_name=scorer).details(
        tokens
    )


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
