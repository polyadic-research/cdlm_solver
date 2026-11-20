import json
import numpy as np
import pytest
import torch
from cdlm_solver import (
    autotune,
    CalibrationOptions,
    SearchSpace,
    SamplingRecipe,
    TokenEmbeddingAdapter,
    SamplingPrior,
    TokenScorer,
)
from cdlm_solver.profiling import commitment_window, measure_priors, probe_response, bin_composition
from cdlm_solver.tuning import build_recipe, _rank
from cdlm_solver.evaluation import text_metrics


def tiny_adapter():
    e = torch.tensor([[-0.4, 0.1], [0.5, -0.1], [0.2, 0.3], [-0.2, -0.4], [0.1, 0.5]])
    calls = []

    def predict(z, lam, draft):
        calls.append((z.clone(), lam))
        return 2 * z @ e.T + z.roll(1, 1) @ e.T + (0 if draft is None else 0.2 * draft @ e.T)

    a = TokenEmbeddingAdapter(predict, e, native_timesteps=lambda n: np.linspace(-2, 1, n))
    a.length = 6
    return a, calls


def options():
    return CalibrationOptions(
        trajectory_steps=6,
        probe_nodes=3,
        power_iterations=2,
        probe_samples=2,
        prior_steps=7,
        samples=3,
        composition_steps=5,
        entropy_bins=3,
        local_window=2,
    )


def space():
    return SearchSpace(
        leads=(0.5, 1.0),
        temperatures=(0.6, 0.8),
        withdrawals=(0.0, 0.5),
        copy_scales=(0.9, 1.0),
        tail_fractions=(0.25, 0.5),
        tail_etas=(0.0, 0.5),
    )


def score(tokens):
    m = [text_metrics(r.tolist()) for r in tokens]
    return dict(
        gen_ppl=float(10 + tokens.double().square().mean()),
        entropy=float(np.mean([r["entropy"] for r in m])),
        rep4=float(np.mean([r["rep4"] for r in m])),
    )


def search(adapter, output, **kw):
    return autotune(
        adapter,
        scorer=score,
        scorer_id="tiny-score-v1",
        model_id="tiny-model-v1",
        length=6,
        num_inference_steps=(8, 16),
        candidates_per_budget=5,
        samples_per_candidate=3,
        validation_samples=2,
        batch_size=2,
        entropy_min=0,
        calibration=options(),
        search_space=space(),
        window=(-1.5, 0.2),
        output_dir=output,
        self_conditioning=True,
        **kw,
    )


def test_window_tracks_lead_and_missing_crossings():
    rows = [
        dict(lam=x, top_rq=[r, r], top_diag_share=[d, d])
        for x, r, d in [(-2, 0.25, 0.1), (-1, 1, 0.2), (0, 2, 0.3), (1, 3, 0.6)]
    ]
    probe = dict(rows=rows)
    assert commitment_window(probe, 1) == (-1, 1)
    assert commitment_window(probe, 0.5) == (0, 1)
    assert commitment_window(probe, 0.1) is None
    for r in rows:
        r["top_diag_share"] = [0.1]
    assert commitment_window(probe, 1) is None


def test_probe_matches_local_tweedie_response():
    e = torch.tensor([[-1.0], [1.0]])
    a = None

    def predict(z, lam, draft):
        return a.schedule.c1(lam) * z @ e.T

    a = TokenEmbeddingAdapter(predict, e, native_timesteps=lambda n: np.linspace(-1, 0.5, n))
    opts = options()
    opts.finite_difference = 0.01
    probe = probe_response(a, 4, opts)
    for row in probe["rows"]:
        np.testing.assert_allclose(row["top_diag_share"], 1, atol=0.002)
        assert np.all(np.asarray(row["top_rq"]) > 0)


def test_prior_queries_preserve_positions_and_native_prefixes():
    a, _ = tiny_adapter()
    opts = options()
    onsets = [-1.75, -0.8]
    together = measure_priors(a, 6, onsets, opts, batch_size=2, seed=21)
    for onset in onsets:
        single = measure_priors(a, 6, [onset], opts, batch_size=2, seed=21)[onset][0]
        torch.testing.assert_close(single.mean, together[onset][0].mean)
        # Independent replay of the original native-grid-to-onset protocol.
        total = 0
        grid = [t for t in a.native_timesteps(opts.prior_steps) if t < onset] + [onset]
        for i in range(opts.samples):
            z = a.native_init(a.noise(1, 6, 21, i), grid[0])
            for lo, hi in zip(grid[:-1], grid[1:]):
                p = torch.softmax(a.predict_logits(z, lo, None), -1)
                z = a.step(z, a.mean(p), lo, hi)
            total += a.mean(torch.softmax(a.predict_logits(z, onset, None), -1)).double()
        torch.testing.assert_close(single.mean, (total / opts.samples).float())
        assert not torch.allclose(single.mean[:, :1], single.mean[:, 1:2])


def test_entropy_binning_is_per_sample_and_merges_ties():
    rows = [dict(entropy=h, copy=c) for h, c in [(3, 0.8), (1, 0.1), (1, 0.3), (4, 1.0)]]
    result = bin_composition(rows, bins=4, local_window=2, token_sets={})
    assert result["copy"][0] == [1, 3, 4]
    assert result["copy"][1][0] == pytest.approx(0.2)


def test_tail_budget_and_recipe_roundtrip(tmp_path):
    a, calls = tiny_adapter()
    prior = SamplingPrior(probabilities=torch.ones(5) / 5)
    params = dict(
        lead=0.5, temperature=0.6, withdrawal=0.5, copy_scale=1.0, tail_fraction=0.25, tail_eta=0.5
    )
    recipe = build_recipe(params, 16, {0.5: (-1.5, 0.2)}, 1.0, {}, prior, self_conditioning=True)
    assert len(recipe.timesteps) == 16
    assert sum(t <= 0.2 for t in recipe.timesteps) == 12
    assert recipe.config.cutoff == 0.2 and recipe.timesteps[-1] == 1.0
    recipe.save(tmp_path)
    loaded = SamplingRecipe.load(tmp_path)
    noise = a.noise(2, 6, 3)
    actual = recipe.sample(a, noise, seed=7)
    assert len(calls) == 16
    torch.testing.assert_close(actual, loaded.sample(a, noise, seed=7))


def test_full_search_resume_export_and_identity(tmp_path):
    a, calls = tiny_adapter()
    events = []
    result = search(a, tmp_path, progress=events.append)
    assert [e["num_inference_steps"] for e in events if e["stage"] == "search"] == [16, 8]
    for n in (8, 16):
        selected = result.selections[str(n)]
        assert selected["candidates_evaluated"] == 5
        recipe = SamplingRecipe.load(tmp_path / f"{n}_nfe")
        assert len(recipe.timesteps) == n
        trials = json.loads((tmp_path / f"{n}_nfe/candidates.json").read_text())
        assert len({r["id"] for r in trials}) == 5
        assert all(r["network_calls"] == 2 * n for r in trials)
    before = len(calls)
    resumed = search(a, tmp_path)
    assert len(calls) == before
    assert resumed.selections == result.selections
    with pytest.raises(ValueError, match="different search"):
        search(a, tmp_path, tail="off")


def test_interrupted_batch_is_reused(tmp_path):
    a, _ = tiny_adapter()

    def interrupt(event):
        if event["stage"] == "batch":
            raise RuntimeError("stop after saved batch")

    with pytest.raises(RuntimeError, match="stop after"):
        search(a, tmp_path, progress=interrupt)
    batch = next((tmp_path / "trials").rglob("batch_*.pt"))
    before = batch.stat().st_mtime_ns
    result = search(a, tmp_path)
    assert batch.stat().st_mtime_ns == before
    assert result.for_steps(8).timesteps


def test_quality_selection_and_fallback():
    good = dict(metrics=dict(gen_ppl=20.0, entropy=5.5, rep4=0.01))
    collapsed = dict(metrics=dict(gen_ppl=3.0, entropy=3.0, rep4=0.8))
    assert _rank(good, 5.4, 0.1) < _rank(collapsed, 5.4, 0.1)
    assert _rank(good, 8.0, None) < _rank(collapsed, 8.0, None)


def test_automatic_window_path(tmp_path, monkeypatch):
    import cdlm_solver.tuning as tuning

    monkeypatch.setattr(
        tuning,
        "probe_response",
        lambda *a, **kw: dict(
            native_range=[-2, 1],
            rows=[
                dict(lam=-1.8, top_rq=[0.5], top_diag_share=[0.1]),
                dict(lam=-1.0, top_rq=[2.0], top_diag_share=[0.2]),
                dict(lam=0.2, top_rq=[3.0], top_diag_share=[0.6]),
            ],
        ),
    )
    a, _ = tiny_adapter()
    autotune(
        a,
        scorer=score,
        scorer_id="test",
        model_id="test",
        length=6,
        num_inference_steps=(4,),
        candidates_per_budget=3,
        samples_per_candidate=2,
        validation_samples=2,
        entropy_min=0,
        calibration=options(),
        search_space=space(),
        output_dir=tmp_path,
    )
    windows = json.loads((tmp_path / "calibration/windows.json").read_text())
    assert windows["0.5"][0] != windows["1.0"][0]


def test_scorer_keeps_internal_token_protocol():
    class Tok:
        def decode(self, ids, **kw):
            assert kw["skip_special_tokens"]
            return "decoded"

        def __call__(self, text, **kw):
            return {"input_ids": [1, 2, 1, 2]}

    class LM:
        def __call__(self, x):
            from types import SimpleNamespace

            return SimpleNamespace(logits=torch.zeros(1, len(x[0]), 3))

    scorer = TokenScorer("unused", dataset="internal", device="cpu")
    scorer.lm, scorer.tokenizer, scorer.source_tok = LM(), Tok(), Tok()
    metrics = scorer(torch.tensor([[99, 99, 99, 99]]))
    assert metrics["gen_ppl"] == pytest.approx(3)
    assert metrics["entropy"] == pytest.approx(np.log(2))


def test_shared_calibration_reused_across_searches(tmp_path):
    a, _ = tiny_adapter()
    cache = tmp_path / "shared"
    search(a, tmp_path / "first", calibration_dir=cache)
    events = []
    search(a, tmp_path / "second", calibration_dir=cache, progress=events.append)
    assert {e["name"] for e in events if e["stage"] == "cached"} == {"priors", "composition"}
    assert not any(e["stage"] == "calibration" for e in events)


def test_cli_uses_exported_tail_grid(tmp_path, monkeypatch):
    from cdlm_solver import cli

    a, calls = tiny_adapter()
    params = dict(
        lead=0.5, temperature=0.6, withdrawal=0.5, copy_scale=1.0, tail_fraction=0.25, tail_eta=0.5
    )
    recipe = build_recipe(
        params,
        8,
        {0.5: (-1.5, 0.2)},
        1.0,
        {},
        SamplingPrior(probabilities=torch.ones(5) / 5),
        self_conditioning=True,
    )
    recipe.save(tmp_path / "recipe")
    monkeypatch.setattr(cli, "load_adapter", lambda *args: a)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cdlm-sample",
            "--model",
            "lf_owt",
            "--device",
            "cpu",
            "--recipe",
            str(tmp_path / "recipe"),
            "--samples",
            "3",
            "--batch-size",
            "2",
            "--seed",
            "42",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    cli.main()
    metadata = json.loads((tmp_path / "out/generation.json").read_text())
    assert metadata["steps"] == 8
    assert metadata["timesteps"] == recipe.timesteps
    assert len(calls) == 16
    actual = torch.load(tmp_path / "out/tokens.pt", weights_only=True)
    expected = torch.cat(
        [
            recipe.sample(a, a.noise(2, 6, 42), seed=42),
            recipe.sample(a, a.noise(1, 6, 42, 2), seed=44),
        ]
    )
    torch.testing.assert_close(actual, expected)


def test_cli_rejects_mismatched_recipe_budget_before_model_load(tmp_path, monkeypatch):
    from cdlm_solver import cli

    params = dict(
        lead=0.5, temperature=0.6, withdrawal=0.5, copy_scale=1.0, tail_fraction=0.0, tail_eta=0.0
    )
    recipe = build_recipe(
        params,
        8,
        {0.5: (-1.5, 0.2)},
        1.0,
        {},
        SamplingPrior(probabilities=torch.ones(5) / 5),
        self_conditioning=False,
    )
    recipe.save(tmp_path / "recipe")

    def should_not_load(*args):
        pytest.fail("model should not be loaded for an incompatible budget")

    monkeypatch.setattr(cli, "load_adapter", should_not_load)
    monkeypatch.setattr(
        "sys.argv",
        [
            "cdlm-sample",
            "--model",
            "lf_owt",
            "--steps",
            "16",
            "--recipe",
            str(tmp_path / "recipe"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()


def test_full_precision_probe_restores_model_after_exception():
    from types import SimpleNamespace
    from cdlm_solver.models import _fp32_context

    class Model:
        def forward(self, x):
            autocast_enabled = True
            with torch.autocast(
                device_type="cpu",
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                return x @ x

    model = Model()
    owner = SimpleNamespace()
    original = model.forward
    x = torch.eye(3)
    assert model.forward(x).dtype == torch.bfloat16
    with pytest.raises(RuntimeError, match="stop"):
        with _fp32_context(
            model, "forward", "enabled=autocast_enabled,", enabled=True, owner=owner
        ):
            assert model.forward(x).dtype == torch.float32
            assert owner._probing_fp32
            raise RuntimeError("stop")
    assert model.forward == original
    assert not owner._probing_fp32
    assert model.forward(x).dtype == torch.bfloat16
