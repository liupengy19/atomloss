"""atomloss.decoders.tune and ``atomloss tune``: fixed-shot objective, Nelder–Mead run, outputs."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import sys
import tomllib
import warnings
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tomli_w

import atomloss
from atomloss.circuits import build_circuit
from atomloss.cli import build_parser, main, tune as cli_tune
from atomloss.config import Config, config_hash, load_config, save_config
from atomloss.config.decoders import EnvelopeMatchingConfig
from atomloss.config.spec import SPEC_SCHEMA, expand, spec_from_dict
from atomloss.decoders import tune as tuning
from atomloss.decoders.envelope_matching import PreparedEnvelopeMatching, prepare
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.tune import (
    NO_LOSS_NOTE,
    TUNE_LOOP,
    TUNE_SCHEMA,
    WEIGHTS_SCHEMA,
    Evaluation,
    NelderMead,
    Objective,
    PointTuning,
    TuneResult,
    ValuesPlan,
    dump_values,
    plan_values,
    tune,
    tune_settings,
    tuning_batches,
    values_document,
    weights_table,
    with_weights,
)
from atomloss.sim.seeds import block_seed

RAW: dict[str, Any] = {
    "schema": "atomloss/1",
    "code": {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
    "noise": {
        "reset": 0.5,
        "gate1": 0.5,
        "gate2": 0.5,
        "measure": 0.5,
        "idle_pauli": 0.5,
        "loss": 0.25,
        "idle_loss": 0.25,
        "herald_flip": 0.25,
    },
    "sweep": {"distances": [3], "p": [0.02, 0.03]},
    "sampling": {"seed": 7, "block_patterns": 64},
    "decoders": {
        "em": {"type": "envelope_matching", "detectors": ["Z_0"], "weights": {"d5": [0.3, 0.3]}},
        "naive": {"type": "naive_matching", "detectors": ["Z_0"]},
    },
}


@cache
def cfg() -> Config:
    return load_config(RAW)


def tagged(**tags: str) -> Config:
    return load_config({**RAW, "meta": {"tags": tags}})


@cache
def point_state() -> tuple[PreparedEnvelopeMatching, Any]:
    c = cfg()
    pt = c.points()[1]
    bundle = build_circuit(c.circuit_spec(), pt.d, pt.noise)
    dcfg = c.decoders["em"]
    assert isinstance(dcfg, EnvelopeMatchingConfig)
    problem = LossProblem.build(bundle, dcfg.detectors, dcfg.observable)
    return prepare(problem, dcfg), (pt, bundle)


def test_tuning_shots_are_fixed_and_separate_from_runs() -> None:
    _, (pt, bundle) = point_state()
    a = tuning_batches(cfg(), pt, bundle, 150, seed=7)
    b = tuning_batches(cfg(), pt, bundle, 150, seed=7)
    assert [x.n_patterns for x in a] == [64, 64, 22]  # block_patterns = 64, m = 1
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.det, y.det)
        np.testing.assert_array_equal(x.herald, y.herald)
    c = tuning_batches(cfg(), pt, bundle, 150, seed=8)
    assert not np.array_equal(a[0].det, c[0].det)
    run_seeds = {block_seed(7, pt.d, pt.p, k, 0) for k in range(100)}
    assert block_seed(7, pt.d, pt.p, TUNE_LOOP, 0) not in run_seeds


def test_objective_is_deterministic() -> None:
    prepared, (pt, bundle) = point_state()
    batches = tuning_batches(cfg(), pt, bundle, 300, seed=7)
    with Objective(prepared, batches) as serial:
        first = serial.errors(0.1, 0.5)
        assert serial.errors(0.1, 0.5) == first and len(serial.evaluations) == 1  # memoised
        other = serial.errors(0.4, 0.2)
        assert serial(np.array([0.4, 0.2])) == other / 300
    with Objective(prepared, tuning_batches(cfg(), pt, bundle, 300, seed=7), workers=3) as pool:
        assert pool.workers == 3
        assert pool.errors(0.1, 0.5) == first
        assert pool.errors(0.4, 0.2) == other
    direct = sum(
        int(np.count_nonzero(prepared.open().decode(b).pred != b.obs_bool()[:, 0])) for b in batches
    )
    assert direct == first


def test_tiny_tune_run() -> None:
    method = NelderMead(maxfev=12)
    result = tune(cfg(), "em", points=cfg().points()[:1], shots=300, workers=2, method=method)
    (pt,) = result.points
    lo, hi = method.bounds
    assert all(lo <= w <= hi for w in pt.weights)
    assert pt.shots == 300 and 1 <= len(pt.evaluations) <= method.maxfev + 1
    assert pt.errors == min(e.errors for e in pt.evaluations) <= pt.start_errors
    assert pt.evaluations[0] == Evaluation(0.1, 0.5, pt.start_errors)
    assert result.weights() == {3: pt.weights} and result.seed == 7
    again = tune(cfg(), "em", points=cfg().points()[:1], shots=300, workers=1, method=method)
    assert again.points[0].evaluations == pt.evaluations  # same shots, same path


def test_points_without_loss_are_not_searched() -> None:
    raw = copy.deepcopy(RAW)
    raw["noise"].update(loss=0.0, idle_loss=0.0, herald_flip=0.0)
    lossless = load_config(raw)
    method = NelderMead(maxfev=12)
    result = tune(lossless, "em", points=lossless.points()[:1], shots=200, workers=2, method=method)
    (pt,) = result.points
    assert pt.note == NO_LOSS_NOTE and pt.weights == method.x0
    assert pt.evaluations == (Evaluation(0.1, 0.5, pt.errors),) and pt.errors == pt.start_errors
    assert pt.errors > 0  # Pauli noise only: the start point is still evaluated
    assert result.weights() == {}  # no weights: the config keeps its empty table
    printed = cli_tune.summary(result)
    assert NO_LOSS_NOTE in printed and printed.endswith("[decoders.em] weights = {}")
    (searched,) = tune(cfg(), "em", points=cfg().points()[:1], shots=200, method=method).points
    assert searched.note == "" and len(searched.evaluations) > 1
    gridded = NelderMead(maxfev=12, grid=((0.0, 0.3), (0.2, 0.4)))
    (pt,) = tune(lossless, "em", points=lossless.points()[:1], shots=200, method=gridded).points
    assert pt.note == NO_LOSS_NOTE and len(pt.evaluations) == 1  # no prescan either


def test_cli_writes_no_weights_without_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    raw = copy.deepcopy(RAW)
    raw["noise"].update(loss=0.0, idle_loss=0.0, herald_flip=0.0)
    path = tmp_path / "lossless.toml"
    save_config(load_config(raw), path)
    before = path.read_text()
    common = ["tune", str(path), "--decoder", "em", "--shots", "100", "--workers", "1"]
    assert main([*common, "--points", "p=0", "--write-config"]) == 0
    assert "no weights to write" in capsys.readouterr().err and path.read_text() == before
    values = tmp_path / "values.toml"
    assert main([*common, "--values-out", str(values)]) == 0
    doc = tomllib.loads(values.read_text())
    assert doc["complete"] is True and doc["weights"] == {}
    assert {pt["note"] for pt in doc["points"]} == {NO_LOSS_NOTE}


def test_done_points_are_kept() -> None:
    method = NelderMead(maxfev=4)
    first = tune(cfg(), "em", points=cfg().points()[:1], shots=200, method=method).points[0]
    seen: list[PointTuning] = []
    result = tune(cfg(), "em", shots=200, method=method, on_point=seen.append, done=[first])
    assert result.points[0] is first and [pt.p_index for pt in seen] == [1]
    assert result.points[1] == seen[0] and result.settings() == tune_settings(200, 7, method)


def test_tune_rejects_other_decoders() -> None:
    with pytest.raises(ValueError, match="not envelope_matching"):
        tune(cfg(), "naive", shots=10)
    with pytest.raises(ValueError, match="no decoder"):
        tune(cfg(), "nope", shots=10)
    with pytest.raises(ValueError, match="bounds"):
        NelderMead(bounds=(0.5, 0.1))


def test_nelder_mead_start_step_bounds_and_grid() -> None:
    default = NelderMead()
    assert NelderMead.around(default.x0) == default  # the default simplex is a step of 0.1
    assert NelderMead.around((0.1, 0.5), (0.1, 0.1), bounds=(0.0, 0.8), maxfev=100) == default
    assert default.simplex_at(default.x0) == default.initial_simplex
    assert default.grid_points == () and "grid" not in tune_settings(200, 7, default)["method"]
    # Moved along with the start; an offset that would leave the bounds is mirrored.
    np.testing.assert_allclose(default.simplex_at((0.3, 0.2)), [[0.3, 0.2], [0.4, 0.2], [0.3, 0.3]])
    np.testing.assert_allclose(
        default.simplex_at((0.75, 0.8)), [[0.75, 0.8], [0.65, 0.8], [0.75, 0.7]]
    )
    edge = NelderMead.around((0.75, 0.0), (0.1, 0.2), bounds=(0.0, 0.8))
    np.testing.assert_allclose(edge.initial_simplex, [[0.75, 0.0], [0.65, 0.0], [0.75, 0.2]])
    assert edge.simplex_at(edge.x0) == edge.initial_simplex
    grid = NelderMead(grid=((0.0, 0.2), (0.1, 0.3, 0.5)))
    assert grid.grid_points == tuple((t, s) for t in (0.0, 0.2) for s in (0.1, 0.3, 0.5))
    assert tune_settings(200, 7, grid)["method"]["grid"] == [[0.0, 0.2], [0.1, 0.3, 0.5]]
    for kw, match in [
        ({"x0": (0.9, 0.5)}, "must lie within the bounds"),
        ({"bounds": (0.0, 0.3)}, "must lie within the bounds"),
        ({"grid": ((0.1,), ())}, "or neither"),
        ({"grid": ((0.1,), (0.9,))}, "grid values must lie within the bounds"),
    ]:
        with pytest.raises(ValueError, match=match):
            NelderMead(**kw)
    with pytest.raises(ValueError, match="step must be positive"):
        NelderMead.around((0.1, 0.5), (0.0, 0.1))


def test_grid_prescan_starts_the_search_at_its_best_point() -> None:
    method = NelderMead(maxfev=6, grid=((0.0, 0.4), (0.2, 0.6)))
    result = tune(cfg(), "em", points=cfg().points()[:1], shots=300, workers=2, method=method)
    (pt,) = result.points
    evals = pt.evaluations
    assert evals[0] == Evaluation(0.1, 0.5, pt.start_errors)  # the start comes first
    assert [(e.w_time, e.w_space) for e in evals[1:5]] == list(method.grid_points)
    first = min(evals[:5], key=lambda e: e.errors)
    seen = {(e.w_time, e.w_space) for e in evals[:5]}
    simplex = method.simplex_at((first.w_time, first.w_space))
    new = [v for v in simplex if v not in seen]  # Nelder-Mead evaluates its simplex first
    assert [(e.w_time, e.w_space) for e in evals[5 : 5 + len(new)]] == new
    assert pt.errors <= first.errors and len(evals) <= 5 + method.maxfev
    assert result.settings()["method"]["grid"] == [[0.0, 0.4], [0.2, 0.6]]
    again = tune(cfg(), "em", points=cfg().points()[:1], shots=300, workers=1, method=method)
    assert again.points[0].evaluations == evals  # same shots, same path


def tuned(p_index: int, w: tuple[float, float] = (0.2, 0.4)) -> PointTuning:
    """A tuned point of cfg() with two evaluations."""
    pt = cfg().points()[p_index]
    return PointTuning(
        d=pt.d,
        p=pt.p,
        p_index=pt.p_index,
        shots=200,
        weights=w,
        errors=5,
        start_errors=7,
        evaluations=(Evaluation(0.1, 0.5, 7), Evaluation(*w, 5)),
        seconds=1.25,
    )


METHOD = NelderMead(maxfev=4)


def values_doc(
    points: list[PointTuning],
    *,
    config: Config | None = None,
    label: str = "em",
    complete: bool = True,
    path: str = "c.toml",
) -> dict[str, Any]:
    """A values document (through TOML) of a tuning of ``config`` (default cfg())."""
    result = TuneResult(label, 7, tuple(points), shots=200, method=METHOD)
    doc = values_document(result, config or cfg(), config=path, complete=complete)
    text = dump_values(doc)
    assert tomllib.loads(text) == tomllib.loads(tomli_w.dumps(doc))
    return tomllib.loads(text)


def point(d: int, p: float, w: tuple[float, float]) -> PointTuning:
    return PointTuning(
        d=d,
        p=p,
        p_index=0,
        shots=10,
        weights=w,
        errors=1,
        start_errors=2,
        evaluations=(),
        seconds=0.0,
    )


def test_weights_are_medians_per_distance() -> None:
    result = TuneResult(
        label="em",
        seed=1,
        points=(
            point(5, 0.01, (0.1, 0.5)),
            point(5, 0.02, (0.3, 0.2)),
            point(5, 0.03, (0.2, 0.7)),
            point(3, 0.01, (0.0, 0.8)),
            point(3, 0.02, (0.2, 0.6)),
            # Points without loss give no weights.
            dataclasses.replace(point(3, 0.0, (0.9, 0.9)), note=NO_LOSS_NOTE),
            dataclasses.replace(point(7, 0.01, (0.1, 0.5)), note=NO_LOSS_NOTE),
        ),
    )
    assert result.weights() == {3: (0.1, 0.7), 5: (0.2, 0.5)}


def test_with_weights_and_values_document(tmp_path: Path) -> None:
    result = TuneResult(label="em", seed=7, points=(point(3, 0.02, (0.25, 0.55)),))
    new = with_weights(cfg(), "em", result.weights())
    em = new.decoders["em"]
    assert isinstance(em, EnvelopeMatchingConfig)
    assert dict(em.weights) == {3: (0.25, 0.55), 5: (0.3, 0.3)}
    path = tmp_path / "c.toml"
    save_config(new, path)
    assert load_config(path).decoders["em"].to_dict() == em.to_dict()


def test_values_document() -> None:
    points = [tuned(0), tuned(1, (0.3, 0.6))]
    doc = values_doc(points, config=tagged(search="demo", variant="mid_swap"), complete=False)
    assert doc["schema"] == TUNE_SCHEMA and doc["atomloss"] == atomloss.__version__
    assert doc["config"] == "c.toml" and doc["config_hash"] == config_hash(cfg())
    assert doc["decoder"] == "em" and doc["complete"] is False
    assert doc["tags"] == {"search": "demo", "variant": "mid_swap"}
    assert doc["settings"] == {
        "shots": 200,
        "seed": 7,
        "maxfev": 4,
        "method": {
            "x0": [0.1, 0.5],
            "initial_simplex": [[0.1, 0.5], [0.2, 0.5], [0.1, 0.6]],
            "bounds": [0.0, 0.8],
            "adaptive": True,
        },
    }
    assert doc["weights"] == {"d3": [0.25, 0.5]}  # medians over the two p
    first = doc["points"][0]
    assert first["w_time"] == 0.2 and first["errors"] == 5 and first["evaluations"] == 2
    assert first["trace"] == [[0.1, 0.5, 7], [0.2, 0.4, 5]] and "note" not in first
    assert [PointTuning.from_dict(p) for p in doc["points"]] == points
    noted = dataclasses.replace(tuned(0), note=NO_LOSS_NOTE)
    assert PointTuning.from_dict(values_doc([noted])["points"][0]) == noted


def write_values(path: Path, points: list[PointTuning], **kw: Any) -> None:
    path.write_text(tomli_w.dumps(values_doc(points, **kw)))


def test_plan_values(tmp_path: Path) -> None:
    path = tmp_path / "v.toml"
    settings = tune_settings(200, 7, METHOD)
    every = cfg().points()

    def plan(points: tuple[Any, ...] = every, **kw: Any) -> tuple[str, str, int]:
        found = plan_values(path, cfg(), "em", kw.pop("settings", settings), points, **kw)
        return found.action, found.reason, len(found.done)

    def kept(points: tuple[Any, ...] = every, **kw: Any) -> tuple[PointTuning, ...]:
        return plan_values(path, cfg(), "em", settings, points, **kw).kept

    assert plan() == ("new", "", 0)
    write_values(path, [tuned(0)], complete=False)
    assert plan() == ("resume", "1 of 2 points tuned", 1)
    assert plan_values(path, cfg(), "em", settings, every).done == (tuned(0),)
    write_values(path, [tuned(0), tuned(1)])
    assert plan() == ("skip", "complete", 2) and kept() == ()
    assert plan(skip_existing=False)[0] == "retune"
    # Tuned points outside the selection are kept (written back), whatever the action.
    assert plan(every[1:]) == ("skip", "complete", 1) and kept(every[1:]) == (tuned(0),)
    assert kept(every[1:], skip_existing=False) == (tuned(0),)
    write_values(path, [tuned(1)])  # complete for the selection p=1 only
    assert plan()[:2] == ("resume", "1 of 2 points tuned")
    assert plan(every[1:])[0] == "skip"
    assert plan(every[:1]) == (
        "resume",
        "0 of 1 points tuned, 1 more outside the selection kept",
        0,
    )
    assert kept(every[:1]) == (tuned(1),)
    assert plan(settings=tune_settings(300, 7, METHOD))[:2] == (
        "retune",
        "of other settings (shots, seed or optimiser)",
    )
    write_values(path, [tuned(1)], label="em2")
    assert plan()[:2] == ("retune", "tuned decoder 'em2', not 'em'")
    other = load_config({**RAW, "sampling": {"seed": 8, "block_patterns": 64}})
    write_values(path, [tuned(1)], config=other)
    assert plan()[:2] == ("retune", "of another config (config_hash differs)")
    write_values(path, [tuned(1), dataclasses.replace(tuned(0), d=9)])
    assert plan()[:2] == ("retune", "malformed values file: no point d=9 p_index=0")
    path.write_text(f'schema = "{TUNE_SCHEMA}"\npoints = [{{ d = 3 }}]\n')
    assert plan()[0] == "retune" and "malformed" in plan()[1]
    # Anything but a values file is never overwritten.
    for text, match in [
        ("points = [", "is not a values file \\(not TOML"),
        ('schema = "atomloss/1"\n', "is not a values file \\(schema 'atomloss/1'\\)"),
        ("", "is not a values file \\(schema None\\)"),
    ]:
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            plan()


KEYS = ["search", "variant", "composition"]


def test_weights_table() -> None:
    swap = tagged(search="near", variant="swap", composition="p0.5_l0.5")
    mid = tagged(search="near", variant="mid_swap", composition="p0.5_l0.5")
    a = values_doc([tuned(0)], config=swap, path="a.toml")
    b = values_doc([tuned(1, (0.4, 0.6)), tuned(0)], config=mid, path="b.toml")
    text = weights_table([a, b], KEYS)
    assert text == weights_table([b, a], KEYS)  # sorted by key: deterministic
    assert text.startswith("# Envelope-Matching weights") and '[near.swap."p0.5_l0.5"]' in text
    table = tomllib.loads(text)
    assert table["schema"] == WEIGHTS_SCHEMA and table["keys"] == KEYS
    assert table["near"]["swap"]["p0.5_l0.5"] == {
        "config_hash": config_hash(cfg()),
        "d3": {
            "w_time": 0.2,
            "w_space": 0.4,
            "p": 0.02,
            "shots": 200,
            "errors": 5,
            "start_errors": 7,
            "evaluations": 2,
        },
    }
    several = table["near"]["mid_swap"]["p0.5_l0.5"]["d3"]  # two p: medians, lists in p order
    assert (several["w_time"], several["w_space"]) == (0.30000000000000004, 0.5)
    assert several["p"] == [0.02, 0.03] and several["evaluations"] == [2, 2]
    assert tomllib.loads(weights_table([], KEYS)) == {"schema": WEIGHTS_SCHEMA, "keys": KEYS}
    # Points without loss give no weights: a distance with none of loss has no entry.
    noted = [dataclasses.replace(tuned(i, (0.9, 0.9)), note=NO_LOSS_NOTE) for i in (0, 1)]
    mixed = values_doc([tuned(0), noted[1]], config=swap)
    lossless = values_doc(noted, config=mid)
    table = tomllib.loads(weights_table([mixed, lossless], KEYS))["near"]
    assert table["swap"]["p0.5_l0.5"]["d3"]["p"] == 0.02  # the point with loss only
    assert table["mid_swap"]["p0.5_l0.5"] == {"config_hash": config_hash(cfg())}


@pytest.mark.parametrize(
    ("case", "keys", "match"),
    [
        ("foreign", KEYS, "not a values document"),
        ("incomplete", KEYS, "incomplete tuning"),
        ("one", ["search", "nope"], "no tag 'nope' in meta.tags"),
        ("twice", KEYS, "have the same key"),
        ("schema", KEYS, "clashes with the table header"),
        ("one", [], "at least one key"),
    ],
)
def test_weights_table_errors(case: str, keys: list[str], match: str) -> None:
    tags = {"search": "near", "variant": "swap", "composition": "p0.5_l0.5"}
    one = values_doc([tuned(0)], config=tagged(**tags))
    cases: dict[str, list[dict[str, Any]]] = {
        "foreign": [{"tags": tags}],
        "incomplete": [values_doc([tuned(0)], config=tagged(**tags), complete=False)],
        "one": [one],
        "twice": [one, one],
        "schema": [values_doc([tuned(0)], config=tagged(**{**tags, "search": "schema"}))],
    }
    with pytest.raises(ValueError, match=match):
        weights_table(cases[case], keys)


def test_weights_table_feeds_an_optional_spec_lookup(tmp_path: Path) -> None:
    """weights_table -> per-distance optional lookup -> the generated config's weights (none for
    a config tuned without loss)."""
    doc = values_doc([tuned(0, (0.25, 0.45))], config=tagged(variant="swap"))
    lossless = dataclasses.replace(tuned(0), note=NO_LOSS_NOTE)
    other = values_doc([lossless], config=tagged(variant="mid_swap"))
    (tmp_path / "w.toml").write_text(weights_table([doc, other], ["variant"]))
    em = {"type": "envelope_matching", "detectors": ["Z_0"]}
    em["weights"] = {
        "lookup": "w",
        "key": ["{variant}", "d{d}"],
        "select": ["w_time", "w_space"],
        "per_distance": True,
        "optional": True,
    }
    order = {"x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]}
    raw = {
        "schema": SPEC_SCHEMA,
        "out": "c/{variant}.toml",
        "tables": {"w": "w.toml"},
        "base": {
            "noise": RAW["noise"],
            "sweep": {"distances": [3, 5], "p": [0.02]},
            "sampling": {"seed": 7},
            "decoders": {"em": em},
        },
        "axes": {
            "variant": {
                "swap": {"code": {"variant": "SWAP", **order}},
                "mid_swap": {"code": {"variant": "MIDSWAP", **order}},
            }
        },
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = dict(expand(spec_from_dict(raw, name="demo", root=tmp_path)))
        for rel, generated in out.items():
            save_config(generated, tmp_path / rel)
            loaded = load_config(tmp_path / rel).decoders["em"]
            assert isinstance(loaded, EnvelopeMatchingConfig)
            expected = {3: (0.25, 0.45)} if rel == "c/swap.toml" else {}
            assert dict(loaded.weights) == expected


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "tiny.toml"
    save_config(cfg(), path)
    common = ["tune", str(path), "--decoder", "em", "--shots", "200", "--maxfev", "4"]
    out = tmp_path / "values.toml"
    assert main([*common, "--workers", "1", "--points", "p=1", "--values-out", str(out)]) == 0
    doc = tomllib.loads(out.read_text())
    assert [p["p"] for p in doc["points"]] == [0.03] and set(doc["weights"]) == {"d3"}
    printed = capsys.readouterr().out
    assert "[decoders.em] weights = { d3 = [" in printed
    assert doc["complete"] is True and doc["config"] == str(path)

    # Same config and settings: complete -> skipped, more points -> resumed.
    assert main([*common, "--points", "p=1", "--values-out", str(out)]) == 0
    assert "complete; nothing to tune" in capsys.readouterr().out
    assert tomllib.loads(out.read_text()) == doc
    assert main([*common, "--workers", "1", "--values-out", str(out)]) == 0
    assert "1 of 2 points tuned" in capsys.readouterr().err
    resumed = tomllib.loads(out.read_text())
    assert [p["p_index"] for p in resumed["points"]] == [0, 1]
    assert resumed["points"][1] == doc["points"][0] and resumed["complete"] is True
    # Other settings: tuned afresh.
    again = [*common[:-1], "3", "--workers", "1", "--points", "p=0", "--values-out", str(out)]
    assert main(again) == 0
    assert "of other settings" in capsys.readouterr().err
    first = tomllib.loads(out.read_text())
    assert first["settings"]["maxfev"] == 3 and [p["p_index"] for p in first["points"]] == [0]
    # A rerun with other --points keeps the tuned points outside its selection.
    narrow = [*again[:-4], "--values-out", str(out), "--points"]
    assert main([*narrow, "p=1"]) == 0
    assert "0 of 1 points tuned, 1 more outside the selection kept" in capsys.readouterr().err
    merged = tomllib.loads(out.read_text())
    assert [p["p_index"] for p in merged["points"]] == [0, 1] and merged["complete"] is True
    assert merged["points"][0] == first["points"][0] and set(merged["weights"]) == {"d3"}
    assert main(narrow[:-1]) == 0
    assert "complete; nothing to tune" in capsys.readouterr().out

    assert main([*common, "--workers", "2", "--write-config"]) == 0
    em = load_config(path).decoders["em"]
    assert isinstance(em, EnvelopeMatchingConfig) and set(em.weights) == {3, 5}
    assert main(["tune", str(path), "--decoder", "naive"]) == 3
    assert main(["tune", str(path), "--decoder", "em", "--points", "d=5"]) == 3
    assert main(["tune", str(tmp_path / "missing.toml"), "--decoder", "em"]) == 3


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["--shots", "0"], "--shots and --maxfev must be >= 1"),
        (["--jobs", "0", "--values-dir", "v"], "--jobs must be >= 1"),
        (["--jobs", "2"], "--jobs needs --values-dir"),
        (["--configs-root", "c"], "--configs-root needs --values-dir"),
        (["--table", "t.toml", "--values-out", "v.toml"], "--table and --table-keys go together"),
        (["--table", "t.toml", "--table-keys", "variant"], "use --values-dir or --values-out"),
        (["--values-out", "v.toml", "--table-keys", ","], "go together"),
        (["--values-dir", "v", "--table", "t", "--table-keys", ","], "distinct tag names"),
        (["--collect-only"], "--collect-only needs --table"),
        (["--workers", "-1"], "workers must be >= 1"),
        (["--bounds", "0.5", "0.1"], "bounds must satisfy 0 <= lo < hi"),
        (["--bounds", "0", "0.3"], "the start (0.1, 0.5) must lie within the bounds"),
        (["--start", "0.9", "0.5"], "the start (0.9, 0.5) must lie within the bounds"),
        (["--grid-time", "0,0.9"], "grid values must lie within the bounds"),
        (["--step", "0", "0.1"], "the simplex step must be positive"),
        (["--values-dir", "v", "--table", "t", "--table-keys", "variant"], "no tag 'variant'"),
        (["--values-dir", "v", "--configs-root", "elsewhere", "--dry-run"], ""),
    ],
)
def test_cli_option_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], match: str
) -> None:
    path = tmp_path / "tiny.toml"
    save_config(cfg(), path)
    code = main(["tune", str(path), "--decoder", "em", *extra])
    err = capsys.readouterr().err
    if match:
        assert code == 3 and match in err
    else:  # a config outside --configs-root maps to DIR/<stem>.toml, with a note
        assert code == 0 and "outside the configs root elsewhere" in err
        assert f"writing its values file to {Path('v', 'tiny.toml')}" in err


def test_cli_several_configs_need_a_values_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("a", "b"):
        save_config(tagged(variant="swap"), tmp_path / "configs" / f"{name}.toml")
    root = str(tmp_path / "configs")
    assert main(["tune", root, "--decoder", "em"]) == 3
    assert "tuning several configs needs --values-dir" in capsys.readouterr().err
    values = str(tmp_path / "values")
    common = ["tune", root, "--decoder", "em", "--values-dir", values, "--configs-root", root]
    assert main([*common, "--table", "t.toml", "--table-keys", "variant", "--dry-run"]) == 3
    assert "same --table-keys tags ['swap']" in capsys.readouterr().err
    assert main([*common, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "tune: 2 configs: 2 new" in out and f"-> {values}/a.toml (2 points)" in out


def test_cli_overwrites_only_its_own_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A values path or --table that is an input config, or an existing file that is not a values
    file / weights table, is a config error; so is an input without configs. Nothing is written."""
    monkeypatch.chdir(tmp_path)
    a, xa = Path("configs", "a.toml"), Path("configs", "x", "a.toml")
    save_config(tagged(variant="a"), a)
    save_config(tagged(variant="b"), xa)
    Path("foreign.toml").write_text('schema = "atomloss/1"\n')
    Path("junk.toml").write_text("points = [\n")
    Path("empty.txt").write_text("# no config\n\n")
    files = {p: p.read_bytes() for p in Path().rglob("*") if p.is_file()}
    one = ["tune", str(a), "--decoder", "em"]
    table = ["--values-out", "v.toml", "--table-keys", "variant", "--table"]
    cases = [
        ([*one, "--values-out", str(a)], f"the values file {a} is the config itself"),
        ([*one, "--values-dir", "configs"], f"the values file {a} is the config itself"),
        (
            ["tune", "configs", "--decoder", "em", "--values-dir", "configs/x"],
            f"is the config {xa}",
        ),
        ([*one, "--values-out", "foreign.toml"], "not a values file (schema 'atomloss/1')"),
        ([*one, "--values-out", "junk.toml"], "junk.toml exists and is not a values file (not"),
        ([*one, *table, str(a)], f"--table {a} is an input config"),
        ([*one, *table, "v.toml"], "--table v.toml is a values file"),
        ([*one, *table, "foreign.toml"], "foreign.toml exists and is not a weights table"),
        (["tune", "empty.txt", "--decoder", "em"], "empty.txt: no config to tune"),
        (["tune", "empty.txt", "--decoder", "em", "--values-dir", "v"], "no config to tune"),
    ]
    for argv, match in cases:
        assert main(argv) == 3, argv
        assert match in capsys.readouterr().err, argv
    assert {p: p.read_bytes() for p in Path().rglob("*") if p.is_file()} == files


def test_cli_resumes_an_interrupted_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The values file is rewritten after every point, so a rerun tunes only the rest."""
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    path, out = tmp_path / "tiny.toml", tmp_path / "values.toml"
    save_config(cfg(), path)
    argv = ["tune", str(path), "--decoder", "em", "--shots", "200", "--maxfev", "4"]
    argv += ["--workers", "1", "--values-out", str(out)]
    tune_point = tuning.tune_point
    calls: list[int] = []

    def interrupted(*args: Any, **kw: Any) -> PointTuning:
        calls.append(args[2].p_index)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return tune_point(*args, **kw)

    monkeypatch.setattr(tuning, "tune_point", interrupted)
    assert main(argv) == 130
    partial = tomllib.loads(out.read_text())
    assert partial["complete"] is False and [p["p_index"] for p in partial["points"]] == [0]
    calls.clear()
    assert main(argv) == 0 and calls == [1]
    assert "1 of 2 points tuned" in capsys.readouterr().err
    done = tomllib.loads(out.read_text())
    assert done["complete"] is True and done["points"][0] == partial["points"][0]
    assert [p["p_index"] for p in done["points"]] == [0, 1]


def test_cli_reports_failed_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "configs"
    for name in ("a", "b"):
        save_config(tagged(variant=name), root / f"{name}.toml")
    fail = [sys.executable, "-c", "import sys; print('boom'); sys.exit(5)"]
    monkeypatch.setattr(cli_tune, "_command", lambda job, args, workers: fail)
    values = tmp_path / "values"
    argv = ["tune", str(root), "--decoder", "em", "--values-dir", str(values)]
    argv += ["--configs-root", str(root), "--jobs", "2", "--table", str(tmp_path / "w.toml")]
    assert main([*argv, "--table-keys", "variant"]) == 2
    out = capsys.readouterr().out
    assert "tune: 0 done, 2 failed" in out and out.count("failed (exit 5)") == 2
    assert "wrote " + str(tmp_path / "w.toml") + ": 0 of 2 configs" in out
    assert (values / "a.log").read_text().endswith("boom\n")


def test_cli_defaults_match_the_library() -> None:
    assert cli_tune.DEFAULT_SHOTS == tuning.DEFAULT_SHOTS
    assert cli_tune.MAX_WORKERS == tuning.MAX_WORKERS
    assert NelderMead().maxfev == cli_tune.DEFAULT_MAXFEV
    assert NelderMead().x0 == cli_tune.DEFAULT_START
    assert NelderMead().bounds == cli_tune.DEFAULT_BOUNDS
    assert tuning.DEFAULT_STEP == cli_tune.DEFAULT_STEP


def cli_args(*extra: str) -> argparse.Namespace:
    return build_parser().parse_args(["tune", "c.toml", "--decoder", "em", *extra])


def test_cli_optimiser_options() -> None:
    assert cli_tune._method(cli_args()) == NelderMead()  # the defaults: the library's search
    spelled = cli_args("--start", "0.1", "0.5", "--step", "0.1", "0.1", "--bounds", "0", "0.8")
    assert cli_tune._method(spelled) == NelderMead()
    assert tune_settings(1, 2, cli_tune._method(spelled)) == tune_settings(1, 2, NelderMead())
    full = cli_args(
        *("--start", "0.05", "0.2", "--step", "0.02", "0.05", "--bounds", "0", "1"),
        *("--maxfev", "7", "--grid-time", "0,0.1", "--grid-space", "0.1, 0.2,0.3"),
    )
    assert cli_tune._method(full) == NelderMead.around(
        (0.05, 0.2), (0.02, 0.05), bounds=(0.0, 1.0), maxfev=7, grid=((0.0, 0.1), (0.1, 0.2, 0.3))
    )
    # One axis alone: a line through the start.
    assert cli_tune._method(cli_args("--grid-space", "0.1,0.2")).grid == ((0.1,), (0.1, 0.2))
    line = cli_args("--start", "0.05", "0.3", "--grid-time", "0,0.2")
    assert cli_tune._method(line).grid == ((0.0, 0.2), (0.3,))
    with pytest.raises(SystemExit):
        cli_args("--grid-time", "0,x")
    # The --values-dir processes run the same search.
    job = cli_tune._Job(Path("c.toml"), cfg(), cfg().points(), Path("v.toml"), ValuesPlan("new"))
    third = cli_args("--grid-time", str(1 / 3), "--start", "0.1", "0")  # repr round trip
    for args in (cli_args(), full, line, third):
        command = cli_tune._command(job, args, "2")
        assert command[:4] == [sys.executable, "-m", "atomloss", "tune"]
        assert cli_tune._method(build_parser().parse_args(command[3:])) == cli_tune._method(args)
    assert "--start" not in cli_tune._command(job, cli_args(), "2")


def test_cli_grid_prescan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    path, out = tmp_path / "tiny.toml", tmp_path / "values.toml"
    save_config(cfg(), path)
    argv = ["tune", str(path), "--decoder", "em", "--shots", "200", "--maxfev", "3", "--workers"]
    argv += ["1", "--points", "p=1", "--values-out", str(out)]
    grid = ["--grid-time", "0,0.3", "--grid-space", "0.2", "--start", "0.05", "0.4"]
    assert main([*argv, *grid]) == 0
    doc = tomllib.loads(out.read_text())
    method = doc["settings"]["method"]
    assert method["grid"] == [[0.0, 0.3], [0.2]] and method["x0"] == [0.05, 0.4]
    assert method["initial_simplex"] == [[0.05, 0.4], [0.15000000000000002, 0.4], [0.05, 0.5]]
    (pt,) = doc["points"]
    assert [t[:2] for t in pt["trace"][:3]] == [[0.05, 0.4], [0.0, 0.2], [0.3, 0.2]]
    assert pt["errors"] <= min(t[2] for t in pt["trace"][:3])
    capsys.readouterr()
    assert main([*argv, *grid]) == 0  # same settings: complete
    assert "complete; nothing to tune" in capsys.readouterr().out
    assert main([*argv, *grid[4:]]) == 0  # without the grid: other settings
    assert "of other settings" in capsys.readouterr().err
    assert "grid" not in tomllib.loads(out.read_text())["settings"]["method"]
