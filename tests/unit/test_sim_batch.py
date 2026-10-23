"""atomloss.sim.batch: manifest / glob / directory inputs and the classification of configs."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import pytest

from atomloss.cli import main
from atomloss.config import ConfigWarning, config_hash, load_config, save_config
from atomloss.results import DecoderStats, PointResult, ResultFile, ledger_path
from atomloss.sim.batch import expand_inputs, plan_batch, read_manifest

NOISE = dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5) | dict.fromkeys(
    ("loss", "idle_loss", "herald_flip"), 0.25
)


def config(seed: int = 1, p: tuple[float, ...] = (0.005, 0.01)) -> dict[str, Any]:
    return {
        "schema": "atomloss/1",
        "code": {"variant": "ROTATED"},
        "noise": dict(NOISE),
        "sweep": {"distances": [3], "p": list(p)},
        "sampling": {"seed": seed},
        "decoders": {"naive": {"type": "naive_matching"}},
    }


def write(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_config(load_config(data), path)
    return path


def test_manifest_comments_globs_directories_and_nesting(tmp_path: Path) -> None:
    root = tmp_path / "configs"
    a = write(root / "a.toml", config())
    b = write(root / "x" / "b.toml", config(2))
    c = write(root / "x" / "y" / "c.toml", config(3))
    (tmp_path / "lists").mkdir()
    inner = tmp_path / "lists" / "inner.txt"
    inner.write_text("../configs/x/y/c.toml  # trailing comment\n")
    manifest = tmp_path / "lists" / "all.txt"
    manifest.write_text(
        "# campaign\n\n../configs/a.toml\n../configs/x/*.toml\n  inner.txt\n"
        "../configs/a.toml\nmissing.toml\n../configs/none/*.toml\nall.txt\n"
    )
    assert read_manifest(inner) == [(1, "../configs/x/y/c.toml")]
    paths, errors = expand_inputs([manifest])
    assert [p.resolve() for p in paths] == [a.resolve(), b.resolve(), c.resolve()]
    where = [w for w, _ in errors]
    assert where == [
        f"{manifest}:7: missing.toml",
        f"{manifest}:8: ../configs/none/*.toml",
        f"{manifest}:9: all.txt",
    ]
    assert [e for _, e in errors] == [
        "no such file",
        "glob matches no file",
        "manifest includes itself",
    ]
    # Recursive globs and directories (relative to base), deduplicated in first-seen order.
    paths, errors = expand_inputs(["configs/**/*.toml", "configs", str(a)], base=tmp_path)
    assert [p.name for p in paths] == ["a.toml", "b.toml", "c.toml"] and not errors
    assert expand_inputs(["configs/x"], base=tmp_path)[0][0].name == "b.toml"


def result_of(cfg_path: Path, points: list[PointResult], status: str) -> ResultFile:
    cfg = load_config(cfg_path)
    return ResultFile(
        config=cfg.to_dict(),
        config_hash=config_hash(cfg),
        physics_hash="sha256:x",
        rng_layout=1,
        status=status,
        points=points,
    )


def point(p_index: int, status: str) -> PointResult:
    stats = DecoderStats(patterns=10, shots=10, errors=1, sum_sq=1)
    return PointResult(
        d=3, p=0.005 * (p_index + 1), p_index=p_index, rounds=9, status=status, loops=1,
        loop_shots=[10], decoders={"naive": stats},
    )  # fmt: skip


def header(path: Path, chash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"v": 1, "t": "header", "config_hash": chash, "physics_hash": "x", "rng_layout": 1}
    path.write_text(json.dumps(record) + "\n")


def test_classification(tmp_path: Path) -> None:
    root, results = tmp_path / "configs", tmp_path / "results"
    paths = {name: write(root / f"{name}.toml", config()) for name in "abcdefghij"}
    out = {name: results / f"{name}.json" for name in paths}
    chash = config_hash(load_config(paths["a"]))
    # b: complete; c: complete with a failed point; d: partial with ledger; e: partial without;
    # f: another config's result; g: ledger of another config; h: ledger only; i: unreadable
    # result; j: an empty ledger (a crash before its header was written).
    result_of(paths["b"], [point(0, "done"), point(1, "max_shots")], "max_shots").save(out["b"])
    result_of(paths["c"], [point(0, "done"), point(1, "failed")], "failed").save(out["c"])
    result_of(paths["d"], [point(0, "done"), point(1, "running")], "running").save(out["d"])
    header(ledger_path(out["d"]), chash)
    result_of(paths["e"], [point(0, "done")], "done").save(out["e"])  # p_index 1 missing
    other = write(tmp_path / "other.toml", config(seed=9))
    result_of(other, [point(0, "done"), point(1, "done")], "done").save(out["f"])
    header(ledger_path(out["g"]), "sha256:other")
    header(ledger_path(out["h"]), chash)
    out["i"].write_text("{")
    ledger_path(out["j"]).write_text("")

    def plan(**kw: Any) -> dict[str, tuple[str, str]]:
        items = plan_batch(paths.values(), configs_root=root, results_root=results, **kw)
        return {item.path.stem: (item.action, item.reason) for item in items}

    actions = {k: v[0] for k, v in plan().items()}
    assert actions == {
        "a": "new",
        "b": "skip_done",
        "c": "skip_failed",
        "d": "resume",
        "e": "new",
        "f": "stale",
        "g": "stale",
        "h": "resume",
        "i": "stale",
        "j": "new",
    }
    got = plan(skip_existing=False, retry_failed=True, on_stale="rerun")
    assert {k: v[0] for k, v in got.items() if k in "bcfgi"} == {
        "b": "rerun",
        "c": "retry",
        "f": "rerun",
        "g": "rerun",
        "i": "rerun",
    }
    assert "unreadable result" in got["i"][1]
    assert {k for k, v in plan(on_stale="skip").items() if v[0] == "skip_stale"} == set("fgi")


def test_invalid_inputs(tmp_path: Path) -> None:
    root, results = tmp_path / "configs", tmp_path / "results"
    good = write(root / "good.toml", config())
    bad = root / "bad.toml"
    bad.write_text('schema = "atomloss/1"\n[code]\nvariant = "ROTATD"\n')
    tiny = config()
    tiny["stopping"] = {"max_shots": 1}
    tiny["sampling"]["shots_per_pattern"] = 2  # the first pattern exceeds max_shots
    small = write(root / "small.toml", tiny)
    outside = write(tmp_path / "elsewhere" / "good.toml", config(5))  # -> results/good.json too
    items = plan_batch(
        [good, bad, small, outside],
        configs_root=root,
        results_root=results,
        input_errors=[("missing.toml", "no such file")],
    )
    got = {(item.path.name, item.action) for item in items}
    assert got == {
        ("missing.toml", "invalid"),
        ("good.toml", "new"),
        ("bad.toml", "invalid"),
        ("small.toml", "invalid"),
    } | {("good.toml", "invalid")}
    reasons = {item.path: item.reason for item in items}
    assert "ROTATD" in reasons[bad] and "max_shots" in reasons[small]
    assert "same result path" in reasons[outside]
    assert any("outside the configs root" in n for item in items for n in item.notes)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_results_of_another_sample_layout_are_stale(tmp_path: Path) -> None:
    # A complete result of the config's config_hash but of another sample layout (rng_layout 2)
    # is not a run that can be continued or skipped as done.
    root, results = tmp_path / "configs", tmp_path / "results"
    path = write(root / "a.toml", config())
    other = result_of(path, [point(0, "done"), point(1, "done")], "done")
    other.rng_layout = 2
    other.save(results / "a.json")

    def plan(**kw: Any) -> tuple[str, str]:
        (item,) = plan_batch([path], configs_root=root, results_root=results, **kw)
        return item.action, item.reason

    action, reason = plan()
    assert action == "stale" and reason == (
        "the result has another sample layout (rng_layout 2, runs write 1)"
    )
    assert plan(on_stale="skip")[0] == "skip_stale"
    assert plan(on_stale="rerun")[0] == "rerun"


def test_ledger_held_by_a_run_is_invalid(tmp_path: Path) -> None:
    from atomloss.results import Ledger

    root, results = tmp_path / "configs", tmp_path / "results"
    path = write(root / "a.toml", config())
    with Ledger.open(
        ledger_path(results / "a.json"),
        config_hash=config_hash(load_config(path)),
        physics_hash="x",
    ):
        [item] = plan_batch([path], configs_root=root, results_root=results)
        assert item.action == "invalid" and "in use" in item.reason
    [item] = plan_batch([path], configs_root=root, results_root=results)
    assert item.action == "resume"


def test_config_warnings_become_notes(tmp_path: Path) -> None:
    """``atomloss batch`` loads configs itself, so their ConfigWarnings (e.g. Envelope-MLE beyond
    its loss-pattern limit) must reach the plan instead of being swallowed."""
    root, results = tmp_path / "configs", tmp_path / "results"
    raw = config()
    raw["decoders"] = {"mle": {"type": "envelope_mle"}, "naive": {"type": "naive_matching"}}
    with pytest.warns(ConfigWarning):
        path = write(root / "rotated_mle.toml", raw)
    quiet = write(root / "quiet.toml", config())
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # notes, not warnings
        items = plan_batch([path, quiet], configs_root=root, results_root=results)
    notes = {item.path.name: item.notes for item in items}
    assert [item.action for item in items] == ["new", "new"]
    assert len(notes["rotated_mle.toml"]) == 1
    assert "decoders.mle" in notes["rotated_mle.toml"][0]
    assert "loss-pattern limit" in notes["rotated_mle.toml"][0]
    assert notes["quiet.toml"] == ()


def test_missing_envelope_matching_weights_are_noted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An Envelope-Matching decoder without weights for a swept distance decodes it with the
    default weights: a plan note (not a ConfigWarning, which specs turn into errors)."""
    root, results = tmp_path / "configs", tmp_path / "results"

    def em_config(weights: dict[str, list[float]], loss: float = 0.25) -> dict[str, Any]:
        raw = config()
        raw["sweep"]["distances"] = [3, 5, 7]
        raw["noise"].update(loss=loss, idle_loss=loss, herald_flip=loss)
        em = {"type": "envelope_matching", "detectors": ["Z_0"], "weights": weights}
        raw["decoders"] = {"em": em, "naive": {"type": "naive_matching"}}
        return raw

    partial = write(root / "partial.toml", em_config({"d5": [0.2, 0.4]}))
    full = write(root / "full.toml", em_config({f"d{d}": [0.2, 0.4] for d in (3, 5, 7)}))
    lossless = write(root / "lossless.toml", em_config({}, loss=0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        items = plan_batch([partial, full, lossless], configs_root=root, results_root=results)
    notes = {item.path.stem: item.notes for item in items}
    assert notes == {
        "partial": (
            "decoders.em: no Envelope-Matching weights for d = 3, 7; the defaults w_time = 0.1, "
            "w_space = 0.5 will be used (tune them with 'atomloss tune')",
        ),
        "full": (),
        "lossless": (),
    }
    assert [item.action for item in items] == ["new", "new", "new"]
    argv = ["batch", str(root), "--dry-run", "--configs-root", str(root)]
    assert main([*argv, "--results-root", str(results)]) == 0
    out = capsys.readouterr().out
    assert f"note: {partial}: decoders.em: no Envelope-Matching weights for d = 3, 7" in out
    assert out.count("note:") == 1
