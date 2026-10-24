"""``atomloss batch`` in-process, with fake decoders and one real Naive Matching config: one pool for
several configs gives exactly the results of running each config alone; skip-existing, stale
detection, retry-failed, manifests, invalid configs, ``--estimate``, ``--dry-run`` and the
longest-first start order."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fakes import DEFAULT_FAKES, FakePrepared, FakePreparer, config_dict, expected_points

from atomloss.cli import build_parser
from atomloss.cli.batch import execute
from atomloss.config import Config, config_hash, load_config, save_config
from atomloss.results import ResultFile, ledger_path, replay
from atomloss.sim.engine import EngineOptions, run_config

FAST = EngineOptions(
    min_task_seconds=0.0, progress_seconds=3600.0, poll_seconds=0.05, parallel_prepare_points=2
)

type Fakes = Mapping[str, FakePrepared]

FAKES: dict[str, Fakes | tuple[Fakes, Mapping[str, frozenset[int]]]] = {
    "a": DEFAULT_FAKES,
    "b": {"x": FakePrepared("matching", q=0.03, salt=7)},
}

REAL_STOPPING = {
    "min_errors": 20,
    "first_loop_shots": 400,
    "max_loop_shots": 800,
    "max_shots": 2000,
}


class Preparers:
    """Preparer per config of a batch: fakes by config name (file stem), else real decoders."""

    def __init__(self, fakes: Mapping[str, Any] = FAKES) -> None:
        self.fakes = dict(fakes)
        self.made: list[FakePreparer] = []

    def __call__(self, cfg: Config) -> FakePreparer | None:
        spec = self.fakes.get(cfg.meta.name)
        if spec is None:
            return None
        fakes, at = spec if isinstance(spec, tuple) else (spec, {})
        prep = FakePreparer(cfg, fakes, at)
        self.made.append(prep)
        return prep


def write(path: Path, data: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_config(load_config(dict(data)), path)
    return path


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    configs = tmp_path / "configs"
    write(configs / "a.toml", config_dict())
    write(
        configs / "sub" / "b.toml",
        config_dict(
            sweep={"p": [0.004, 0.008, 0.012]},
            sampling={"seed": 5},
            decoders={"x": {"type": "naive_matching"}},
        ),
    )
    write(
        configs / "real.toml",
        config_dict(
            decoders={"naive": {"type": "naive_matching"}},
            stopping=REAL_STOPPING,
            sampling={"seed": 21, "block_patterns": 128},
        ),
    )
    return tmp_path


def batch(
    root: Path,
    *args: str | Path,
    preparers: Preparers | None = None,
    options: EngineOptions = FAST,
    workers: int = 8,
) -> int:
    argv = [
        "batch",
        *map(str, args),
        "--configs-root",
        str(root / "configs"),
        "--results-root",
        str(root / "results"),
        "--log-dir",
        str(root / "logs"),
        "--log-level",
        "WARNING",
        "--workers",
        str(workers),
    ]
    return execute(
        build_parser().parse_args(argv), preparers=preparers or Preparers(), options=options
    )


def view(result: ResultFile) -> dict[tuple[int, int], Any]:
    """Everything that must not depend on scheduling (timings dropped)."""
    out = {}
    for pt in result.points:
        decoders = {}
        for label, s in pt.decoders.items():
            d = s.to_dict()
            del d["decode_seconds"]
            decoders[label] = d
        out[pt.key] = (
            pt.status,
            pt.loops,
            pt.loop_shots,
            decoders,
            {k: p.to_dict() for k, p in pt.paired.items()},
            pt.extra.get("decoder_status"),
        )
    return out


RESULTS = {"a": "a.json", "b": "sub/b.json", "real": "real.json"}


def results(root: Path) -> dict[str, ResultFile]:
    return {name: ResultFile.load(root / "results" / rel) for name, rel in RESULTS.items()}


def test_one_pool_gives_the_results_of_single_runs(tree: Path) -> None:
    assert batch(tree, tree / "configs") == 0
    got = results(tree)
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    preparers = Preparers()
    for name, rel in RESULTS.items():
        cfg = load_config(tree / "configs" / Path(rel).with_suffix(".toml"))
        alone = run_config(
            cfg,
            config_path=None,
            out=tree / "single" / rel,
            workers=4,
            preparer=preparers(cfg),
            options=options,
        )
        assert view(got[name]) == view(alone), name
        assert got[name].status == "done" and got[name].config_hash == config_hash(cfg)
        assert got[name].provenance["engine"]["configs"] == 3
    # The fakes are exact against a direct oracle, the real decoder decoded every shot.
    prep = Preparers()(load_config(tree / "configs" / "a.toml"))
    assert prep is not None
    oracle = expected_points(prep)
    for pt in got["a"].points:
        for label, want in oracle[pt.key].decoders.items():
            assert dataclasses.replace(pt.decoders[label], decode_seconds=0.0) == want
    for pt in got["real"].points:
        s = pt.decoders["naive"]
        assert s.shots == sum(pt.loop_shots) > 0 and 0.0 < s.ler < 0.5
    assert got["real"].points[0].seconds["prepare"] > 0.0  # prepared in parallel helpers


def test_skip_existing_and_rerun(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert batch(tree, tree / "configs") == 0
    files = sorted((tree / "results").rglob("*.json"))
    before = {f: f.read_bytes() for f in files}
    capsys.readouterr()
    preparers = Preparers()
    assert batch(tree, tree / "configs", preparers=preparers) == 0
    assert preparers.made == [] and {f: f.read_bytes() for f in files} == before
    out = capsys.readouterr().out
    assert "3 skip_done" in out and "nothing to run" in out
    views = {name: view(r) for name, r in results(tree).items()}
    assert batch(tree, tree / "configs", "--no-skip-existing") == 0
    assert {name: view(r) for name, r in results(tree).items()} == views
    assert (tree / "results" / "a.json.bak").exists()
    assert ledger_path(tree / "results" / "a.json").with_suffix(".jsonl.bak").exists()


def test_stale_results(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert batch(tree, tree / "configs") == 0
    b_cfg = tree / "configs" / "sub" / "b.toml"
    old = ResultFile.load(tree / "results" / "sub" / "b.json")
    write(b_cfg, {**load_config(b_cfg).to_dict(), "sampling": {"seed": 6}})
    capsys.readouterr()
    assert batch(tree, tree / "configs") == 3
    captured = capsys.readouterr()
    assert f"stale       {b_cfg}" in captured.out and "--on-stale" in captured.err
    assert batch(tree, tree / "configs", "--on-stale", "skip") == 0
    assert ResultFile.load(tree / "results" / "sub" / "b.json").config_hash == old.config_hash
    assert batch(tree, tree / "configs", "--on-stale", "rerun") == 0
    new = ResultFile.load(tree / "results" / "sub" / "b.json")
    assert new.config_hash == config_hash(load_config(b_cfg)) != old.config_hash
    assert view(new) != view(old)  # other samples


def test_retry_failed(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write(tree / "configs" / "c.toml", config_dict(sampling={"seed": 8}))
    mle = dataclasses.replace(DEFAULT_FAKES["mle"], crash="raise")  # at p_index 1 only
    crash = {"naive": DEFAULT_FAKES["naive"], "mle": mle}
    broken = Preparers({**FAKES, "c": (crash, {"mle": frozenset({1})})})
    assert batch(tree, tree / "configs", preparers=broken) == 2
    out = tree / "results" / "c.json"
    assert [pt.status == "failed" for pt in ResultFile.load(out).points] == [False, True]
    healthy = Preparers({**FAKES, "c": DEFAULT_FAKES})
    capsys.readouterr()
    assert batch(tree, tree / "configs", preparers=healthy) == 2  # failed points are kept ...
    assert healthy.made == [] and "skip_failed" in capsys.readouterr().out
    assert batch(tree, tree / "configs", "--retry-failed", preparers=healthy) == 0  # ... or rerun
    retried = ResultFile.load(out)
    assert all(pt.status != "failed" for pt in retried.points)
    [prep] = healthy.made
    oracle = expected_points(prep)
    for pt in retried.points:
        for label, want in oracle[pt.key].decoders.items():
            assert dataclasses.replace(pt.decoders[label], decode_seconds=0.0) == want
    assert [r["t"] for r in replay(ledger_path(out))].count("point_retry") == 1


def test_manifest_and_invalid_configs(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = tree / "batch.txt"
    manifest.write_text("# two of the three configs\nconfigs/a.toml\nconfigs/sub/*.toml  # b\n")
    bad = tree / "configs" / "bad.toml"
    bad.write_text('schema = "atomloss/1"\n[code]\nvariant = "ROTATD"\n')
    assert batch(tree, manifest, tree / "configs" / "bad.toml") == 3  # nothing starts
    assert not (tree / "results").exists()
    assert "ROTATD" in capsys.readouterr().out
    assert batch(tree, manifest, bad, "--keep-going") == 3  # the valid ones ran
    assert sorted(p.name for p in (tree / "results").rglob("*.json")) == ["a.json", "b.json"]


def test_estimate_and_dry_run_write_nothing(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert batch(tree, tree / "configs", "--dry-run") == 0
    out = capsys.readouterr().out
    assert out.count("new ") == 3 and str(tree / "results" / "sub" / "b.json") in out
    assert batch(tree, tree / "configs", "--estimate", "64") == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[1].split()[:5] == ["config", "points", "shots", "core-h", "wall@8"]
    rows = {line.split()[0]: line.split() for line in lines[2:6]}
    names = ("a.toml", "sub/b.toml", "real.toml")
    assert set(rows) == {str(tree / "configs" / n) for n in names} | {"total"}
    assert rows[str(tree / "configs" / "sub" / "b.toml")][1] == "3"
    assert float(rows["total"][1]) > 0.0  # core-hours
    assert "calibration: 64 shots per point, 7 points" in out
    assert not (tree / "results").exists() and not (tree / "logs").exists()


def test_longest_points_start_first(tree: Path) -> None:
    """Static prior: a MILP point is far more expensive than a matching one, so the config listed
    last starts first; within a config, the larger distance starts first."""
    trace = {name: tree / f"{name}.trace" for name in ("short", "long")}
    configs = tree / "configs" / "order"
    one_p = {"p": [0.01]}
    write(
        configs / "a_short.toml",
        config_dict(sweep=one_p, decoders={"n": {"type": "naive_matching"}}),
    )
    write(
        configs / "z_long.toml", config_dict(sweep=one_p, decoders={"m": {"type": "average_mle"}})
    )
    write(configs / "two_d.toml", config_dict(sweep={"distances": [3, 5], "p": [0.01]}))
    slow = FakePrepared("milp", q=0.02, sleep=(0.001, 0.001), trace=str(trace["long"]))
    fakes = {
        "a_short": {"n": FakePrepared("matching", trace=str(trace["short"]))},
        "z_long": {"m": slow},
        "two_d": DEFAULT_FAKES,
    }
    options = dataclasses.replace(FAST, fair_share=0.0)
    inputs = (configs / "a_short.toml", configs / "z_long.toml", "--max-active-points", "1")
    assert batch(tree, *inputs, preparers=Preparers(fakes), options=options, workers=1) == 0

    def times(name: str) -> list[float]:
        return [float(line.split()[0]) for line in trace[name].read_text().splitlines()]

    assert min(times("long")) < max(times("long")) < min(times("short"))
    inputs = (configs / "two_d.toml", "--max-active-points", "1")
    assert batch(tree, *inputs, preparers=Preparers(fakes), options=options, workers=1) == 0
    ledger = ledger_path(tree / "results" / "order" / "two_d.json")
    tasks = [r["pt"][0] for r in replay(ledger) if r["t"] == "task"]
    assert tasks[0] == 5 and max(i for i, d in enumerate(tasks) if d == 5) < tasks.index(3)


def test_points_subset_then_the_rest(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--points d=5`` runs only those points (a config without any is skipped); a later run
    without ``--points`` resumes the rest and gives the results of one run of everything."""
    configs = tree / "configs" / "stage"
    write(configs / "two_d.toml", config_dict(sweep={"distances": [3, 5], "p": [0.01]}))
    write(configs / "one_d.toml", config_dict(sweep={"distances": [3], "p": [0.01]}))
    fakes = {"two_d": DEFAULT_FAKES, "one_d": DEFAULT_FAKES}
    out = tree / "results" / "stage"
    assert batch(tree, configs, "--points", "d=5", preparers=Preparers(fakes)) == 0
    assert "selects no point of 1 config(s)" in capsys.readouterr().out
    assert not (out / "one_d.json").exists()
    first = ResultFile.load(out / "two_d.json")
    assert {pt.d for pt in first.points if pt.status == "done"} == {5}
    assert all(pt.status != "done" for pt in first.points if pt.d == 3)
    tasks = {r["pt"][0] for r in replay(ledger_path(out / "two_d.json")) if r["t"] == "task"}
    assert tasks == {5}
    assert batch(tree, configs, "--points", "d=7", preparers=Preparers(fakes)) == 0
    assert "selects no point of 2 config(s)" in capsys.readouterr().out
    assert batch(tree, configs, preparers=Preparers(fakes)) == 0
    got = ResultFile.load(out / "two_d.json")
    assert got.status == "done" and (out / "one_d.json").exists()
    cfg = load_config(configs / "two_d.toml")
    alone = run_config(
        cfg,
        config_path=None,
        out=tree / "single" / "two_d.json",
        workers=4,
        preparer=Preparers(fakes)(cfg),
        options=EngineOptions(progress_seconds=3600.0, poll_seconds=0.05),
    )
    assert view(got) == view(alone)


def test_points_selector_errors(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = tree / "configs" / "a.toml"
    for extra in ((), ("--dry-run",)):
        assert batch(tree, a, "--points", "x=1", *extra) == 3
        assert "--points" in capsys.readouterr().err
    assert batch(tree, a, "--points", "d=3", "--no-skip-existing") == 3
    assert "--no-skip-existing" in capsys.readouterr().err
    assert batch(tree, tree / "configs", "--points", "d=9", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "selects no point of 3 config(s)" in out and "(0 points)" in out
    assert not (tree / "results").exists() or not list((tree / "results").rglob("*.json"))
