"""atomloss.sim.engine in-process with fake decoders: exactness against a direct oracle, independence
of workers and task sizes, resume, hard timeouts, crashes, per-shot output."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import (
    DEFAULT_FAKES,
    ExpectedPoint,
    FakePrepared,
    FakePreparer,
    expected_points,
    make_config,
)

from atomloss.circuits.bundle import CircuitBundle
from atomloss.config import Config, DecoderConfig
from atomloss.results import LedgerMismatch, ResultFile, ledger_path, replay, shots_dir
from atomloss.sim.engine import EngineOptions, LayoutMismatch, MapFn, run_config

FAST = EngineOptions(min_task_seconds=0.0, progress_seconds=3600.0, poll_seconds=0.05)


def run(
    cfg: Config,
    out: Path,
    *,
    workers: int = 4,
    fakes: Mapping[str, FakePrepared] = DEFAULT_FAKES,
    at: Mapping[str, frozenset[int]] | None = None,
    options: EngineOptions = FAST,
    **kw: Any,
) -> tuple[ResultFile, FakePreparer]:
    preparer = FakePreparer(cfg, fakes, at or {})
    result = run_config(
        cfg, config_path=None, out=out, workers=workers, preparer=preparer, options=options, **kw
    )
    return result, preparer


def stats_view(result: ResultFile) -> dict[tuple[int, int], Any]:
    """Everything that must not depend on scheduling (timings dropped)."""
    view = {}
    for pt in result.points:
        decoders = {}
        for label, s in pt.decoders.items():
            d = s.to_dict()
            del d["decode_seconds"]
            decoders[label] = d
        view[(pt.d, pt.p_index)] = {
            "status": pt.status,
            "loops": pt.loops,
            "loop_shots": pt.loop_shots,
            "decoders": decoders,
            "paired": {k: p.to_dict() for k, p in pt.paired.items()},
            "decoder_status": pt.extra.get("decoder_status"),
        }
    return view


def assert_matches_oracle(result: ResultFile, expected: Mapping[tuple[int, int], ExpectedPoint]):
    assert {(pt.d, pt.p_index) for pt in result.points} == set(expected)
    for pt in result.points:
        exp = expected[(pt.d, pt.p_index)]
        assert pt.loops == exp.loops
        assert pt.loop_shots == exp.loop_shots
        for label, want in exp.decoders.items():
            got = pt.decoders[label]
            assert dataclasses.replace(got, decode_seconds=0.0) == want, (pt.key, label)
        assert pt.paired == exp.paired
        assert pt.extra["decoder_status"] == exp.status


def test_matches_oracle_with_1_and_8_workers(tmp_path: Path) -> None:
    cfg = make_config(
        decoders={
            "naive": {"type": "naive_matching"},
            "mle": {"type": "average_mle"},
            "avg": {"type": "average_mle"},
        }
    )
    fakes = {**DEFAULT_FAKES, "avg": FakePrepared("milp", q=0.03, salt=2)}
    r1, prep = run(cfg, tmp_path / "w1.json", workers=1, fakes=fakes)
    r8, _ = run(cfg, tmp_path / "w8.json", workers=8, fakes=fakes)
    expected = expected_points(prep)
    assert_matches_oracle(r1, expected)
    assert stats_view(r1) == stats_view(r8)
    assert r1.status == "done" and r8.status == "done"
    pt = r8.points[0]
    assert pt.loops >= 2  # the stopping rule took several loops
    assert set(pt.paired) == {"naive|mle", "naive|avg", "mle|avg"}
    # The file on disk is the returned result.
    assert stats_view(ResultFile.load(tmp_path / "w8.json")) == stats_view(r8)
    assert r8.provenance["workers"] == 8
    assert r8.provenance["engine"]["tasks"] > 0


def test_task_sizes_do_not_change_the_data(tmp_path: Path) -> None:
    cfg = make_config()
    small = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, chunk_seconds=1e-9))
    big = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, chunk_seconds=1e3))
    r_small, prep = run(small, tmp_path / "small.json")
    r_big, _ = run(big, tmp_path / "big.json", options=EngineOptions(initial_shots=1000))
    assert r_small.provenance["engine"]["tasks"] > 3 * r_big.provenance["engine"]["tasks"]
    assert stats_view(r_small) == stats_view(r_big)
    assert_matches_oracle(r_small, expected_points(prep))


def test_matching_blocks_are_shared_by_idle_workers(tmp_path: Path) -> None:
    """A loop with fewer blocks than workers keeps every worker busy: matching tasks are pattern
    ranges sized by their measured cost (like MILP tasks), not whole blocks."""
    cfg = make_config(
        sweep={"p": [0.01]},
        decoders={"naive": {"type": "naive_matching"}, "marg": {"type": "marginal_matching"}},
        sampling={"block_patterns": 256},
        stopping={
            "min_errors": 10**6,
            "first_loop_shots": 512,
            "growth": 1.0,
            "max_loop_shots": 512,
            "max_shots": 1536,
        },
        runtime={"chunk_seconds": 30.0},
    )
    fakes = {
        "naive": FakePrepared("matching", q=0.02, sleep=(0.001, 0.001)),
        "marg": FakePrepared("matching", q=0.01, salt=3, sleep=(0.001, 0.001)),
    }
    options = dataclasses.replace(FAST, min_task_seconds=0.05)
    result, prep = run(cfg, tmp_path / "m.json", workers=8, fakes=fakes, options=options)
    engine = result.provenance["engine"]
    assert engine["workers_spawned"] == 8  # not just one per block
    assert engine["tasks"] > 3 * 2 * 2  # 3 loops of 2 blocks
    assert_matches_oracle(result, expected_points(prep))


def test_several_shots_per_pattern(tmp_path: Path) -> None:
    cfg = make_config(
        sampling={"shots_per_pattern": 3, "block_patterns": 50},
        stopping={"min_errors": 40, "first_loop_shots": 301},
        runtime={"chunk_seconds": 1e-9},
    )
    fakes = {"naive": FakePrepared("matching", q=0.2), "mle": FakePrepared("milp", q=0.1, salt=1)}
    result, prep = run(cfg, tmp_path / "m3.json", fakes=fakes)
    assert_matches_oracle(result, expected_points(prep))
    pt = result.points[1]
    s = pt.decoders["mle"]
    assert s.m == 3 and s.shots == 3 * s.patterns
    assert pt.loop_shots[0] == 3 * 101  # ceil(301 / 3) patterns
    assert s.sum_sq > s.errors  # some patterns fail on several replicas
    # naive stopped after loop 0: the pair covers the shots both decoded.
    assert pt.paired["naive|mle"].shots == min(s.shots, pt.decoders["naive"].shots) < s.shots


def test_fixed_count_patterns(tmp_path: Path) -> None:
    cfg = make_config(sampling={"patterns": {"type": "FIXED_COUNT", "count": 4}})
    result, prep = run(cfg, tmp_path / "fc.json")
    assert_matches_oracle(result, expected_points(prep))


def test_resume_from_any_ledger_prefix(tmp_path: Path) -> None:
    cfg = make_config()
    full, _ = run(cfg, tmp_path / "full" / "r.json")
    want = stats_view(full)
    lines = ledger_path(tmp_path / "full" / "r.json").read_bytes().splitlines(keepends=True)
    assert len(lines) > 20
    for cut in (1, 7, len(lines) // 2, len(lines) - 3, len(lines) - 1):
        out = tmp_path / f"cut{cut}" / "r.json"
        out.parent.mkdir()
        partial = b"".join(lines[:cut]) + lines[cut][: len(lines[cut]) // 2]  # torn last line
        ledger_path(out).write_bytes(partial)
        resumed, _ = run(cfg, out)
        assert stats_view(resumed) == want, cut
        # Only work after the cut was redone.
        redone = sum(1 for r in replay(ledger_path(out)) if r["t"] == "task") - sum(
            1 for line in lines[:cut] if b'"t":"task"' in line
        )
        assert resumed.provenance.get("engine", {}).get("tasks", 0) == redone
    # A finished run resumes without preparing or decoding anything.
    again, prep3 = run(cfg, tmp_path / "full" / "r.json")
    assert stats_view(again) == want
    assert prep3.calls == [] and "engine" not in again.provenance


def test_points_subset_then_rest(tmp_path: Path) -> None:
    cfg = make_config()
    out = tmp_path / "r.json"
    first, prep1 = run(cfg, out, points=cfg.points()[1:])
    assert [pt.p_index for pt in first.points] == [1]
    assert {c[2] for c in prep1.calls} == {1}
    rest, prep2 = run(cfg, out)
    assert [pt.p_index for pt in rest.points] == [0, 1]
    assert {c[2] for c in prep2.calls} == {0}  # point 1 was already done
    assert_matches_oracle(rest, expected_points(prep2))


def test_ledger_of_another_config(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    run(make_config(), out)
    other = make_config(sampling={"seed": 12})
    with pytest.raises(LedgerMismatch):
        run(other, out)
    result, prep = run(other, out, force=True)
    assert_matches_oracle(result, expected_points(prep))
    assert ledger_path(out).with_name(ledger_path(out).name + ".bak").exists()


def test_result_of_another_sample_layout_is_not_replaced_without_force(tmp_path: Path) -> None:
    cfg = make_config()
    out = tmp_path / "r.json"
    other, _ = run(cfg, tmp_path / "first.json")
    other.rng_layout = 2  # a result of another sample layout
    other.save(out)
    with pytest.raises(LayoutMismatch, match="rng_layout 2"):
        run(cfg, out)
    with pytest.raises(LayoutMismatch):
        run(cfg, out, resume=False)
    assert not ledger_path(out).exists() and ResultFile.load(out).rng_layout == 2
    result, prep = run(cfg, out, force=True)
    assert_matches_oracle(result, expected_points(prep))
    assert ResultFile.load(out.with_name("r.json.bak")).rng_layout == 2


def test_hanging_shots_become_hard_timeouts(tmp_path: Path) -> None:
    cfg = make_config(
        sweep={"p": [0.01]},
        decoders={
            "naive": {"type": "naive_matching"},
            "mle": {"type": "average_mle", "hard_timeout": 0.5},
        },
        stopping={"min_errors": 1, "first_loop_shots": 600, "max_shots": 600},
    )
    fakes = {**DEFAULT_FAKES, "mle": FakePrepared("milp", q=0.012, salt=1, hang=0.005)}
    options = dataclasses.replace(FAST, hard_timeout_grace=0.2)
    result, prep = run(cfg, tmp_path / "hang.json", fakes=fakes, options=options)
    expected = expected_points(prep)
    hard = expected[(3, 0)].decoders["mle"].hard_timeouts
    assert 1 <= hard <= 8  # the fake hangs on a few shots
    assert_matches_oracle(result, expected)
    assert result.points[0].decoders["mle"].hard_timeouts == hard
    assert result.points[0].decoders["naive"].hard_timeouts == 0
    assert result.provenance["engine"]["hard_timeout_kills"] == hard
    assert result.status == "done"


@pytest.mark.parametrize("mode", ["raise", "segv"])
def test_crashing_decoder_fails_its_point(tmp_path: Path, mode: str) -> None:
    cfg = make_config()
    fakes = {**DEFAULT_FAKES, "mle": FakePrepared("milp", q=0.012, salt=1, crash=mode)}
    result, prep = run(cfg, tmp_path / "crash.json", fakes=fakes, at={"mle": frozenset({1})})
    bad, good = result.points[1], result.points[0]
    assert bad.status == "failed" and result.status == "failed"
    assert (
        "fake decoder crashed" in bad.extra["error"]
        if mode == "raise"
        else "died" in bad.extra["error"]
    )
    assert "3 times" in bad.extra["error"]
    assert good.status == "done"
    exp = expected_points(prep, [cfg.points()[0]])
    assert exp[(3, 0)].decoders["mle"] == dataclasses.replace(
        good.decoders["mle"], decode_seconds=0.0
    )
    failed = [r for r in replay(ledger_path(tmp_path / "crash.json")) if r["t"] == "point_failed"]
    assert len(failed) == 1 and failed[0]["pt"] == [3, 1]


def test_save_shots(tmp_path: Path) -> None:
    cfg = make_config(
        runtime={"save_shots": True, "chunk_seconds": 1e-9}, sampling={"shots_per_pattern": 2}
    )
    out = tmp_path / "s.json"
    result, _ = run(cfg, out)
    files = sorted(shots_dir(out).glob("*.npz"))
    for pt in result.points:
        mine = [f for f in files if f.name.startswith(f"d{pt.d}_p{pt.p_index}_")]
        assert len(mine) == sum(-(-s // 2 // 64) for s in pt.loop_shots)
        for label, stats in pt.decoders.items():
            errors = shots = 0
            for f in mine:
                z = np.load(f)
                n = int(z["m"]) * int(z["n_patterns"])
                if f"pred_{label}" not in z:
                    continue  # the decoder had stopped
                pred = np.unpackbits(z[f"pred_{label}"], count=n, bitorder="little").astype(bool)
                obs = np.unpackbits(z["obs"], axis=1, count=n, bitorder="little").astype(bool)
                errors += int((pred != obs[int(z[f"obs_index_{label}"])]).sum())
                shots += n
            assert (errors, shots) == (stats.errors, stats.shots)
    # Resuming a run whose shot files were lost rewrites them from the ledger.
    shutil.rmtree(shots_dir(out))
    run(cfg, out)
    assert sorted(f.name for f in shots_dir(out).glob("*.npz")) == [f.name for f in files]


def test_save_syndromes(tmp_path: Path) -> None:
    """Every sampled block's detection events, heralds and observables are written once."""
    from atomloss.circuits import build_circuit
    from atomloss.loss import LossSampler
    from atomloss.sim.seeds import block_seed

    cfg = make_config(
        sweep={"p": [0.01]},
        runtime={"save_shots": True, "save_syndromes": True, "chunk_seconds": 1e-9},
        sampling={"shots_per_pattern": 2},
    )
    out = tmp_path / "s.json"
    result, _ = run(cfg, out)
    pt = result.points[0]
    files = sorted(shots_dir(out).glob("*.syndromes.npz"))
    assert len(files) == sum(-(-s // 2 // 64) for s in pt.loop_shots)
    bundle = build_circuit(cfg.circuit_spec(), pt.d, cfg.points()[0].noise)
    sampler = LossSampler(bundle.circuit, cfg.points()[0].noise.herald_flip)
    for f in files:
        loop, block = (int(part[1:]) for part in f.name.split(".")[0].split("_")[2:])
        z = np.load(f)
        batch = sampler.sample(int(z["n_patterns"]), 2, block_seed(11, 3, 0.01, loop, block))
        for name in ("det", "herald", "obs"):
            np.testing.assert_array_equal(z[name], getattr(batch, name))
        shots = np.load(f.with_name(f.name.replace(".syndromes", "")))
        np.testing.assert_array_equal(shots["obs"], z["obs"])


def test_fresh_start_moves_old_shot_files_aside(tmp_path: Path) -> None:
    """Shot files of an earlier run must not mix with those of a fresh one (another seed, a lost
    or rotated ledger): a run that starts a new ledger keeps the old directory as ``.bak``."""
    cfg = make_config(sweep={"p": [0.01]}, runtime={"save_shots": True})
    out = tmp_path / "s.json"
    run(cfg, out)
    stale = shots_dir(out) / "d3_p0_l99_b0.npz"
    stale.write_bytes(b"stale")
    first = sorted(f.name for f in shots_dir(out).glob("*.npz"))
    run(
        make_config(sweep={"p": [0.01]}, runtime={"save_shots": True}, sampling={"seed": 5}),
        out,
        force=True,
    )
    assert not stale.exists()
    backup = shots_dir(out).with_name(shots_dir(out).name + ".bak")
    assert sorted(f.name for f in backup.glob("*.npz")) == first
    old_result = out.with_name(out.name + ".bak")
    assert ResultFile.load(old_result).config["sampling"]["seed"] == 11  # the first run's result
    ledger_path(out).unlink()  # a lost ledger: the shot files cannot be trusted either
    stale.write_bytes(b"stale")
    run(cfg, out)
    assert not stale.exists() and (backup / stale.name).exists()
    # A result without data (a run interrupted before its first task) is not worth a backup.
    ledger_path(out).unlink()
    data = json.loads(out.read_text())
    for pt in data["points"]:
        pt["decoders"], pt["paired"], pt["loop_shots"], pt["loops"] = {}, {}, [], 0
    out.write_text(json.dumps(data))
    backup_before = old_result.read_bytes()
    run(cfg, out, workers=1)
    assert old_result.read_bytes() == backup_before


def test_result_file_contents(tmp_path: Path) -> None:
    cfg = make_config()
    out = tmp_path / "r.json"
    run(cfg, out, command="atomloss run test")
    data = json.loads(out.read_text())
    assert data["format"] == "atomloss.result/1"
    assert data["config"] == cfg.to_dict()
    assert data["rng_layout"] == 1
    assert data["provenance"]["command"] == "atomloss run test"
    pt = data["points"][0]
    assert set(pt["circuit"]) >= {
        "sha256",
        "num_qubits",
        "num_detectors",
        "num_measurements",
        "num_loss_sites",
    }
    assert pt["circuit"]["num_loss_sites"] == 673
    assert {"build", "prepare", "sample", "decode_naive", "decode_mle", "wall"} <= set(
        pt["seconds"]
    )
    assert pt["rounds"] == 9
    assert sum(pt["loop_shots"]) == pt["decoders"]["naive"]["shots"]


def test_max_seconds_stops_with_max_time(tmp_path: Path) -> None:
    cfg = make_config(stopping={"min_errors": 10**6, "max_seconds": 1e-3})
    result, _ = run(cfg, tmp_path / "t.json")
    for pt in result.points:
        assert pt.status == "max_time" and pt.loops == 1
        assert pt.extra["decoder_status"] == {"naive": "max_time", "mle": "max_time"}
    assert result.status == "max_time"


def test_watchdog_kills_slow_matching_tasks(tmp_path: Path) -> None:
    cfg = make_config(sweep={"p": [0.01]})
    fakes = {**DEFAULT_FAKES, "naive": FakePrepared("matching", sleep=(0.2, 0.2))}
    options = dataclasses.replace(FAST, task_timeout=0.3, task_timeout_factor=0.0)
    result, _ = run(cfg, tmp_path / "t.json", fakes=fakes, options=options)
    pt = result.points[0]
    assert pt.status == "failed"
    assert "killed by the watchdog" in pt.extra["error"]
    assert result.provenance["engine"]["crashes"] >= 3


def test_worker_logs_and_progress_reach_the_scheduler(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = make_config(sweep={"p": [0.01]})
    fakes = {**DEFAULT_FAKES, "mle": FakePrepared("milp", q=0.012, salt=1, log=True)}
    options = dataclasses.replace(FAST, progress_seconds=0.0)
    with caplog.at_level("INFO"):
        run(cfg, tmp_path / "t.json", fakes=fakes, options=options)
    worker_logs = [r for r in caplog.records if r.name == "tests.fakes"]
    assert worker_logs and all(str(r.processName).startswith("worker-") for r in worker_logs)
    assert all(r.process != os.getpid() for r in worker_logs)
    assert any(r.getMessage().startswith("progress: ") for r in caplog.records)


def _square(x: int) -> int:
    return x * x


def test_preparation_pool_leaves_no_threads() -> None:
    from atomloss.sim.engine import _PrepPool

    before = threading.active_count()
    pool = _PrepPool(3)
    assert list(pool(_square, range(10))) == [i * i for i in range(10)]
    assert threading.active_count() > before  # the pool's handler threads
    pool.close()
    assert threading.active_count() == before
    assert list(_PrepPool(1)(_square, [3])) == [9]  # no pool for one process


def _signal_setup(_: object) -> tuple[bool, int]:
    import ctypes
    import signal

    sig = ctypes.c_int(0)
    ctypes.CDLL(None).prctl(2, ctypes.byref(sig), 0, 0, 0)  # PR_GET_PDEATHSIG
    return signal.getsignal(signal.SIGINT) == signal.SIG_IGN, sig.value


def test_preparation_processes_leave_interrupts_to_the_scheduler() -> None:
    """A Ctrl-C during preparation must reach the scheduler only (which then terminates the pool),
    not print a traceback per helper process; helpers die with the scheduler."""
    import signal

    from atomloss.sim.engine import _PrepPool

    pool = _PrepPool(2)
    try:
        assert set(pool(_signal_setup, range(4))) == {(True, int(signal.SIGKILL))}
    finally:
        pool.close()


def test_failing_preparation_fails_only_that_decoder(tmp_path: Path) -> None:
    """A decoder whose preparation fails (e.g. PatternLimitError) is marked failed with its error;
    the other decoders of the point run normally and the point ends up failed. Resuming keeps the
    failure; ``retry_failed`` redoes the point with every decoder."""
    cfg = make_config()
    good = FakePreparer(cfg, DEFAULT_FAKES)
    broken = {"license": True}

    def preparer(
        label: str, bundle: CircuitBundle, dcfg: DecoderConfig, *, map_fn: MapFn
    ) -> FakePrepared:
        if label == "mle" and good.point_of(bundle).p_index == 1 and broken["license"]:
            raise RuntimeError("no license")
        return good(label, bundle, dcfg, map_fn=map_fn)

    out = tmp_path / "r.json"

    def go(**kw: Any) -> ResultFile:
        return run_config(
            cfg, config_path=None, out=out, workers=2, preparer=preparer, options=FAST, **kw
        )

    result = go()
    expected = expected_points(good)
    ok, bad = result.points
    assert [ok.status, bad.status] == ["done", "failed"] and result.status == "failed"
    assert "prepare: RuntimeError('no license')" in bad.extra["decoder_errors"]["mle"]
    assert bad.extra["decoder_status"]["mle"] == "failed" and "error" not in bad.extra
    assert bad.decoders["mle"].shots == 0 and bad.paired["naive|mle"].shots == 0
    naive = expected[(3, 1)].decoders["naive"]
    assert dataclasses.replace(bad.decoders["naive"], decode_seconds=0.0) == naive
    assert bad.loop_shots == expected[(3, 1)].loop_shots[: len(bad.loop_shots)]
    assert_matches_oracle(dataclasses.replace(result, points=[ok]), {(3, 0): expected[(3, 0)]})
    records = [r for r in replay(ledger_path(out)) if r["t"] == "decoder_failed"]
    assert [(r["pt"], r["label"], r["loop"]) for r in records] == [([3, 1], "mle", 0)]
    # Resume: the failure stays, nothing is prepared again.
    broken["license"] = False
    again = go()
    assert stats_view(again) == stats_view(result)
    assert "engine" not in again.provenance or again.provenance["engine"]["tasks"] == 0
    # Retry: the point is redone with both decoders (identical samples: naive is unchanged).
    retried = go(retry_failed=True)
    assert retried.status == "done"
    assert_matches_oracle(retried, expected)
    assert any(r["t"] == "point_reset" for r in replay(ledger_path(out)))
    assert stats_view(go()) == stats_view(retried)  # and the reset replays


def test_failing_preparation_of_every_decoder_fails_the_point(tmp_path: Path) -> None:
    cfg = make_config()
    good = FakePreparer(cfg, DEFAULT_FAKES)

    def preparer(
        label: str, bundle: CircuitBundle, dcfg: DecoderConfig, *, map_fn: MapFn
    ) -> FakePrepared:
        if good.point_of(bundle).p_index == 1:
            raise RuntimeError(f"no {label}")
        return good(label, bundle, dcfg, map_fn=map_fn)

    result = run_config(
        cfg, config_path=None, out=tmp_path / "r.json", workers=2, preparer=preparer, options=FAST
    )
    assert [pt.status for pt in result.points] == ["done", "failed"]
    error = result.points[1].extra["error"]
    assert "prepare: RuntimeError('no naive')" in error and "RuntimeError('no mle')" in error
    assert result.status == "failed"


def test_failed_points_stay_failed_unless_retried(tmp_path: Path) -> None:
    cfg = make_config()
    out = tmp_path / "crash.json"
    fakes = {**DEFAULT_FAKES, "mle": FakePrepared("milp", q=0.012, salt=1, crash="raise")}
    first, _ = run(cfg, out, fakes=fakes, at={"mle": frozenset({1})})
    assert [pt.status for pt in first.points] == ["done", "failed"]
    again, prep = run(cfg, out)  # healthy decoders now, but no retry
    assert prep.calls == [] and [pt.status for pt in again.points] == ["done", "failed"]
    assert again.points[1].extra["error"] == first.points[1].extra["error"]
    retried, prep = run(cfg, out, retry_failed=True)
    assert {c[2] for c in prep.calls} == {1} and retried.status == "done"
    assert_matches_oracle(retried, expected_points(prep))
    kinds = [r["t"] for r in replay(ledger_path(out)) if r["t"].startswith("point_")]
    assert kinds.count("point_failed") == 1 and kinds.count("point_retry") == 1
    final, prep = run(cfg, out)  # the retry record keeps the point alive on replay
    assert prep.calls == [] and stats_view(final) == stats_view(retried)
