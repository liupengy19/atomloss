"""``atomloss status`` on run results (also mid-run, from the ledger) and on results of another
sample layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import DEFAULT_FAKES, FakePreparer, make_config

from atomloss.cli import main
from atomloss.config import Config
from atomloss.results import ResultFile, ledger_path, replay
from atomloss.sim.engine import EngineOptions, run_config
from atomloss.sim.progress import ledger_progress
from atomloss.sim.shots import task_data_from_record

FAST = EngineOptions(min_task_seconds=0.0, progress_seconds=3600.0, poll_seconds=0.05)


def run(cfg: Config, out: Path, **kw: Any) -> ResultFile:
    preparer = FakePreparer(cfg, DEFAULT_FAKES)
    return run_config(
        cfg, config_path=None, out=out, workers=2, preparer=preparer, options=FAST, **kw
    )


def test_tables_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = make_config()
    out = tmp_path / "results" / "r.json"
    result = run(cfg, out)
    (tmp_path / "results" / "notes.json").write_text('{"not": "a result"}')
    assert main(["status", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"{out}: done, 2 points (2 done)")
    for pt in result.points:
        for label, s in pt.decoders.items():
            row = next(line for line in text.splitlines() if f" {label} " in f" {line} " and
                       f" {s.shots} " in f" {line} " and f" {s.errors} " in line)  # fmt: skip
            assert f"{s.ler:.4g}" in row and f"{s.ler_se:.4g}" in row
    assert main(["status", "--json", str(tmp_path / "results")]) == 0
    [entry] = json.loads(capsys.readouterr().out)  # notes.json is skipped
    assert entry["path"] == str(out) and entry["status"] == "done"
    naive = entry["points"][1]["decoders"]["naive"]
    want = result.points[1].decoders["naive"]
    assert (naive["shots"], naive["errors"], naive["unmatched"]) == (want.shots, want.errors, 0)
    assert naive["ler"] == pytest.approx(want.ler) and naive["status"] == "done"
    # Named files that are not results, and paths that find nothing, are errors.
    assert main(["status", str(tmp_path / "results" / "notes.json")]) == 3
    assert main(["status", str(tmp_path / "missing")]) == 3


def test_in_progress_counts_from_the_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = make_config()
    full = tmp_path / "full.json"
    run(cfg, full)
    lines = ledger_path(full).read_bytes().splitlines(keepends=True)
    loop_done = [i for i, line in enumerate(lines) if b'"t":"loop_done"' in line]
    cut = loop_done[0] + 4  # a few tasks into the next loop of a point
    partial = tmp_path / "partial" / "r.json"
    partial.parent.mkdir()
    ledger_path(partial).write_bytes(b"".join(lines[:cut]) + lines[cut][:10])  # torn last line
    run(cfg, partial, points=())  # replay only: writes the partial result, runs nothing
    records = replay(ledger_path(partial))
    progress = ledger_progress(ledger_path(partial), 1)
    assert not progress.locked and progress.records == len(records)
    # Direct count: tasks after each point's last loop_done.
    want: dict[tuple[int, int], dict[str, list[int]]] = {}
    loops: dict[tuple[int, int], int] = {}
    for rec in records[1:]:
        key = (rec["pt"][0], rec["pt"][1])
        if rec["t"] == "loop_done":
            loops[key] = loops.get(key, 0) + 1
            want[key] = {}
        elif rec["t"] == "task":
            data = task_data_from_record(rec, 1)
            for label, d in data.decoders.items():
                n, e = want.setdefault(key, {}).get(label, [0, 0])
                want[key][label] = [n + data.hi - data.lo, e + int(np.count_nonzero(d.fail))]
    for key, pt in progress.points.items():
        assert pt.loop == loops.get(key, 0)
        assert {lab: [pt.patterns[lab], pt.errors[lab]] for lab in pt.patterns} == want.get(key, {})
    assert main(["status", "--ledger", str(partial)]) == 0
    text = capsys.readouterr().out
    assert "ledger: " in text and "no run holds it" in text and "in progress" in text
    assert main(["status", "--ledger", "--json", str(partial)]) == 0
    [entry] = json.loads(capsys.readouterr().out)
    running = [pt for pt in entry["points"] if pt["status"] == "running"]
    assert running and all("in_progress" in pt for pt in running)


def test_results_of_another_sample_layout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A result of another sample layout (``rng_layout`` 2) is summarised like any other; its
    header line names the layout."""
    out = tmp_path / "r.json"
    result = run(make_config(), out)
    other = tmp_path / "other.json"
    result.rng_layout = 2
    result.save(other)
    assert main(["status", str(out), str(other)]) == 0
    text = capsys.readouterr().out
    first, second = (line for line in text.splitlines() if line.startswith(str(tmp_path)))
    assert "rng_layout" not in first and ", rng_layout 2, updated " in second
    pt = next(pt for pt in result.points if pt.decoders)
    s = next(iter(pt.decoders.values()))
    assert text.count(f" {s.shots} ") >= 2 and f"{s.ler:.4g}" in text
    assert main(["status", "--json", str(other)]) == 0
    [entry] = json.loads(capsys.readouterr().out)
    assert entry["rng_layout"] == 2
