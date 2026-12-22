"""``atomloss run`` end to end with the real decoders (subprocesses, Gurobi).

``configs/all_decoders_d3.toml`` decodes the same d=3 MIDSWAP shots with Envelope-MLE, Average-MLE,
Envelope-Matching, Marginal-Matching, Naive Matching and Envelope-BP. The statistics must not depend on the
number of workers, on a SIGKILL of the scheduler or on a Ctrl-C (both resumed), and must be sane.
A d=5 Envelope-MLE point with tiny limits exercises the solver limits, the in-process deadline and
the watchdog. Runs go through subprocesses: the scheduler forks its workers, and the pytest process
may hold a Gurobi environment (``gurobi_env``), which forked children must never inherit.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from atomloss.config import config_hash, load_config
from atomloss.results import ResultFile, ledger_path, replay

pytestmark = pytest.mark.gurobi

CONFIGS = Path(__file__).with_name("configs")
CONFIG = CONFIGS / "all_decoders_d3.toml"
LABELS = ("mle", "avg", "em", "marg", "naive", "bp")


def atomloss_run(tmp_path: Path, results: str, *args: str) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "atomloss",
        "run",
        str(CONFIG),
        "--configs-root",
        str(CONFIGS),
        "--results-root",
        str(tmp_path / results),
        "--log-dir",
        str(tmp_path / "logs"),
        "--log-level",
        "WARNING",
        *args,
    ]
    env = dict(os.environ, ATOMLOSS_CACHE_DIR=str(tmp_path / "cache"))
    return subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
    )


def finish(proc: subprocess.Popen[bytes], code: int = 0) -> str:
    out, err = proc.communicate(timeout=600)
    assert proc.returncode == code, err.decode()
    return out.decode()


def result_of(tmp_path: Path, results: str) -> ResultFile:
    return ResultFile.load(tmp_path / results / "all_decoders_d3.json")  # validates


def view(result: ResultFile) -> dict[tuple[int, int], Any]:
    """Everything but timings."""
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
            pt.extra["decoder_status"],
        )
    return out


def interrupt_after(tmp_path: Path, results: str, tasks: int, sig: str) -> None:
    proc = atomloss_run(tmp_path, results, "--points", "p=1", "--workers", "4")
    ledger = ledger_path(tmp_path / results / "all_decoders_d3.json")
    deadline = time.monotonic() + 300
    while not (ledger.exists() and ledger.read_bytes().count(b'"t":"task"') >= tasks):
        assert proc.poll() is None and time.monotonic() < deadline, "no progress"
        time.sleep(0.02)
    if sig == "kill":
        proc.kill()
        proc.wait(30)
    else:
        os.killpg(proc.pid, signal.SIGINT)  # a terminal Ctrl-C (process group)
        finish(proc, 130)
    assert result_of(tmp_path, results).status == "running"
    assert replay(ledger)[0]["t"] == "header"


@pytest.mark.slow
def test_all_decoders_end_to_end(tmp_path: Path, gurobi_env: object) -> None:
    del gurobi_env  # skips without a license
    cfg = load_config(CONFIG)
    # Workers 2 vs 7: identical statistics.
    finish(atomloss_run(tmp_path, "w2", "--points", "p=1", "--workers", "2"))
    finish(atomloss_run(tmp_path, "w7", "--points", "p=1", "--workers", "7"))
    ref = result_of(tmp_path, "w2")
    assert view(result_of(tmp_path, "w7")) == view(ref)
    assert [pt.key for pt in ref.points] == [(3, 1)]  # --points
    assert ref.config_hash == config_hash(load_config(ref.config)) == config_hash(cfg)
    assert ref.status == "done" and ref.provenance["engine"]["crashes"] == 0

    # SIGKILL of the scheduler, and a terminal Ctrl-C, mid-loop: resume gives the same result.
    for sig in ("kill", "int"):
        interrupt_after(tmp_path, sig, 8, sig)
        finish(atomloss_run(tmp_path, sig, "--points", "p=1", "--workers", "3"))
        assert view(result_of(tmp_path, sig)) == view(ref), sig

    # Sane statistics: every decoder decoded the same shots; Envelope-MLE beats Naive Matching.
    pt = ref.points[0]
    stats = {label: pt.decoders[label] for label in LABELS}
    assert {s.shots for s in stats.values()} == {sum(pt.loop_shots)}
    for s in stats.values():
        assert 0.0 < s.ler < 0.5 and s.hard_timeouts == 0
    mle, naive = stats["mle"], stats["naive"]
    assert mle.ler + 2 * math.sqrt(mle.ler_var + naive.ler_var) < naive.ler
    assert all(p.shots == mle.shots for p in pt.paired.values()) and len(pt.paired) == 15

    # --max-shots truncates the loop; --dry-run prints the plan and writes nothing.
    finish(atomloss_run(tmp_path, "cap", "--points", "p=1", "--max-shots", "600", "--workers", "4"))
    capped = result_of(tmp_path, "cap").points[0]
    assert capped.loop_shots == [600] and capped.status in ("done", "max_shots")
    out = finish(atomloss_run(tmp_path, "dry", "--dry-run", "--workers", "4"))
    assert "loop 0   1000 shots = 1000 patterns x m=1 in 4 blocks of <= 256 patterns" in out
    assert not (tmp_path / "dry").exists()


D5_LIMITS = {
    "schema": "atomloss/1",
    "code": {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
    "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
    | dict.fromkeys(("loss", "idle_loss", "herald_flip"), 0.25),
    "sweep": {"distances": [5], "p": [0.0124]},
    "sampling": {"seed": 5, "block_patterns": 64},
    "stopping": {"min_errors": 10**6, "first_loop_shots": 96, "max_shots": 96},
    "decoders": {
        "tl": {"type": "envelope_mle", "time_limit": 0.002},  # Gurobi TimeLimit
        "hard": {"type": "envelope_mle", "hard_timeout": 0.01},  # in-process deadline
        "naive": {"type": "naive_matching"},
    },
    "runtime": {"chunk_seconds": 0.5},
}

RUN_WITH_GRACE = """
import json, sys
from pathlib import Path
from atomloss.config import load_config
from atomloss.sim.engine import EngineOptions, run_config
cfg = load_config(json.loads(sys.argv[1]))
options = EngineOptions(hard_timeout_grace=float(sys.argv[3]), poll_seconds=0.02)
run_config(cfg, config_path=None, out=Path(sys.argv[2]), workers=6, options=options)
"""


def test_solver_limits_deadline_and_watchdog_with_envelope_mle(
    tmp_path: Path, gurobi_env: object
) -> None:
    """Tiny limits on a d=5 Envelope-MLE point: TimeLimit -> solver timeouts (the incumbent or the
    naive prediction), deadline -> hard timeouts (naive prediction); with no watchdog grace the
    watchdog also kills workers mid-solve, and the run still completes with the same counts."""
    del gurobi_env
    env = dict(os.environ, ATOMLOSS_CACHE_DIR=str(tmp_path / "cache"))
    results = {}
    for grace in ("5.0", "0.0"):
        out = tmp_path / f"g{grace}.json"
        cmd = [sys.executable, "-c", RUN_WITH_GRACE, json.dumps(D5_LIMITS), str(out), grace]
        proc = subprocess.run(cmd, env=env, capture_output=True, timeout=600)
        assert proc.returncode == 0, proc.stderr.decode()
        results[grace] = ResultFile.load(out)
    for grace, result in results.items():
        pt = result.points[0]
        assert pt.status == "max_shots" and pt.loop_shots == [96]
        tl, hard, naive = (pt.decoders[label] for label in ("tl", "hard", "naive"))
        assert tl.solver_timeouts > 48 and tl.hard_timeouts == 0, grace
        assert hard.hard_timeouts > 48 and hard.solver_timeouts == 0, grace
        assert hard.shots == tl.shots == naive.shots == 96
        assert result.provenance["engine"]["crashes"] == 0
    assert results["5.0"].provenance["engine"]["hard_timeout_kills"] == 0
    assert results["0.0"].provenance["engine"]["hard_timeout_kills"] > 0
