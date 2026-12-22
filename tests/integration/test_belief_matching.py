"""End-to-end check of the BMPE replay tools on a short run of the shipped config."""

import csv
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pymatching
import pytest

from atomloss.decoders.base import Status
from atomloss.results.io import load_result, shots_dir

ROOT = Path(__file__).resolve().parents[2]


def cnot_run(tmp_path: Path, study: str, composition: str, *options: str) -> Path:
    rel = Path("belief_matching", study, "transversal", composition + ".toml")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "atomloss",
            "run",
            str(ROOT / "configs" / rel),
            "--points",
            "d=3",
            *options,
            "--workers",
            "1",
            "--configs-root",
            str(ROOT / "configs"),
            "--results-root",
            str(tmp_path),
        ],
        env={**os.environ, "ATOMLOSS_CACHE_DIR": str(tmp_path / "cache")},
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    return tmp_path / rel.with_suffix(".json")


def small_run(tmp_path: Path, study: str) -> Path:
    return cnot_run(tmp_path, study, "p0.2_l0.8", "--max-shots", "128")


@pytest.mark.slow
def test_native_sweep_preserves_independent_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    tool = importlib.import_module("sweep_belief_matching")
    cnot_run(tmp_path, "tail", "p0.0_l1.0", "p=2")
    # Use one real grid point. The last loop contains BMPE shots only.
    (point,) = [
        row
        for row in tool.sweep_grid()
        if row[0].parts[-3:] == ("tail", "transversal", "p0.0_l1.0.toml")
        and row[2].d == 3
        and row[2].p_index == 2
    ]
    monkeypatch.setattr(tool, "sweep_grid", lambda: iter([point]))
    actual = tool.recover(tmp_path)
    with (tool.DATA / "sweep_loops.csv").open(newline="") as f:
        expected = [
            {**r, "index": "0"}
            for r in csv.DictReader(f)
            if (r["circuit"], r["part"], r["d"], r["eta"], r["p"])
            == ("transversal", "tail", "3", "1.0", "0.012")
        ]
    assert len(actual) == 4 and not actual[-1]["em_active"] and actual[-1]["bmpe_active"]
    assert [{k: str(v) for k, v in r.items()} for r in actual] == expected


def test_replay_with_both_cnot_controls(tmp_path: Path) -> None:
    path = small_run(tmp_path, "fixed")
    data = load_result(path).points[0]
    base = [
        sys.executable,
        str(ROOT / "tools/replay_belief_matching.py"),
        str(path),
        "--d",
        "3",
        "--comparator",
    ]
    for key, label in [("ip", "ebp_or_rt_av1"), ("z1", "ebp_z1_rt_av1")]:
        output = subprocess.check_output([*base, key], text=True)
        (row,) = csv.DictReader(output.splitlines())
        assert row["comparator"] == key and int(row["shots"]) == 128
        assert int(row["comparator_errors"]) == data.decoders[label].errors
        # Bin positions are BMPE, control, then EM. Recover each marginal separately.
        hist = np.array([int(v) for k, v in row.items() if k.startswith("h")]).reshape(3, 3, 3)
        assert hist.sum() == 64
        for j, decoder in enumerate(("ebp_rt_av1", label, "em_pub")):
            assert (hist * np.indices(hist.shape)[j]).sum() == data.decoders[decoder].errors
    # An input sidecar with a different pattern order must be rejected.
    (sidecar,) = shots_dir(path).glob("*.npz")
    with np.load(sidecar) as z:
        values = dict(z)
    # Move IP errors to different patterns without changing any marginal moments.
    label = "pred_ebp_or_rt_av1"
    truth = np.unpackbits(values["obs"][1], bitorder="little")
    failed = truth ^ np.unpackbits(values[label], bitorder="little")
    shifted = np.roll(failed.reshape(2, 64), 1, axis=1).ravel()
    np.savez(sidecar, **{**values, label: np.packbits(truth ^ shifted, bitorder="little")})
    failure = subprocess.run([*base, "ip"], capture_output=True, text=True)
    assert failure.returncode and "paired statistics" in failure.stderr and not failure.stdout

    values["pattern"] = values["pattern"][::-1]
    np.savez(sidecar, **values)
    failure = subprocess.run([*base, "ip"], capture_output=True, text=True)
    assert failure.returncode and "shot layout" in failure.stderr and not failure.stdout


@pytest.mark.gurobi
def test_milp_replay_on_both_replicas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gurobi_env
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    tool = importlib.import_module("replay_belief_matching")
    fixed = tool.Run.read(small_run(tmp_path, "fixed"), 3)
    milp = tool.Run.read(small_run(tmp_path, "milp"), 3)
    row = tool.replay(fixed, milp, "milp", 0)
    assert row["comparator_errors"] == milp.result.decoders["envelope_mle"].errors
    truth, pred, status = milp.read_bits("envelope_mle")
    assert not status.any()
    # Exercise the retry path without depending on a real timeout or changing the files.
    original = pred.copy()
    status[0, 0] = Status.TIMEOUT_NO_INCUMBENT
    status[1, 1] = Status.TIMEOUT_INCUMBENT
    pred[status != 0] ^= 1
    tool.retry(milp, truth, pred, status, 1)
    assert np.array_equal(pred, original)


@pytest.mark.parametrize("decoder", ["both", "compare"])
def test_timing_checks_both_decoders(tmp_path: Path, decoder: str) -> None:
    if decoder == "compare" and not hasattr(pymatching.Matching, "set_edge_weights"):
        pytest.skip("requires tools/build_pymatching.py")
    report = tmp_path / "timings" / "patch.csv"
    options = ["--comparison-csv", str(report)] if decoder == "compare" else []
    output = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "tools/time_belief_matching.py"),
            str(ROOT / "configs/belief_matching/fixed/transversal/p0.2_l0.8.toml"),
            "--decoder",
            decoder,
            "--d",
            "3",
            "--warmup",
            "10",
            "--shots",
            "50",
            "--repeat",
            "2",
            *options,
        ],
        cwd=tmp_path,
        env={**os.environ, "ATOMLOSS_PYMATCHING_IN_PLACE": "1"},
        text=True,
    )
    lines = output.splitlines()
    if decoder == "compare":
        assert len(lines) == 1
        assert all(k in lines[0] for k in ["rebuild", "in-place", "ms/shot", "speedup"])
        with report.open(newline="") as f:
            (row,) = csv.DictReader(f)
        assert row["repeat"] == "2" and row["pymatching"] == pymatching.__version__
        assert float(row["speedup"]) == pytest.approx(
            float(row["rebuild_ms_shot"]) / float(row["inplace_ms_shot"])
        )
        return
    assert [s.split()[0] for s in lines] == ["bmpe", "em"]
    assert all("ms/shot" in s and "ms/round" in s for s in lines)
