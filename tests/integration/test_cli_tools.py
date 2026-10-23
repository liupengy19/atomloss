"""``atomloss circuit`` / ``info`` / ``bench`` / ``tune`` (several configs) and the circuit
inspection helpers."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitBundle, build_circuit, exact_text, visualize as viz
from atomloss.cli import bench as bench_cli, circuit as circuit_cli, info as info_cli, main
from atomloss.config import config_hash, decoder_hash, load_config, physics_hash, save_config
from atomloss.loss import LossModel, circuit_from_loss_events, gauge_tolerant_dem
from atomloss.loss.model import flat_instructions

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((ROOT / "configs" / "examples").glob("*.toml"))
QUICK = ROOT / "configs" / "examples" / "quick.toml"
POINT = ["-d", "3", "--p-index", "0"]


def cli(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture(scope="module")
def quick() -> CircuitBundle:
    cfg = load_config(QUICK)
    return build_circuit(cfg.circuit_spec(), 3, cfg.points()[0].noise)


# ------------------------------------------------------------------------------------------------
# atomloss circuit


def test_formats_match_visualize() -> None:
    assert circuit_cli.DIAGRAMS == viz.DIAGRAMS


@pytest.mark.parametrize("fmt", circuit_cli.FORMATS)
def test_circuit_every_format(tmp_path: Path, quick: CircuitBundle, fmt: str) -> None:
    out = tmp_path / f"circuit.{fmt}"
    assert main(["circuit", str(QUICK), *POINT, "-f", fmt, "-o", str(out)]) == 0
    text = out.read_text()
    model = LossModel.from_circuit(quick.circuit)
    if fmt == "stim":
        assert text == exact_text(quick.circuit) + "\n"
        assert stim.Circuit(text) == quick.circuit
    elif fmt == "crumble":
        assert text.strip() == viz.to_crumble_url(quick)
    elif fmt == "dem":
        expected = model.circuit_without_loss.detector_error_model()
        assert stim.DetectorErrorModel(text) == expected
    elif fmt == "stats":
        assert "detectors     76: X_0 36, Z_0 40" in text
        assert "loss sites    673: reset 85, gate 456, idle 132" in text
    elif fmt == "matchgraph-3d":
        assert "accessors" in json.loads(text)
    elif fmt.endswith("-svg"):
        assert text.startswith("<svg")
    else:
        assert len(text) > 1000


def test_circuit_stats_json(capsys: pytest.CaptureFixture[str], quick: CircuitBundle) -> None:
    code, out, _ = cli(capsys, "circuit", QUICK, *POINT, "-f", "stats", "--json")
    assert code == 0
    s = json.loads(out)
    assert (s["d"], s["p_index"], s["rounds"], s["num_patches"]) == (3, 0, 9, 1)
    assert s["circuit_sha256"] == s["bundle_sha256"] == quick.sha256
    assert s["num_detectors"] == 76 and s["detectors_by_tag"] == {"X_0": 36, "Z_0": 40}
    assert s["num_measurements"] == 85 == s["heralded_measurements"]
    assert s["observables"] == [{"index": 0, "tag": "Z_0", "records": 3}]
    assert s["qubits_by_role"] == {"data": 9, "ancilla": 8}
    loss = s["loss_sites"]
    assert loss["total"] == LossModel.from_circuit(quick.circuit).num_loss
    assert loss["by_kind"]["gate"] == 2 * s["operations"]["CX"]
    assert loss["by_kind"]["reset"] == s["operations"]["R"] + s["operations"]["RX"]
    assert sum(loss["by_role"].values()) == loss["total"] == sum(loss["by_kind_role"].values())
    assert s["ticks"] == 71 and 0 < s["depth"] <= s["ticks"]


def test_circuit_decoder_filter(capsys: pytest.CaptureFixture[str], quick: CircuitBundle) -> None:
    code, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--decoder", "naive")
    assert code == 0
    assert stim.Circuit(out) == quick.filtered(["Z_0"], "")
    code, out, _ = cli(
        capsys, "circuit", QUICK, *POINT, "--decoder", "naive", "-f", "stats", "--json"
    )
    s = json.loads(out)
    assert s["num_detectors"] == 40 and s["detectors_by_tag"] == {"Z_0": 40}
    assert s["view"]["decoder"] == "naive"


def test_circuit_strip_loss_and_noiseless(
    capsys: pytest.CaptureFixture[str], quick: CircuitBundle
) -> None:
    model = LossModel.from_circuit(quick.circuit)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--strip-loss")
    assert stim.Circuit(out) == model.circuit_without_loss
    assert "I_ERROR" not in out
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--noiseless")
    assert stim.Circuit(out) == model.pauli_free_circuit
    assert "DEPOLARIZE" not in out and "I_ERROR[loss]" in out
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--noiseless", "--strip-loss")
    ideal = stim.Circuit(out)
    assert not any(i.name.endswith("_ERROR") or "DEPOLARIZE" in i.name for i in ideal)
    assert ideal.detector_error_model().num_errors == 0
    assert ideal.num_detectors == quick.num_detectors
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--noiseless", "--strip-loss", "-f", "dem")
    assert stim.DetectorErrorModel(out).num_errors == 0


def test_circuit_loss_events(capsys: pytest.CaptureFixture[str], quick: CircuitBundle) -> None:
    events = [3, 17, 200]
    regen = circuit_from_loss_events(quick.circuit, events)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--loss-events", "200,3,17")
    assert out == exact_text(regen) + "\n"
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--loss-events", "3,17,200", "-f", "dem")
    assert out == str(gauge_tolerant_dem(regen)) + "\n"
    # Pauli-free regeneration keeps the randomization of lost measurements.
    model = LossModel.from_circuit(quick.circuit)
    pauli_free = circuit_from_loss_events(LossModel.from_circuit(model.pauli_free_circuit), events)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--loss-events", "3,17,200", "--noiseless")
    assert stim.Circuit(out) == pauli_free and "X_ERROR(0.5)" in out and "DEPOLARIZE" not in out
    _, out, _ = cli(
        capsys, "circuit", QUICK, *POINT, "--loss-events", "3,17,200", "-f", "stats", "--json"
    )
    s = json.loads(out)
    ids = np.asarray(events)
    lost = np.flatnonzero(model.loss_to_measurement.mask(ids, model.num_measurements)).tolist()
    assert s["pattern"] == {
        "events": events,
        "dropped_gates": int(model.loss_to_gate.mask(ids, model.num_gates).sum()),
        "lost_measurements": lost,
    }
    assert s["loss_sites"]["total"] == 0 and s["noise"]["X_ERROR"] == len(lost)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--loss-events", "", "-f", "stim")
    assert stim.Circuit(out) == model.circuit_without_loss


def test_circuit_flat_coords(capsys: pytest.CaptureFixture[str], quick: CircuitBundle) -> None:
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "--flat-coords", "--spacing", "10")
    assert stim.Circuit(out) == viz.flat_coords(quick, 10)
    assert cli(capsys, "circuit", QUICK, *POINT, "--spacing", "10")[1] == out
    _, auto, _ = cli(capsys, "circuit", QUICK, *POINT, "--flat-coords")
    assert stim.Circuit(auto) == viz.flat_coords(quick)
    coords = [i for i in flat_instructions(stim.Circuit(out)) if i.name == "QUBIT_COORDS"]
    assert coords and all(len(i.gate_args_copy()) == 2 for i in coords)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "-f", "crumble", "--no-flat-coords")
    assert out.strip() == viz.to_crumble_url(quick, flat=False)
    _, out, _ = cli(capsys, "circuit", QUICK, *POINT, "-f", "detslice-svg", "--tick", "3:6")
    assert out.startswith("<svg")
    assert out.rstrip() == viz.diagram(quick, "detslice-svg", tick=range(3, 6)).rstrip()


def test_circuit_off_sweep_point(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = cli(capsys, "circuit", QUICK, "-d", "5", "-p", "0.004", "-f", "stats", "--json")
    assert code == 0
    s = json.loads(out)
    assert (s["d"], s["p"], s["p_index"]) == (5, 0.004, -1)
    _, out, _ = cli(capsys, "circuit", QUICK, "-d", "3", "-p", "0.01", "-f", "stats", "--json")
    assert json.loads(out)["p_index"] == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["-d", "4", "--p-index", "0"],  # MIDSWAP needs odd d
        ["-d", "3", "--p-index", "2"],
        ["-d", "3", "-p", "0.9"],
        [*POINT, "--decoder", "nope"],
        [*POINT, "--loss-events", "100000"],
        [*POINT, "--json"],
        [*POINT, "--tick", "3"],
        [*POINT, "-f", "crumble", "--no-flat-coords", "--spacing", "5"],
    ],
)
def test_circuit_errors(capsys: pytest.CaptureFixture[str], extra: list[str]) -> None:
    code, _, err = cli(capsys, "circuit", QUICK, *extra)
    assert code == 3 and err.startswith("error:")


def test_circuit_usage_errors(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = cli(capsys, "circuit", tmp_path / "missing.toml", *POINT)
    assert code == 3 and "cannot read" in err
    with pytest.raises(SystemExit):
        main(["circuit", str(QUICK), "-d", "3"])  # -p or --p-index required
    with pytest.raises(SystemExit):
        main(["circuit", str(QUICK), "-d", "3", "-p", "0.01", "--p-index", "0"])


# ------------------------------------------------------------------------------------------------
# Inspection helpers


def _noise(quick: CircuitBundle, **rates: float):
    return dataclasses.replace(quick.noise, **rates)


def test_loss_sites_split_fused_gate_and_idle_loss(quick: CircuitBundle) -> None:
    """Equal gate and idle loss without idle Pauli noise fuse into one I_ERROR[loss]."""
    distinct = build_circuit(quick.spec, 3, _noise(quick, idle_pauli=0.0, idle_loss=0.002))
    fused = build_circuit(quick.spec, 3, _noise(quick, idle_pauli=0.0, idle_loss=quick.noise.loss))
    assert len(fused.circuit) < len(distinct.circuit)
    a, b = viz.loss_sites(distinct), viz.loss_sites(fused)
    assert [(s.qubit, s.kind, s.tick) for s in a] == [(s.qubit, s.kind, s.tick) for s in b]
    assert Counter(s.kind for s in b) == Counter(s.kind for s in viz.loss_sites(quick))
    assert [s.event for s in b] == list(range(len(b)))
    flat = [
        t.value
        for i in flat_instructions(fused.circuit)
        if i.tag == "loss"
        for t in i.targets_copy()
    ]
    assert [s.qubit for s in b] == flat


def test_loss_sites_roles_follow_ablation(quick: CircuitBundle) -> None:
    spec = dataclasses.replace(quick.spec, loss_on_data=False)
    bundle = build_circuit(spec, 3, quick.noise)
    summary = viz.circuit_summary(bundle)
    assert set(summary["loss_sites"]["by_role"]) == {"ancilla"}
    roles = viz.qubit_roles(bundle)
    assert roles.count("data") == 9 and len(roles) == bundle.circuit.num_qubits
    assert "idle" not in summary["loss_sites"]["by_kind"]  # idle loss only hits data qubits


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_qubit_roles_of_examples(path: Path) -> None:
    cfg = load_config(path)
    pt = cfg.points()[0]
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    roles = viz.qubit_roles(bundle)
    data = roles.count("data")
    planar = not cfg.code.variant.is_toric
    assert data == bundle.num_patches * (pt.d**2 if planar else 2 * pt.d**2)
    summary = viz.circuit_summary(bundle)
    assert summary["loss_sites"]["total"] == LossModel.from_circuit(bundle.circuit).num_loss
    assert sum(summary["detectors_by_tag"].values()) >= bundle.num_detectors


# ------------------------------------------------------------------------------------------------
# atomloss info


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_info_examples(capsys: pytest.CaptureFixture[str], path: Path) -> None:
    cfg = load_config(path)
    code, out, _ = cli(capsys, "info", path, "--json")
    assert code == 0
    data = json.loads(out)
    assert data["normalized"] == json.loads(json.dumps(cfg.to_dict()))
    assert data["hashes"]["config"] == config_hash(cfg)
    assert data["hashes"]["physics"] == physics_hash(cfg)
    assert data["hashes"]["decoders"] == {lab: decoder_hash(cfg, lab) for lab in cfg.decoders}
    points = cfg.points()
    assert [(r["d"], r["p_index"]) for r in data["points"]] == [(p.d, p.p_index) for p in points]
    spec = cfg.circuit_spec()
    for row, pt in zip(data["points"], points, strict=True):
        bundle = build_circuit(spec, pt.d, pt.noise)
        assert row["sha256"] == bundle.sha256 and row["rounds"] == bundle.rounds
        assert row["num_detectors"] == bundle.num_detectors
    assert len(data["filters"]) == len(cfg.decoders) * len(cfg.sweep.distances)
    for f in data["filters"]:
        dcfg = cfg.decoders[f["label"]]
        bundle = build_circuit(spec, f["d"], points[0].noise)
        assert f["detectors"] == len(bundle.detector_columns(dcfg.detectors))
        assert f["observable_index"] == bundle.observable_index(dcfg.observable)
    assert "calibration" not in data
    code, out, _ = cli(capsys, "info", path)
    assert code == 0 and "decoder filters" in out and data["hashes"]["config"] in out


def test_info_points_and_errors(capsys: pytest.CaptureFixture[str]) -> None:
    path = ROOT / "configs" / "examples" / "memory_midswap.toml"
    code, out, _ = cli(capsys, "info", path, "--points", "d=5", "p=1:3", "--json")
    assert code == 0
    assert [(r["d"], r["p_index"]) for r in json.loads(out)["points"]] == [(5, 1), (5, 2)]
    assert cli(capsys, "info", path, "--points", "d=9")[0] == 3
    assert cli(capsys, "info", path, "--decoders", "nope", "--calibrate")[0] == 3
    assert cli(capsys, "info", path, "--calibrate", "0")[0] == 3


def test_info_calibrate(capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    argv = ("info", QUICK, "--calibrate", "64", "--decoders", "naive", "--workers", "4")
    code, out, _ = cli(capsys, *argv, "--json")
    assert code == 0
    cal = json.loads(out)["calibration"]
    assert cal["shots"] == 64 and cal["workers"] == 4 and len(cal["points"]) == 2
    for pc in cal["points"]:
        dec = pc["decoders"]["naive"]
        assert dec["error"] is None and dec["kind"] == "matching"
        assert pc["shots"] == 64 and 0 <= dec["errors"] <= 64
        assert dec["expected_shots"] >= 2000 and pc["expected_shots"] == dec["expected_shots"]
        assert pc["expected_core_seconds"] > 0
    assert cal["expected_wall_seconds"] == pytest.approx(cal["expected_core_seconds"] / 4)
    code, out, _ = cli(capsys, *argv)
    assert code == 0 and "calibration (64 shots per point" in out and "core-h" in out


def test_expected_shots_follows_the_stopping_rule() -> None:
    cfg = load_config(QUICK)  # min_errors 50, loops 2000, 3000, 4000, ..., max_shots 20000
    s, sampling = cfg.stopping, cfg.sampling
    assert info_cli.expected_shots(0.5, s, sampling) == 2000
    assert info_cli.expected_shots(0.01, s, sampling) == 5000  # 20 + 30 errors
    assert info_cli.expected_shots(1e-9, s, sampling) == 20000  # max_shots
    many = dataclasses.replace(s, min_loops=3)
    assert info_cli.expected_shots(0.5, many, sampling) == 9000


class _FailingPreparer:
    def __call__(self, label, bundle, cfg, /, *, map_fn):
        raise RuntimeError(f"cannot prepare {label}")


def test_calibrate_and_bench_report_failing_decoders(quick: CircuitBundle) -> None:
    cfg = load_config(QUICK)
    pt = cfg.points()[0]
    cal = info_cli.calibrate(cfg, [pt], [quick], ["naive"], shots=8, preparer=_FailingPreparer())
    (dc,) = cal.points[0].decoders
    assert "cannot prepare naive" in dc.error and cal.points[0].expected_shots == 0
    assert "error: RuntimeError" in cal.text(cfg.stopping)
    res = bench_cli.bench(cfg, pt, ["naive"], shots=8, repeat=1, preparer=_FailingPreparer())
    assert "cannot prepare naive" in res.decoders[0].error
    assert "error: RuntimeError" in res.text()


# ------------------------------------------------------------------------------------------------
# atomloss bench


def test_bench_naive(capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    argv = ("bench", QUICK, "-d", "3", "--p-index", "1", "--shots", "40", "--repeat", "2")
    code, out, _ = cli(capsys, *argv, "--decoders", "naive", "--json")
    assert code == 0
    data = json.loads(out)
    assert data["point"] == {"d": 3, "p": 0.01, "p_index": 1, "rounds": 9}
    assert data["shots"] == 40 and len(data["sampler"]["seconds"]) == 2
    assert data["sampler"]["shots_per_second"] > 0
    naive = data["decoders"]["naive"]
    assert naive["kind"] == "matching" and naive["shots"] == 40 and naive["error"] is None
    assert set(naive["shot_ms"]) == {"mean", "p50", "p95", "max"}
    assert naive["batch_ms"] > 0 and naive["status"] == {"ok": 40}
    # The per-shot predictions agree with decoding the same shots in one call.
    cfg = load_config(QUICK)
    pt = cfg.points()[1]
    bundle = build_circuit(cfg.circuit_spec(), 3, pt.noise)
    sampler, _ = bench_cli.make_sampler(cfg, bundle, pt)
    (batch,) = bench_cli.sample_blocks(sampler, cfg, pt, 40)
    prepared = bench_cli.make_preparer(None)("naive", bundle, cfg.decoders["naive"], map_fn=map)
    session = prepared.open()
    pred = session.decode(batch).pred
    assert naive["errors"] == int((pred != batch.obs_bool()[:, 0]).sum())
    code, out, _ = cli(capsys, *argv, "--decoders", "naive")
    assert code == 0 and "shots/s" in out and "naive_matching" in out


def test_bench_rounds_up_to_whole_patterns(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cfg = load_config(QUICK)
    raw = cfg.to_dict()
    raw["sampling"]["shots_per_pattern"] = 3
    raw["sampling"]["block_patterns"] = 2
    path = tmp_path / "m3.toml"
    save_config(load_config(raw), path)
    argv = ("bench", path, *POINT, "--shots", "10", "--repeat", "1", "--decoders", "naive")
    code, out, _ = cli(capsys, *argv, "--no-cache", "--json")
    assert code == 0
    data = json.loads(out)
    assert data["shots"] == 12 and data["sampler"]["blocks"] == 2  # 4 patterns of m=3
    assert data["decoders"]["naive"]["shots"] == 12


def test_bench_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(capsys, "bench", QUICK, *POINT, "--decoders", "nope")[0] == 3
    assert cli(capsys, "bench", QUICK, *POINT, "--shots", "0")[0] == 3
    assert cli(capsys, "bench", QUICK, "-d", "2", "--p-index", "0")[0] == 3


@pytest.mark.gurobi
def test_bench_and_calibrate_milp(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch, gurobi_env
) -> None:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    code, out, _ = cli(capsys, "bench", QUICK, *POINT, "--shots", "6", "--repeat", "1", "--json")
    assert code == 0
    mle = json.loads(out)["decoders"]["mle"]
    assert mle["kind"] == "milp" and mle["batch_ms"] is None and mle["shots"] == 6
    code, out, _ = cli(capsys, "info", QUICK, "--calibrate", "6", "--json")
    assert code == 0
    for pc in json.loads(out)["calibration"]["points"]:
        assert pc["decoders"]["mle"]["error"] is None


# ------------------------------------------------------------------------------------------------
# atomloss tune: several configs


def tuning_config(variant: str) -> dict[str, Any]:
    """A tiny Envelope-Matching tuning config (one point, d = 3)."""
    multipliers = dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
    return {
        "schema": "atomloss/1",
        "meta": {
            "tags": {"search": "demo", "variant": variant.lower(), "composition": "p0.5_l0.5"}
        },
        "code": {"variant": variant, "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
        "noise": multipliers | dict.fromkeys(("loss", "idle_loss", "herald_flip"), 0.25),
        "sweep": {"distances": [3], "p": [0.02]},
        "sampling": {"seed": 7, "block_patterns": 64},
        "decoders": {"em": {"type": "envelope_matching", "detectors": ["Z_0"]}},
    }


def test_tune_many_configs_into_a_weights_table(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "configs" / "tuning"
    for variant in ("SWAP", "MIDSWAP"):
        save_config(load_config(tuning_config(variant)), root / f"{variant.lower()}.toml")
    (root / "manifest.txt").write_text("swap.toml\nmidswap.toml\n")
    argv = ["tune", "configs/tuning/manifest.txt", "--decoder", "em", "--values-dir", "values"]
    argv += ["--shots", "100", "--maxfev", "3", "--workers", "1"]
    table = ["--table", "weights.toml", "--table-keys", "search,variant,composition"]

    code, out, _ = cli(capsys, *argv, "--jobs", "2", *table)
    assert code == 0, out
    assert "tune: 2 configs: 2 new" in out and "2 at a time, 1 workers each" in out
    assert "tune: 2 done, 0 failed" in out and "wrote weights.toml: 2 of 2 configs" in out
    values = {v: tmp_path / "values" / "tuning" / f"{v}.toml" for v in ("swap", "midswap")}
    for name, path in values.items():
        doc = tomllib.loads(path.read_text())
        assert doc["complete"] is True and doc["config"] == f"configs/tuning/{name}.toml"
        assert doc["settings"]["shots"] == 100 and doc["settings"]["maxfev"] == 3
        log = path.with_suffix(".log").read_text()
        assert log.startswith("$ ") and "--values-out values/tuning/" in log
    weights = tomllib.loads((tmp_path / "weights.toml").read_text())
    assert weights["keys"] == ["search", "variant", "composition"]
    for name, path in values.items():
        entry = weights["demo"][name]["p0.5_l0.5"]
        doc = tomllib.loads(path.read_text())
        assert entry["config_hash"] == doc["config_hash"]
        assert [entry["d3"]["w_time"], entry["d3"]["w_space"]] == doc["weights"]["d3"]
        assert entry["d3"]["p"] == 0.02 and entry["d3"]["shots"] == 100

    # Rerun: both values files are complete, so nothing is tuned and the table is unchanged.
    before = {path: path.read_text() for path in values.values()}
    text = (tmp_path / "weights.toml").read_text()
    code, out, _ = cli(capsys, *argv, "--jobs", "2", *table)
    assert code == 0 and "2 skip" in out and "nothing to tune" in out
    assert {path: path.read_text() for path in values.values()} == before
    assert (tmp_path / "weights.toml").read_text() == text
    code, out, _ = cli(capsys, *argv, "--no-skip-existing", "--dry-run")
    assert code == 0 and "2 retune" in out and "complete: tuned afresh" in out

    # Tags are meta (not hashed): relabelling a config keys its table anew without retuning.
    raw = tuning_config("SWAP")
    raw["meta"]["tags"]["variant"] = "swap_alt"
    save_config(load_config(raw), root / "swap.toml")
    code, out, _ = cli(capsys, *argv, *table)
    assert code == 0 and "2 skip" in out
    assert set(tomllib.loads((tmp_path / "weights.toml").read_text())["demo"]) == {
        "midswap",
        "swap_alt",
    }

    # --collect-only reports configs without a complete values file (exit 2).
    values["midswap"].unlink()
    code, out, _ = cli(capsys, *argv, "--collect-only", *table)
    assert code == 2 and "wrote weights.toml: 1 of 2 configs" in out
    assert "left out configs/tuning/midswap.toml: no values file" in out
    assert list(tomllib.loads((tmp_path / "weights.toml").read_text())["demo"]) == ["swap_alt"]
