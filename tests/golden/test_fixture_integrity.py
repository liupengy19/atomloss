"""Integrity of the regression fixtures written by ``tools/make_fixtures.py``.

These tests check the fixture files themselves (manifest and hashes, formats, shapes and internal
consistency), not atomloss behaviour; ``test_decoder_fixture_integrity`` does the same for
``decoders/``. They skip when the fixtures are absent.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import stim
from golden_data import (
    CASES,
    SECTIONS,
    TIE_TOLERANCE,
    index,
    load_batch,
    manifest,
    spec_from_json,
    spec_to_json,
    unpack,
)

from atomloss.circuits.spec import CircuitSpec, NoiseRates

pytestmark = pytest.mark.golden

LOSS_TABLES = ("loss_to_gate", "gate_to_loss", "loss_to_measurement", "measurement_to_loss")
GATES_1Q = {"H", "X", "Y", "Z", "S", "S_DAG", "SQRT_Y", "SQRT_Y_DAG"}
GATES_2Q = {"CX", "CZ", "SWAP"}
PARAMETERS = {
    "prod_config",
    "prod_p",
    "prod_seed",
    "regen_seed",
    "regen_random_patterns",
    "regen_dense_stride",
    "shot_cases",
    "decoder_shots",
    "mip_gap",
    "time_limit",
    "threads",
    "tie_tolerance",
    "envelope_weights",
}


def field_names(cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_hex64(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def csr_rows(npz: Any, table: str) -> tuple[np.ndarray, np.ndarray]:
    indptr, indices = npz[f"{table}_indptr"], npz[f"{table}_indices"]
    assert indptr.dtype == np.int64 and indices.dtype == np.int32
    assert indptr[0] == 0 and indptr[-1] == len(indices) and np.all(np.diff(indptr) >= 0)
    return indptr, indices


def csr_pairs(indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """(row, col) pairs of a CSR matrix, int64 [nnz, 2]."""
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return np.stack([rows, indices.astype(np.int64)], axis=1)


def sorted_pairs(pairs: np.ndarray) -> np.ndarray:
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


@pytest.fixture(scope="module")
def circuits(golden_dir: Path) -> dict[str, stim.Circuit]:
    out = {}
    for name, entry in index().items():
        text = gzip.decompress((golden_dir / entry["file"]).read_bytes()).decode()
        assert sha256(text.encode()) == entry["sha256"], name
        out[name] = stim.Circuit(text)
    return out


def loss_args(circuit: stim.Circuit) -> list[float]:
    """The I_ERROR[loss] argument of every loss id, in flat target order."""
    probs: list[float] = []
    for inst in circuit:
        assert isinstance(inst, stim.CircuitInstruction)
        if inst.tag == "loss":
            assert inst.name == "I_ERROR"
            probs += [inst.gate_args_copy()[0]] * len(inst.targets_copy())
    return probs


def count_gates(circuit: stim.Circuit) -> int:
    n = 0
    for inst in circuit:
        assert isinstance(inst, stim.CircuitInstruction)
        if inst.name in GATES_1Q:
            n += len(inst.targets_copy())
        elif inst.name in GATES_2Q:
            n += len(inst.targets_copy()) // 2
    return n


# --------------------------------------------------------------------------------------------


def test_manifest(golden_dir: Path) -> None:
    m = manifest()
    assert m["format"] == "atomloss.fixtures/1"
    assert m["generator"] == "tools/make_fixtures.py"
    assert isinstance(m["atomloss"], str)
    assert {"python", "numpy", "scipy", "stim", "pymatching", "gurobipy"} <= set(m["versions"])
    assert m["sections"] == list(SECTIONS)
    assert set(m["parameters"]) == PARAMETERS
    listed = m["sha256"]
    on_disk = {
        p.relative_to(golden_dir).as_posix()
        for p in golden_dir.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    assert on_disk == set(listed)
    assert {"README.md", "circuits/index.json"} <= on_disk
    for rel, digest in listed.items():
        assert sha256((golden_dir / rel).read_bytes()) == digest, rel


def test_parameters(golden_dir: Path) -> None:
    """The manifest parameters describe the files."""
    params = manifest()["parameters"]
    assert params["tie_tolerance"] == TIE_TOLERANCE
    assert params["mip_gap"] == 0.0 and params["threads"] == 1
    prod = [e for e in index().values() if e["name"].endswith("_prod")]
    assert prod and all(e["p"] == params["prod_p"] for e in prod)
    shot_cases = {s["circuit"]: s for s in params["shot_cases"]}
    assert sorted(shot_cases) == sorted(p.stem for p in (golden_dir / "shots").glob("*.json"))
    for name, case in shot_cases.items():
        meta = json.loads((golden_dir / "shots" / f"{name}.json").read_text())
        assert {k: meta[k] for k in case} == case
    assert sorted(CASES) == sorted(p.name for p in (golden_dir / "decoders").iterdir())
    for case in CASES:
        meta = json.loads((golden_dir / "decoders" / case / "meta.json").read_text())
        assert meta["shots"]["first"] == params["decoder_shots"]
        assert case in shot_cases
        for info in meta["decoders"].values():
            cfg = info["config"]
            if "mip_gap" in cfg:
                assert cfg["mip_gap"] == params["mip_gap"]
                assert cfg["time_limit"] == params["time_limit"]
                assert cfg["gurobi_params"] == {"Threads": params["threads"]}
            if "weights" in cfg:
                weights = next(iter(cfg["weights"].values()))
                assert weights in params["envelope_weights"].values()


def test_circuit_index() -> None:
    keys = {"name", "spec", "d", "noise", "noise_multipliers", "p", "file", "sha256", "dem_sha256"}
    keys |= {"num_detectors", "num_observables", "num_qubits"}
    for name, entry in index().items():
        assert set(entry) == keys, name
        assert entry["file"] == f"circuits/{name}.stim.gz"
        assert set(entry["spec"]) == field_names(CircuitSpec)
        spec = spec_from_json(entry["spec"])
        assert spec_to_json(spec) == entry["spec"], name
        assert set(entry["noise"]) == field_names(NoiseRates)
        noise = NoiseRates(**entry["noise"])
        scaled = NoiseRates.scaled(NoiseRates(**entry["noise_multipliers"]), entry["p"])
        assert noise == scaled, name  # bit-exact floats
        if spec.variant.is_toric:
            assert entry["d"] % 2 == 0


def test_circuit_files(circuits: dict[str, stim.Circuit]) -> None:
    for name, entry in index().items():
        circuit = circuits[name]
        assert is_hex64(entry["sha256"]) and is_hex64(entry["dem_sha256"])
        assert circuit.num_detectors == entry["num_detectors"], name
        assert circuit.num_observables == entry["num_observables"], name
        assert circuit.num_qubits == entry["num_qubits"], name
        assert entry["num_observables"] == len(entry["spec"]["bases"]) or (
            entry["spec"]["experiment"] == "TELEPORTATION" and entry["num_observables"] == 1
        )


def test_loss_tables(golden_dir: Path, circuits: dict[str, stim.Circuit]) -> None:
    names = sorted(p.stem for p in (golden_dir / "loss").glob("*.npz"))
    assert names and {p.stem for p in (golden_dir / "loss").glob("*.json")} == set(names)
    for name in names:
        circuit = circuits[name]
        npz = np.load(golden_dir / "loss" / f"{name}.npz")
        expected = {"loss_prob", "num_gates", "num_measurements"}
        expected |= {f"{t}_{part}" for t in LOSS_TABLES for part in ("indptr", "indices")}
        assert set(npz.files) == expected, name
        loss_prob = npz["loss_prob"]
        assert loss_prob.dtype == np.float64
        # Exact rates (the circuit text only keeps 6 significant digits).
        noise = index()[name]["noise"]
        assert set(loss_prob.tolist()) <= {noise["loss"], noise["idle_loss"]}, name
        np.testing.assert_allclose(loss_prob, loss_args(circuit), rtol=1e-5)
        n_loss, n_gates, n_meas = (
            len(loss_prob),
            int(npz["num_gates"]),
            int(npz["num_measurements"]),
        )
        assert n_meas == circuit.num_measurements and n_gates == count_gates(circuit), name
        shapes = {
            "loss_to_gate": (n_loss, n_gates),
            "gate_to_loss": (n_gates, n_loss),
            "loss_to_measurement": (n_loss, n_meas),
            "measurement_to_loss": (n_meas, n_loss),
        }
        pairs = {}
        for table, (rows, cols) in shapes.items():
            indptr, indices = csr_rows(npz, table)
            assert len(indptr) == rows + 1, (name, table)
            assert indices.size == 0 or (indices.min() >= 0 and indices.max() < cols)
            pairs[table] = csr_pairs(indptr, indices)
            same_row = pairs[table][1:, 0] == pairs[table][:-1, 0]
            assert np.all(np.diff(indices)[same_row] > 0), (name, table)  # rows ascending
        for forward, backward in (
            ("loss_to_gate", "gate_to_loss"),
            ("loss_to_measurement", "measurement_to_loss"),
        ):
            np.testing.assert_array_equal(
                sorted_pairs(pairs[forward]), sorted_pairs(pairs[backward][:, ::-1])
            )
        assert np.all(np.diff(npz["loss_to_measurement_indptr"]) <= 1)
        meta = json.loads((golden_dir / "loss" / f"{name}.json").read_text())
        assert set(meta) == {"circuit_without_loss_sha256", "pauli_free_sha256"}
        assert all(is_hex64(v) for v in meta.values())


def test_regen(golden_dir: Path) -> None:
    files = sorted((golden_dir / "regen").glob("*.json"))
    params = manifest()["parameters"]
    assert files
    for path in files:
        name = path.stem
        n_loss = int(np.load(golden_dir / "loss" / f"{name}.npz")["loss_prob"].size)
        entries = json.loads(path.read_text())
        labels = [e["label"] for e in entries]
        assert len(set(labels)) == len(labels)
        assert {"empty", "first", "last", "dense"} <= set(labels)
        randoms = [label for label in labels if label.startswith("random_")]
        assert randoms == [f"random_{i:02d}" for i in range(params["regen_random_patterns"])]
        for entry in entries:
            assert set(entry) == {"label", "events", "circuit_sha256", "dem_sha256"}
            events = entry["events"]
            assert events == sorted(set(events)) and all(0 <= e < n_loss for e in events)
            assert is_hex64(entry["circuit_sha256"]) and is_hex64(entry["dem_sha256"])
        dense = next(e for e in entries if e["label"] == "dense")
        assert dense["events"] == list(range(0, n_loss, params["regen_dense_stride"]))
        empty = next(e for e in entries if e["label"] == "empty")
        loss_meta = json.loads((golden_dir / "loss" / f"{name}.json").read_text())
        # The empty pattern regenerates the loss-free circuit.
        assert empty["circuit_sha256"] == loss_meta["circuit_without_loss_sha256"]
        assert name in index()


def test_shots(golden_dir: Path, circuits: dict[str, stim.Circuit]) -> None:
    files = sorted((golden_dir / "shots").glob("*.json"))
    assert files
    for path in files:
        meta = json.loads(path.read_text())
        assert set(meta) == {
            "circuit",
            "n_patterns",
            "m",
            "seed",
            "sampler",
            "p",
            "noise_multipliers",
        }
        assert meta["sampler"] == "ReferenceSampler"
        entry = index()[meta["circuit"]]
        assert meta["p"] == entry["p"] and meta["noise_multipliers"] == entry["noise_multipliers"]
        npz = np.load(path.with_suffix(".npz"))
        assert set(npz.files) == {"det", "obs", "herald", "loss_patterns", "n_patterns", "m"}
        batch = load_batch(path.with_suffix(".npz"))
        n_pat, m = meta["n_patterns"], meta["m"]
        assert (batch.n_patterns, batch.m) == (n_pat, m)
        n_shots = n_pat * m
        loss = np.load(golden_dir / "loss" / f"{meta['circuit']}.npz")
        n_loss, n_meas = loss["loss_prob"].size, circuits[meta["circuit"]].num_measurements
        shapes = {
            "det": (entry["num_detectors"], -(-n_shots // 8)),
            "obs": (entry["num_observables"], -(-n_shots // 8)),
            "herald": (n_meas, -(-n_shots // 8)),
            "loss_patterns": (n_loss, -(-n_pat // 8)),
        }
        for key, shape in shapes.items():
            packed = npz[key]
            assert packed.dtype == np.uint8 and packed.shape == shape, key
            count = n_pat if key == "loss_patterns" else n_shots
            bits = unpack(packed, count)
            # padding bits are zero
            np.testing.assert_array_equal(np.packbits(bits.T, axis=1, bitorder="little"), packed)
        det, obs = batch.det_bool(), batch.obs_bool()
        assert 0.0 < det.mean() < 0.5 and np.all((obs.mean(axis=0) > 0) & (obs.mean(axis=0) < 1))
        # Herald flips relative to the measurements each shot's loss pattern loses.
        patterns = unpack(npz["loss_patterns"], n_pat)  # [n_patterns, L]
        l2m_ptr, l2m_idx = loss["loss_to_measurement_indptr"], loss["loss_to_measurement_indices"]
        lost = np.zeros((n_pat, n_meas), dtype=np.bool_)
        rows, events = np.nonzero(patterns)
        has = np.diff(l2m_ptr)[events] > 0
        lost[rows[has], l2m_idx[l2m_ptr[events[has]]]] = True
        flips = batch.herald_bool() ^ lost[batch.pattern_index()]  # replica-major shots
        rate = NoiseRates.scaled(NoiseRates(**meta["noise_multipliers"]), meta["p"]).herald_flip
        n = flips.size
        z = (flips.sum() - n * rate) / np.sqrt(n * rate * (1 - rate))
        assert abs(z) < 6, (meta["circuit"], z)
        # Loss events per pattern against the exact mean.
        count = patterns.sum(axis=1)
        mean = loss["loss_prob"].sum()
        var = (loss["loss_prob"] * (1 - loss["loss_prob"])).sum()
        assert abs(count.mean() - mean) / np.sqrt(var / n_pat) < 6, meta["circuit"]
