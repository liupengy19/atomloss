"""atomloss.loss against ``loss/`` and ``regen/``: loss tables, derived circuits, regenerated patterns.

Circuits are rebuilt from the stored spec and full-precision noise, so loss probabilities and DEM
hashes compare exactly. The random regen patterns are redrawn with ``draw_patterns`` from the
manifest's seed and count.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from golden_data import GOLDEN, bundle, manifest, section_names, sha256_text

from atomloss.config.enums import PatternType
from atomloss.config.schema import PatternSpec
from atomloss.loss import LossModel, circuit_from_loss_events, draw_patterns, gauge_tolerant_dem

pytestmark = pytest.mark.golden

TABLES = ("loss_to_gate", "gate_to_loss", "loss_to_measurement", "measurement_to_loss")
# Hand-picked regen patterns plus this many random ones get a DEM check in the default suite.
FAST_RANDOM_DEMS = 4

LOSS_CASES = section_names("loss")
REGEN_CASES = section_names("regen")


@functools.cache
def model(name: str) -> LossModel:
    return LossModel.from_circuit(bundle(name).circuit)


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


@pytest.mark.parametrize("name", LOSS_CASES)
def test_loss_tables(name: str) -> None:
    got = model(name)
    with np.load(GOLDEN / "loss" / f"{name}.npz") as want:
        assert got.num_gates == int(want["num_gates"])
        assert got.num_measurements == int(want["num_measurements"])
        assert got.num_loss == len(want["loss_prob"])
        np.testing.assert_array_equal(got.loss_prob, want["loss_prob"])
        for table in TABLES:
            csr = getattr(got, table)
            np.testing.assert_array_equal(csr.indptr, want[f"{table}_indptr"], err_msg=table)
            np.testing.assert_array_equal(csr.indices, want[f"{table}_indices"], err_msg=table)
            assert csr.indptr.dtype == np.int64 and csr.indices.dtype == np.int32


@pytest.mark.parametrize("name", LOSS_CASES)
def test_derived_circuits(name: str) -> None:
    meta = json.loads((GOLDEN / "loss" / f"{name}.json").read_text())
    assert sha256_text(model(name).circuit_without_loss) == meta["circuit_without_loss_sha256"]
    assert sha256_text(model(name).pauli_free_circuit) == meta["pauli_free_sha256"]


def _check_regen(name: str, with_dem: Callable[[str], bool]) -> None:
    entries = json.loads((GOLDEN / "regen" / f"{name}.json").read_text())
    for entry in entries:
        regen = circuit_from_loss_events(model(name), entry["events"])
        assert sha256_text(regen) == entry["circuit_sha256"], entry["label"]
        if with_dem(entry["label"]):
            assert sha256_text(gauge_tolerant_dem(regen)) == entry["dem_sha256"], entry["label"]


def _fast_label(label: str) -> bool:
    return not label.startswith("random_") or int(label.split("_")[1]) < FAST_RANDOM_DEMS


@pytest.mark.parametrize("name", REGEN_CASES)
def test_regen(name: str) -> None:
    _check_regen(name, _fast_label)


@pytest.mark.slow
@pytest.mark.parametrize("name", REGEN_CASES)
def test_regen_all_dems(name: str) -> None:
    _check_regen(name, lambda label: True)


@pytest.mark.parametrize("name", REGEN_CASES)
def test_regen_random_patterns(name: str) -> None:
    """The stored random patterns are those ``draw_patterns`` draws from the manifest's seed."""
    params = manifest()["parameters"]
    entries = json.loads((GOLDEN / "regen" / f"{name}.json").read_text())
    stored = [e["events"] for e in entries if e["label"].startswith("random_")]
    rng = np.random.default_rng(params["regen_seed"])
    patterns = draw_patterns(
        model(name),
        params["regen_random_patterns"],
        rng,
        PatternSpec(type=PatternType.BERNOULLI),
    )
    assert stored == [np.flatnonzero(row).tolist() for row in patterns]


def test_regen_accepts_plain_circuit() -> None:
    name = REGEN_CASES[0] if REGEN_CASES else pytest.skip("no regen fixtures")
    entry = json.loads((GOLDEN / "regen" / f"{name}.json").read_text())[-1]
    regen = circuit_from_loss_events(bundle(name).circuit, entry["events"])
    assert sha256_text(regen) == entry["circuit_sha256"]
