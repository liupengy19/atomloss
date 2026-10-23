"""Circuits rebuilt from the stored spec and noise against ``circuits/`` (regression fixtures).

Every circuit of ``circuits/index.json`` must reproduce its stored text byte for byte, its
counts, its DEM (full precision) and the full-precision ``I_ERROR[loss]`` rates of ``loss/``.
"""

from __future__ import annotations

import gzip
import hashlib
from typing import Any

import numpy as np
import pytest
import stim
from golden_data import GOLDEN, build_entry, index, sha256_text

pytestmark = pytest.mark.golden


def _entries() -> list[Any]:
    if not (GOLDEN / "circuits" / "index.json").is_file():
        reason = "golden fixtures missing; run tools/make_fixtures.py"
        return [pytest.param(None, marks=pytest.mark.skip(reason=reason))]
    return [pytest.param(e, id=name) for name, e in index().items()]


@pytest.mark.parametrize("entry", _entries())
def test_circuit(entry: dict[str, Any]) -> None:
    bundle = build_entry(entry)
    want = gzip.decompress((GOLDEN / entry["file"]).read_bytes()).decode()
    got = str(bundle.circuit)
    if got != want:
        got_lines, want_lines = got.split("\n"), want.split("\n")
        first = next(
            (i for i, (a, b) in enumerate(zip(got_lines, want_lines, strict=False)) if a != b),
            min(len(got_lines), len(want_lines)),
        )
        pytest.fail(
            f"line {first}: got {got_lines[first : first + 1]} want {want_lines[first : first + 1]}"
        )
    assert hashlib.sha256(want.encode()).hexdigest() == entry["sha256"]
    assert bundle.sha256 == entry["sha256"]
    assert bundle.circuit.num_detectors == entry["num_detectors"]
    assert bundle.circuit.num_observables == entry["num_observables"]
    assert bundle.circuit.num_qubits == entry["num_qubits"]
    # The text has 6 significant digits; the DEM text has full precision.
    assert sha256_text(bundle.circuit.detector_error_model()) == entry["dem_sha256"]


@pytest.mark.parametrize("entry", _entries())
def test_loss_probabilities(entry: dict[str, Any]) -> None:
    """The full-precision ``I_ERROR[loss]`` arguments, loss id by loss id."""
    path = GOLDEN / "loss" / f"{entry['name']}.npz"
    if not path.is_file():
        pytest.skip(f"no loss fixture for {entry['name']}")
    probs = [
        inst.gate_args_copy()[0]
        for inst in build_entry(entry).circuit
        if isinstance(inst, stim.CircuitInstruction)
        and inst.name == "I_ERROR"
        and inst.tag == "loss"
        for _ in inst.targets_copy()
    ]
    with np.load(path) as z:
        want = z["loss_prob"]
    assert want.dtype == np.float64
    assert np.array_equal(np.asarray(probs, dtype=np.float64), want)
