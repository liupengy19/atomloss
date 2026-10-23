"""CircuitBundle API (tags, filtering, hashing) and visualization helpers."""

from __future__ import annotations

import hashlib
import pickle
import sys

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit, exact_text, filter_circuit
from atomloss.circuits.visualize import auto_spacing, diagram, flat_coords, to_crumble_url
from atomloss.config.enums import Basis, Experiment, Variant

NOISE = NoiseRates(
    reset=0.001,
    gate1=0.001,
    gate2=0.002,
    measure=0.003,
    idle_pauli=0.004,
    loss=0.005,
    idle_loss=0.006,
    herald_flip=0.007,
)


@pytest.fixture(scope="module")
def cnot():
    spec = CircuitSpec(variant=Variant.MIDSWAP, experiment=Experiment.TRANSVERSAL_CNOT)
    return build_circuit(spec, 3, NOISE, rounds=3)


def reference_filter(
    circuit: stim.Circuit, det_tag: str | None, obs_tag: str | None
) -> stim.Circuit:
    """Direct single-tag filter: keep a DETECTOR / OBSERVABLE_INCLUDE only if its comma-separated
    tags contain ``det_tag`` / ``obs_tag`` (None keeps all of that kind)."""
    out = stim.Circuit()
    for inst in circuit:
        tags = inst.tag.split(",") if inst.tag else []
        wanted = {"DETECTOR": det_tag, "OBSERVABLE_INCLUDE": obs_tag}.get(inst.name)
        if wanted is None or wanted in tags:
            out.append(inst)
    return out


def test_bundle_fields(cnot):
    assert cnot.num_patches == 2 and cnot.rounds == 3 and cnot.d == 3
    assert cnot.sha256 == hashlib.sha256(str(cnot.circuit).encode()).hexdigest()
    assert len(cnot.detector_tags) == cnot.circuit.num_detectors
    assert cnot.observable_tags == ("Z_0", "Z_1")


def test_detector_columns(cnot):
    allcols = cnot.detector_columns([])
    assert allcols.dtype == np.int64
    assert np.array_equal(allcols, np.arange(cnot.circuit.num_detectors))
    z1 = cnot.detector_columns(["Z_1"])
    z0 = cnot.detector_columns(["Z_0"])
    both = cnot.detector_columns(["Z_0", "Z_1"])
    assert set(both) == set(z0) | set(z1) and len(set(z0) & set(z1)) > 0
    assert all("Z_1" in cnot.detector_tags[i] for i in z1)
    assert len(cnot.detector_columns(["nope"])) == 0


def test_observable_index(cnot):
    assert cnot.observable_index("Z_1") == 1
    with pytest.raises(ValueError):
        cnot.observable_index("")
    with pytest.raises(ValueError):
        cnot.observable_index("X_0")
    mem = build_circuit(CircuitSpec(variant=Variant.ROTATED, bases=(Basis.X,)), 3, NOISE)
    assert mem.observable_index("") == 0 and mem.observable_index("X_0") == 0


@pytest.mark.parametrize(
    ("dets", "obs"), [(["Z_1"], "Z_1"), (["Z_0"], ""), ([], "Z_0"), ([], ""), (["X_0"], "Z_1")]
)
def test_filtered_matches_reference_filter(cnot, dets, obs):
    got = cnot.filtered(dets, obs)
    want = reference_filter(cnot.circuit, dets[0] if dets else None, obs or None)
    assert str(got) == str(want)
    assert got.num_detectors == len(cnot.detector_columns(dets))
    # Observable indices are not renumbered.
    if obs == "Z_1":
        assert got.num_observables == 2
    assert filter_circuit(cnot.circuit, dets, obs) == got


def test_filtered_multiple_tags(cnot):
    got = cnot.filtered(["Z_0", "Z_1"], "")
    assert got.num_detectors == len(cnot.detector_columns(["Z_0", "Z_1"]))


@pytest.mark.parametrize("dets", [["Z_0"], ["Z_1"], ["X_0", "Z_1"], []])
def test_filtered_detectors_are_the_columns(cnot, dets):
    """Detector k of the filtered circuit is detector detector_columns(dets)[k] of the full one."""
    full = cnot.circuit.get_detector_coordinates()
    sub = cnot.filtered(dets, "").get_detector_coordinates()
    cols = cnot.detector_columns(dets)
    assert [sub[k] for k in range(len(sub))] == [full[int(c)] for c in cols]


def test_bare_string_tags_rejected(cnot):
    """A bare str is a Sequence[str] of characters; it would silently select nothing."""
    with pytest.raises(TypeError, match="sequence of tags"):
        cnot.detector_columns("Z_0")
    with pytest.raises(TypeError, match="sequence of tags"):
        cnot.filtered("Z_0", "Z_0")
    with pytest.raises(TypeError, match="sequence of tags"):
        filter_circuit(cnot.circuit, "Z_0", "")


def test_exact_text_and_pickle(cnot):
    noise = NoiseRates.scaled(NOISE, 0.0131 * 0.7)  # probabilities beyond 6 digits
    b = build_circuit(CircuitSpec(variant=Variant.METEOR), 3, noise)
    assert stim.Circuit(exact_text(b.circuit)) == b.circuit
    assert stim.Circuit(str(b.circuit)) != b.circuit  # str() rounds to 6 digits
    b2 = pickle.loads(pickle.dumps(b))
    assert b2.circuit == b.circuit and b2.sha256 == b.sha256
    assert b2.detector_tags == b.detector_tags and b2.spec == b.spec and b2.noise == b.noise
    odd = stim.Circuit("MPP X0*!Z1 Y2\nCX sweep[0] 1 rec[-1] 2\nM !3")
    assert stim.Circuit(exact_text(odd)) == odd


def test_flat_coords_and_crumble(cnot):
    assert auto_spacing(cnot.circuit) == 8.0
    flat = flat_coords(cnot, spacing=10)
    coords = flat.get_final_qubit_coordinates()
    assert coords[17] == [11.0, 1.0]
    dets = [i for i in flat if isinstance(i, stim.CircuitInstruction) and i.name == "DETECTOR"]
    det = next(i for i in dets if i.gate_args_copy()[0] > 10)
    assert len(det.gate_args_copy()) == 3
    assert str(flat).count("\n") == str(cnot.circuit).count("\n")
    url = to_crumble_url(cnot)
    assert url.startswith("https://algassert.com/crumble#circuit=")
    assert "<svg" in diagram(cnot, "timeline-svg")
    assert "<svg" in diagram(cnot, "detslice-svg", tick=range(5, 7))
    with pytest.raises(ValueError):
        diagram(cnot, "nonsense")


def test_spec_module_is_light():
    """atomloss.circuits.spec (used by atomloss.config) must not need numpy/stim."""
    code = (
        "import sys; import atomloss.circuits.spec; "
        "assert 'numpy' not in sys.modules and 'stim' not in sys.modules"
    )
    import subprocess

    subprocess.run([sys.executable, "-c", code], check=True)
