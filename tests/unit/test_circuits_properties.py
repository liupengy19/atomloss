"""Physical-validity properties of every variant x experiment x basis, for fixed and alternating
CNOT orders."""

from __future__ import annotations

import itertools
import time
from collections import Counter

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.enums import Basis, Experiment, Order, Variant

Z, X = Basis.Z, Basis.X
ORDERS = {
    "fixed": ((Order.N0,), (Order.Z0,)),
    "alt": ((Order.N0, Order.N3), (Order.Z0, Order.Z3)),
}
# (experiment, bases, [(detector filter, observable filter)] whose graphlike distance must be d)
COMBOS = {
    "memZ": (Experiment.MEMORY, (Z,), [("Z_0", "Z_0")]),
    "memX": (Experiment.MEMORY, (X,), [("X_0", "X_0")]),
    "memZZ": (Experiment.MEMORY, (Z, Z), [("Z_0", "Z_0"), ("Z_1", "Z_1")]),
    "cnotZZ": (Experiment.TRANSVERSAL_CNOT, (Z, Z), [("Z_0", "Z_0"), ("Z_1", "Z_1")]),
    "cnotXX": (Experiment.TRANSVERSAL_CNOT, (X, X), [("X_0", "X_0"), ("X_1", "X_1")]),
    "cnotZX": (Experiment.TRANSVERSAL_CNOT, (Z, X), [("Z_0", "Z_0"), ("X_1", "X_1")]),
    "teleport": (Experiment.TELEPORTATION, (Z, X, Z), [("", "")]),
}
PAULI = NoiseRates(
    reset=0.001,
    gate1=0.001,
    gate2=0.002,
    measure=0.003,
    idle_pauli=0.004,
    loss=0.0,
    idle_loss=0.0,
    herald_flip=0.0,
)
ZERO = NoiseRates(
    reset=0.0,
    gate1=0.0,
    gate2=0.0,
    measure=0.0,
    idle_pauli=0.0,
    loss=0.0,
    idle_loss=0.0,
    herald_flip=0.0,
)
LOSSY = NoiseRates(
    reset=0.001,
    gate1=0.001,
    gate2=0.002,
    measure=0.003,
    idle_pauli=0.004,
    loss=0.005,
    idle_loss=0.006,
    herald_flip=0.0,
)


def insts(circuit: stim.Circuit) -> list[stim.CircuitInstruction]:
    out = [circuit[i] for i in range(len(circuit))]
    assert all(isinstance(i, stim.CircuitInstruction) for i in out)
    return out  # type: ignore[return-value]


def small_d(variant: Variant) -> int:
    return 4 if variant.is_toric else 3


def make_spec(variant: Variant, order: str, combo: str, **kw) -> CircuitSpec:
    exp, bases, _ = COMBOS[combo]
    xo, zo = ORDERS[order]
    return CircuitSpec(
        variant=variant,
        experiment=exp,
        bases=bases,
        x_order=xo,
        z_order=zo,
        rounds_per_distance=1,
        **kw,
    )


def parsed_tags(circuit: stim.Circuit) -> tuple[list[tuple[str, ...]], list[str]]:
    dets = [tuple(i.tag.split(",")) for i in insts(circuit) if i.name == "DETECTOR"]
    obs = [i.tag for i in insts(circuit) if i.name == "OBSERVABLE_INCLUDE"]
    return dets, obs


def assert_valid(b: CircuitBundle, filters) -> None:
    c = b.circuit
    # Pauli noise: stim refuses non-deterministic detectors/observables.
    dem = c.detector_error_model(decompose_errors=False)
    assert dem.num_detectors == c.num_detectors == b.num_detectors
    assert dem.num_observables == c.num_observables == b.num_observables
    # Tag tables agree with the circuit text.
    dets, obs = parsed_tags(c)
    assert list(b.detector_tags) == dets
    assert list(b.observable_tags) == obs
    assert all(t.split("_")[0] in ("X", "Z") for tags in dets for t in tags)
    for flt_det, flt_obs in filters:
        sub = b.filtered([flt_det] if flt_det else [], flt_obs)
        sub_dem = sub.detector_error_model(decompose_errors=False)
        assert len(sub_dem.shortest_graphlike_error()) == b.d, (flt_det, flt_obs)


CASES = [
    pytest.param(v, o, c, id=f"{v.name}-{o}-{c}")
    for v, o, c in itertools.product(Variant, ORDERS, COMBOS)
]


@pytest.mark.parametrize(("variant", "order", "combo"), CASES)
def test_valid_circuit(variant, order, combo):
    spec = make_spec(variant, order, combo)
    b = build_circuit(spec, small_d(variant), PAULI)
    assert_valid(b, COMBOS[combo][2])
    # Loss-free noiseless circuit: every detector and observable is deterministic.
    ideal = build_circuit(spec, small_d(variant), ZERO).circuit
    det, obs = ideal.compile_detector_sampler(seed=1).sample(256, separate_observables=True)
    assert not det.any() and not obs.any()
    # Loss placeholders do not change the stabilizer structure.
    lossy = build_circuit(spec, small_d(variant), LOSSY)
    assert lossy.circuit.num_detectors == b.circuit.num_detectors
    assert lossy.detector_tags == b.detector_tags


@pytest.mark.parametrize("variant", list(Variant))
@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("combo", ["memZ", "memX"])
def test_memory_distance_d5(variant, order, combo):
    d = 6 if variant.is_toric else 5
    b = build_circuit(make_spec(variant, order, combo), d, PAULI)
    assert_valid(b, COMBOS[combo][2])


@pytest.mark.parametrize(
    ("variant", "flags"),
    [
        (Variant.SWAP, {"noiseless_final_round": True}),
        (Variant.METEORSWAP, {"noiseless_final_round": True, "noiseless_init": True}),
        (Variant.METEOR, {"noiseless_init": True, "x_error_instead_of_depolarize": True}),
        (Variant.MIDSWAP, {"noiseless_final_round": True, "x_error_instead_of_depolarize": True}),
    ],
)
@pytest.mark.parametrize("order", list(ORDERS))
def test_ablations_stay_valid(variant, flags, order):
    b = build_circuit(make_spec(variant, order, "memZ", **flags), 3, PAULI)
    assert_valid(b, [("Z_0", "Z_0")])


def test_detector_counts_memory():
    for variant, d in [(Variant.ROTATED, 3), (Variant.METEOR, 5), (Variant.TORIC_MIDSWAP, 4)]:
        rounds = 2 * d
        b = build_circuit(CircuitSpec(variant=variant, rounds_per_distance=2), d, PAULI)
        n_checks = d * d if variant.is_toric else (d * d - 1)
        assert b.rounds == rounds
        assert b.num_detectors == rounds * n_checks + n_checks // 2
        assert len(b.detector_columns(["Z_0"])) == (rounds + 1) * (n_checks // 2)
        assert len(b.detector_columns(["X_0"])) == rounds * (n_checks // 2)


def test_transversal_cnot_tags():
    b = build_circuit(
        CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT), 3, PAULI
    )
    counts = Counter(",".join(t) for t in b.detector_tags)
    assert set(counts) == {"X_0", "X_1", "Z_0", "Z_1", "Z_0,Z_1"}
    assert b.observable_tags == ("Z_0", "Z_1")


def _rounds_of_shuttles(circuit: stim.Circuit, data: set[int]) -> list[Counter]:
    """Data qubits moved by SWAP[SHUTTLING_SWAP] in each round (rounds end at DETECTORs)."""
    rounds, cur, swapped = [], Counter(), False
    for inst in insts(circuit):
        if inst.name == "SWAP" and inst.tag == "SHUTTLING_SWAP":
            ts = [t.value for t in inst.targets_copy()]
            cur.update(q for q in ts if q in data)
            swapped = True
        elif inst.name == "DETECTOR" and swapped:
            rounds.append(cur)
            cur, swapped = Counter(), False
    return rounds


@pytest.mark.parametrize("variant", [Variant.METEOR, Variant.METEORSWAP])
@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("d", [3, 5])
def test_meteor_refreshes_every_data_atom_each_round(variant, order, d):
    """R ancillas follow each round's swap-layer offset, so every data atom moves once per round."""
    b = build_circuit(make_spec(variant, order, "memZ"), d, PAULI)
    data = set(range(d * d))
    rounds = _rounds_of_shuttles(b.circuit, data)
    assert len(rounds) == d
    for moved in rounds:
        assert set(moved) == data and set(moved.values()) == {1}


def test_midswap_alternating_refreshes_complement():
    b = build_circuit(make_spec(Variant.MIDSWAP, "alt", "memZ"), 3, PAULI)
    r0, r1 = _rounds_of_shuttles(b.circuit, set(range(9)))[:2]
    assert len(r0) == len(r1) == 6
    assert set(r0) | set(r1) == set(range(9))


def _last_round_slice(b: CircuitBundle) -> list[stim.CircuitInstruction]:
    ops = insts(b.circuit)
    last_t = b.rounds - 1
    ends = {}
    for i, inst in enumerate(ops):
        if inst.name == "DETECTOR":
            t = int(inst.gate_args_copy()[2])
            ends.setdefault(t, i)
    return ops[ends[last_t - 1] : ends[last_t]]


@pytest.mark.parametrize(
    "variant", [Variant.ROTATED, Variant.SWAP, Variant.MIDSWAP, Variant.METEOR, Variant.METEORSWAP]
)
def test_noiseless_final_round_has_no_noise(variant):
    """Nested ideal sections keep the whole final round noiseless (incl. idle noise)."""
    spec = CircuitSpec(variant=variant, noiseless_final_round=True, rounds_per_distance=1)
    b = build_circuit(spec, 3, LOSSY)
    names = {inst.name for inst in _last_round_slice(b)}
    assert names.isdisjoint({"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "I_ERROR"})
    assert "CX" in names


def test_loss_mask_applies_per_patch():
    spec = CircuitSpec(
        variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT, loss_on_data=False
    )
    b = build_circuit(spec, 3, LOSSY, rounds=2)
    data = set(range(9)) | set(range(17, 26))
    lost = {t.value for i in insts(b.circuit) if i.name == "I_ERROR" for t in i.targets_copy()}
    assert lost and lost.isdisjoint(data)


def test_meteor_idle_locations():
    """METEOR boundary handling adds no data-idle locations."""

    def idle_targets(variant: Variant) -> int:
        noise = NoiseRates(
            reset=0,
            gate1=0,
            gate2=0,
            measure=0,
            idle_pauli=0.005,
            loss=0,
            idle_loss=0,
            herald_flip=0,
        )
        c = build_circuit(CircuitSpec(variant=variant), 3, noise).circuit
        return sum(
            len(i.targets_copy())
            for i in insts(c)
            if i.name == "DEPOLARIZE1" and i.gate_args_copy() == [0.005]
        )

    meteor, mswap, midswap = (
        idle_targets(v) for v in (Variant.METEOR, Variant.METEORSWAP, Variant.MIDSWAP)
    )
    assert meteor == mswap < midswap


def test_toric_midswap_alternating():
    """TORIC_MIDSWAP with alternating orders (d=4, N0/N3, 4 rounds) has a valid DEM."""
    spec = CircuitSpec(
        variant=Variant.TORIC_MIDSWAP,
        x_order=(Order.N0, Order.N3),
        z_order=(Order.Z0, Order.Z3),
    )
    b = build_circuit(spec, 4, ZERO, rounds=4)
    b.circuit.detector_error_model()
    assert b.circuit.num_qubits == 32 and b.circuit.num_observables == 1


def test_invalid_inputs():
    with pytest.raises(ValueError, match="even distance"):
        build_circuit(CircuitSpec(variant=Variant.TORIC_MIDSWAP), 5, PAULI)
    with pytest.raises(ValueError, match="d >= 3"):
        build_circuit(CircuitSpec(variant=Variant.ROTATED), 2, PAULI)
    with pytest.raises(ValueError, match="different offsets"):
        build_circuit(
            CircuitSpec(variant=Variant.METEOR, x_order=(Order.N1,), z_order=(Order.Z0,)), 3, PAULI
        )
    with pytest.raises(ValueError, match="at least one round"):
        build_circuit(CircuitSpec(variant=Variant.ROTATED), 3, PAULI, rounds=0)


def test_build_d9_fast():
    spec = CircuitSpec(
        variant=Variant.MIDSWAP,
        x_order=(Order.N0, Order.N3),
        z_order=(Order.Z0, Order.Z3),
        rounds_per_distance=3,
    )
    build_circuit(spec, 3, LOSSY)  # warm up imports
    t0 = time.perf_counter()
    b = build_circuit(spec, 9, LOSSY)
    assert time.perf_counter() - t0 < 1.0
    assert b.rounds == 27 and b.circuit.num_qubits == 161
    assert np.all(np.diff(b.detector_columns(["Z_0"])) > 0)


# Every (x, z) order pair whose X and Z offsets agree in both swap layers (layer 0 and layer 3),
# plus multi-round cycles that change the swap-layer offset from round to round.
_SAME_CLASS = [
    ((x,), (z,))
    for k in range(4)
    for x in (Order[f"Z{k}"], Order[f"N{k}"])
    for z in (Order[f"Z{k}"], Order[f"N{k}"])
]
_CYCLES = [
    ((Order.N0, Order.N3), (Order.Z0, Order.Z3)),
    ((Order.Z1, Order.N2), (Order.N1, Order.Z2)),
    ((Order.N1, Order.Z3, Order.N0), (Order.Z1, Order.N3, Order.Z0)),
]
_REFERENCE = {Variant.METEOR: Variant.MIDSWAP, Variant.METEORSWAP: Variant.SWAP}


def _memory_distance(variant: Variant, basis: Basis, x_order, z_order, d: int) -> int:
    """Graphlike distance of a basis-filtered memory DEM (one round per distance)."""
    spec = CircuitSpec(
        variant=variant, bases=(basis,), x_order=x_order, z_order=z_order, rounds_per_distance=1
    )
    tag = f"{basis.value}_0"
    sub = build_circuit(spec, d, PAULI).filtered([tag], tag)
    return len(sub.detector_error_model().shortest_graphlike_error())


@pytest.mark.parametrize("variant", list(_REFERENCE))
@pytest.mark.parametrize(
    ("x_order", "z_order"),
    [pytest.param(x, z, id="/".join(o.name for o in x + z)) for x, z in _SAME_CLASS + _CYCLES],
)
def test_meteor_any_consistent_orders(variant, x_order, z_order):
    """Boundary teleportation follows each round's swap layer for every valid order.

    METEOR (METEORSWAP) must have exactly the circuit distance of MIDSWAP (SWAP) with the same
    orders, in both bases, and move every data atom exactly once per round.
    """
    d = 3
    hook_free = all(
        x.name[0] == "N" and z.name[0] == "Z" for x, z in zip(x_order, z_order, strict=True)
    )
    for basis in (Z, X):
        got = _memory_distance(variant, basis, x_order, z_order, d)
        assert got == _memory_distance(_REFERENCE[variant], basis, x_order, z_order, d), basis
        if hook_free:
            assert got == d
    spec = CircuitSpec(variant=variant, x_order=x_order, z_order=z_order, rounds_per_distance=2)
    ideal = build_circuit(spec, d, ZERO).circuit
    det, obs = ideal.compile_detector_sampler(seed=3).sample(64, separate_observables=True)
    assert not det.any() and not obs.any()
    rounds = _rounds_of_shuttles(build_circuit(spec, d, PAULI).circuit, set(range(d * d)))
    assert len(rounds) == 2 * d
    for moved in rounds:
        assert set(moved) == set(range(d * d)) and set(moved.values()) == {1}


def _heralded(circuit: stim.Circuit) -> tuple[int, int]:
    """(loss events, loss events never followed by a readout of the atom carrying them).

    Loss moves with SWAP[SHUTTLING_SWAP] and is cleared by a measurement of its atom.
    """
    pending: dict[int, int] = {}
    n = 0
    for inst in insts(circuit):
        qs = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if inst.name == "I_ERROR" and inst.tag == "loss":
            for q in qs:
                pending[q] = pending.get(q, 0) + 1
            n += len(qs)
        elif inst.name == "SWAP" and inst.tag == "SHUTTLING_SWAP":
            for a, b in itertools.batched(qs, 2, strict=True):
                pending[a], pending[b] = pending.get(b, 0), pending.get(a, 0)
        elif inst.name in ("M", "MX"):
            for q in qs:
                pending[q] = 0
    return n, sum(pending.values())


@pytest.mark.parametrize("variant", list(Variant))
@pytest.mark.parametrize("combo", ["memZ", "memX", "cnotZX", "teleport"])
def test_every_loss_is_heralded(variant, combo):
    """Each loss event follows its gate, and its atom is eventually read out."""
    b = build_circuit(make_spec(variant, "alt", combo), small_d(variant), LOSSY)
    n, unheralded = _heralded(b.circuit)
    assert n > 0 and unheralded == 0
    ops = insts(b.circuit)
    for i, inst in enumerate(ops):
        if inst.name != "I_ERROR":
            continue
        lost = {t.value for t in inst.targets_copy()}
        noise, gate = ops[i - 1], ops[i - 2]
        assert lost <= {t.value for t in noise.targets_copy()}
        if inst.gate_args_copy() == [LOSSY.loss]:  # gate loss: gate, its Pauli noise, loss
            assert noise.name in ("DEPOLARIZE1", "DEPOLARIZE2") and gate.name in ("R", "RX", "CX")
            assert lost <= {t.value for t in gate.targets_copy()}
        else:  # idle loss: idle Pauli noise on the same data qubits, then the end of the step
            assert inst.gate_args_copy() == [LOSSY.idle_loss]
            assert noise.gate_args_copy() == [LOSSY.idle_pauli]
            assert ops[i + 1].name == "TICK"
