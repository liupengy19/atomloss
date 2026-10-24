"""atomloss.loss.frames: program tables, output contract, tiny exact circuits, exactness checks.

The numba samplers must keep ``LossSampler``'s batch contract (layout, replicas, forced patterns,
heralds, seeds) and its physics. Their models are checked here exactly: the port evaluation bit
for bit against a scalar reference of the masked-frame rules, the port model against stim's DEM
of the regenerated circuits. The sampling kernels themselves run on tiny circuits with certain
outcomes here, and statistically in ``tests/statistical/test_frames_stats.py``.
"""

from __future__ import annotations

import importlib.util
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import stim
from test_loss_model import random_loss_circuit
from test_loss_sampler import SHOTS, alternating, assert_half, csr_matrix, golden, lost_events

from atomloss.loss import LossModel, LossSampler, ShotBatch, circuit_from_loss_events
from atomloss.loss.frames import (
    MaskedFrameSampler,
    PortSampler,
    bitexact_check,
    compile_program,
    dem_equivalence_check,
    validation,
)
from atomloss.loss.frames.base import PATTERN_BLOCK
from atomloss.loss.frames.kernels import LAST_GATE, replicate, scatter, transpose_bits
from atomloss.loss.frames.masked import tile_shape

ROOT = Path(__file__).resolve().parents[2]
SAMPLERS = [MaskedFrameSampler, PortSampler]
type Factory = type[MaskedFrameSampler] | type[PortSampler]


def by_name(cls: type) -> str:
    return "masked" if cls is MaskedFrameSampler else "port"


def sample(
    cls: Factory,
    text: str,
    forced: np.ndarray | None = None,
    *,
    pauli_free: bool = False,
    herald_flip: float = 0.0,
) -> ShotBatch:
    sampler = cls(stim.Circuit(text), herald_flip, pauli_free=pauli_free)
    n = SHOTS if forced is None else len(forced)
    return sampler.sample(n, 1, 7, forced=forced, return_patterns=True)


def physical_swaps(circuit: stim.Circuit) -> stim.Circuit:
    return stim.Circuit(str(circuit).replace("SWAP[SHUTTLING_SWAP]", "SWAP"))


def with_detectors(text: str, rng: np.random.Generator) -> stim.Circuit:
    """``text`` plus random detectors and an observable over its measurement records."""
    circuit = stim.Circuit(text)
    n = circuit.num_measurements
    for _ in range(6):
        picks = rng.choice(np.arange(1, n + 1), size=min(n, int(rng.integers(1, 4))), replace=False)
        circuit.append("DETECTOR", [stim.target_rec(-int(k)) for k in picks])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return circuit


# --------------------------------------------------------------------------------------------
# Program against the loss model
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["midswap_mem_alt_d3_mix", "rotated_tele_fixed_d3_mix"])
def test_program_tables_follow_the_loss_model(name: str) -> None:
    circuit = golden(name)
    model = LossModel.from_circuit(circuit)
    p = compile_program(model)
    assert (p.num_gates, p.num_measurements, p.num_loss) == (
        model.num_gates,
        model.num_measurements,
        model.num_loss,
    )
    assert (p.num_detectors, p.num_observables) == (circuit.num_detectors, circuit.num_observables)
    assert p.css and p.num_slots == int((model.gate_to_loss.lengths() > 0).sum())
    for e in range(model.num_loss):
        np.testing.assert_array_equal(p.slot_gate[p.loss_slot.row(e)], model.loss_to_gate.row(e))
    np.testing.assert_array_equal(p.loss_meas.indices, model.loss_to_measurement.indices)
    gates = p.op_code <= LAST_GATE
    assert gates.sum() == model.num_gates
    # Shuttling swaps (and any gate no loss event reaches) are never dropped: slot -1.
    shuttles = model.regen_plan.gate_qubits[model.gate_to_loss.lengths() == 0]
    assert len(shuttles) == (p.op_arg[gates] < 0).sum() > 0
    assert np.all(p.comp_cum[p.site_ptr[1:] - 1] == 1.0)  # every site's last component


@pytest.mark.parametrize("seed", range(3))
def test_program_counts_on_random_circuits(seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(10):
        model = LossModel.from_circuit(stim.Circuit(random_loss_circuit(rng)))
        p = compile_program(model)
        assert (p.num_gates, p.num_measurements) == (model.num_gates, model.num_measurements)
        dropped = np.zeros(model.num_gates, dtype=np.bool_)
        dropped[p.slot_gate] = True
        np.testing.assert_array_equal(dropped, model.gate_to_loss.lengths() > 0)


# --------------------------------------------------------------------------------------------
# Batch contract (same as LossSampler)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize(("n", "m"), [(16, 4), (13, 3), (13, 1), (1, 5), (130, 70), (600, 2)])
def test_layout_matches_loss_sampler(cls: Factory, n: int, m: int) -> None:
    circuit = golden("midswap_mem_alt_d3_pure_loss")
    model = LossModel.from_circuit(circuit)
    sampler = cls(circuit, 0.0)
    sampler.tile_shots = 512  # one tile; replicated masks over tiles; one replica per tile
    batch = sampler.sample(n, m, 3, return_patterns=True)
    ref = LossSampler(circuit, 0.0).sample(n, m, 3, return_patterns=True)
    for field in ("det", "obs", "herald", "loss_patterns"):
        ours, theirs = getattr(batch, field), getattr(ref, field)
        assert ours.shape == theirs.shape and ours.dtype == theirs.dtype == np.uint8, field
        assert ours.flags.c_contiguous, field
    assert (batch.n_patterns, batch.m) == (n, m)
    assert batch.loss_patterns is not None
    padded = [(batch.det, n * m), (batch.obs, n * m), (batch.herald, n * m)]
    for rows, count in [*padded, (batch.loss_patterns, n)]:
        if count % 8:
            assert not (rows[:, -1] >> (count % 8)).any(), "padding bits must be 0"
    # Heralds are exact (herald_flip = 0) and shared by the m replicas of each pattern.
    pat = lost_events(batch)
    want = (csr_matrix(model.measurement_to_loss, model.num_loss) @ pat.T.astype(np.int32)) > 0
    herald = batch.herald_bool().reshape(m, n, -1)
    for j in range(m):
        np.testing.assert_array_equal(herald[j], want.T)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_determinism_and_seeds(cls: Factory) -> None:
    circuit = golden("midswap_mem_alt_d3_mix")
    sampler = cls(circuit, 0.01)
    a = sampler.sample(64, 2, 123, return_patterns=True)
    b = sampler.sample(64, 2, 123, return_patterns=True)
    c = sampler.sample(64, 2, 124, return_patterns=True)
    for field in ("det", "obs", "herald", "loss_patterns"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert not np.array_equal(a.det, c.det) and not np.array_equal(a.herald, c.herald)
    again = cls(circuit, 0.01).sample(64, 2, 123)
    np.testing.assert_array_equal(again.det, a.det)
    np.testing.assert_array_equal(again.herald, a.herald)
    assert sampler.sample(64, 2, 2**64 - 1).det.shape == a.det.shape


def test_masked_and_port_draw_the_same_patterns() -> None:
    circuit = golden("midswap_mem_alt_d3_mix")
    a = MaskedFrameSampler(circuit, 0.0).sample(300, 2, 5, return_patterns=True)
    b = PortSampler(circuit, 0.0).sample(300, 2, 5, return_patterns=True)
    assert a.loss_patterns is not None and b.loss_patterns is not None
    np.testing.assert_array_equal(a.loss_patterns, b.loss_patterns)
    np.testing.assert_array_equal(a.herald, b.herald)  # herald_flip = 0: fixed by the patterns
    assert not np.array_equal(a.det, b.det)  # independent noise streams


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_replicas_have_independent_noise(cls: Factory) -> None:
    batch = cls(golden("midswap_mem_alt_d3_mix"), 0.05).sample(256, 2, 9)
    det, herald = batch.det_bool().reshape(2, 256, -1), batch.herald_bool().reshape(2, 256, -1)
    assert (det[0] != det[1]).any() and (herald[0] != herald[1]).any()


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_forced_patterns(cls: Factory) -> None:
    circuit = golden("midswap_mem_alt_d3_mix")
    model = LossModel.from_circuit(circuit)
    sampler = cls(circuit, 0.0)
    rng = np.random.default_rng(1)
    forced = rng.random((13, model.num_loss)) < 0.05
    batch = sampler.sample(13, 2, 4, forced=forced, return_patterns=True)
    np.testing.assert_array_equal(lost_events(batch), forced)
    # No loss: no heralds without herald flips, rate herald_flip with them.
    zero = np.zeros((200, model.num_loss), dtype=np.bool_)
    assert not sampler.sample(200, 3, 1, forced=zero).herald.any()
    flips = cls(circuit, 0.25).sample(200, 3, 1, forced=zero).herald_bool()
    assert abs(flips.mean() - 0.25) < 5 * np.sqrt(0.25 * 0.75 / flips.size)
    # One loss event: its measurement is heralded in every replica, nothing else.
    event = int(np.flatnonzero(model.loss_to_measurement.lengths())[17])
    (meas,) = model.loss_to_measurement.row(event)
    one = np.zeros((5, model.num_loss), dtype=np.bool_)
    one[:, event] = True
    herald = sampler.sample(5, 7, 2, forced=one).herald_bool()
    want = np.zeros_like(herald)
    want[:, meas] = True
    np.testing.assert_array_equal(herald, want)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_dropped_gates_follow_the_tables(cls: Factory) -> None:
    """removed_gates_per_shot is the mean size of the union of the patterns' loss_to_gate rows."""
    circuit = golden("swap_mem_alt_d3_mix")
    model = LossModel.from_circuit(circuit)
    rng = np.random.default_rng(3)
    forced = rng.random((70, model.num_loss)) < 0.02
    sampler = cls(circuit, 0.0)
    sampler.sample(70, 3, 1, forced=forced)
    want = (csr_matrix(model.gate_to_loss, model.num_loss) @ forced.T.astype(np.int32)) > 0
    assert sampler.removed_gates_per_shot == pytest.approx(want.sum() / 70, rel=1e-12)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_several_pattern_blocks(cls: Factory) -> None:
    """Batches longer than one loss-pattern block keep the layout and exact heralds."""
    text = "R 0 1\nI_ERROR[loss](0.3) 0 1\nCX 0 1\nI_ERROR[loss](0.2) 1\nM 0 1\nDETECTOR rec[-1]"
    circuit = stim.Circuit(text)
    model = LossModel.from_circuit(circuit)
    n = PATTERN_BLOCK + 100
    batch = cls(circuit, 0.0).sample(n, 2, 8, return_patterns=True)
    pat = lost_events(batch)
    assert pat.shape == (n, model.num_loss)
    assert abs(pat.mean(0) - model.loss_prob).max() < 0.02
    want = (csr_matrix(model.measurement_to_loss, model.num_loss) @ pat.T.astype(np.int32)) > 0
    herald = batch.herald_bool().reshape(2, n, -1)
    np.testing.assert_array_equal(herald[0], want.T)
    np.testing.assert_array_equal(herald[1], want.T)
    # The second block draws other patterns than the first one.
    assert not np.array_equal(pat[:100], pat[PATTERN_BLOCK:])


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize("text", ["R 0\nM 0\nDETECTOR rec[-1]", "R 0 1\nI_ERROR[loss](0.5) 0", ""])
def test_degenerate_circuits(cls: Factory, text: str) -> None:
    """No loss events, no measurements and outputs, or no qubits at all."""
    circuit = stim.Circuit(text)
    model = LossModel.from_circuit(circuit)
    batch = cls(circuit, 0.1).sample(20, 3, 1, return_patterns=True)
    assert batch.det.shape == (circuit.num_detectors, 8)
    assert batch.herald.shape == (model.num_measurements, 8)
    assert batch.loss_patterns is not None and batch.loss_patterns.shape == (model.num_loss, 3)
    assert not batch.det.any()


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_rejects_bad_arguments(cls: Factory) -> None:
    sampler = cls(stim.Circuit("R 0\nI_ERROR[loss](0.1) 0\nM 0"), 0.0)
    with pytest.raises(ValueError, match="herald_flip"):
        cls(stim.Circuit("R 0"), 1.5)
    with pytest.raises(ValueError, match="uint64"):
        sampler.sample(8, 1, -1)
    with pytest.raises(ValueError, match="n_patterns"):
        sampler.sample(0, 1, 0)
    with pytest.raises(ValueError, match="shape"):
        sampler.sample(8, 1, 0, forced=np.zeros((8, 2), dtype=np.bool_))


# --------------------------------------------------------------------------------------------
# Tiny exact circuits (the LossSampler unit cases)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_lost_control_drops_cx(cls: Factory) -> None:
    text = """
        R 0 1
        X_ERROR(1) 0
        I_ERROR[loss](0.5) 0
        CX 0 1
        M 0 1
        DETECTOR rec[-1]
        DETECTOR rec[-2]
    """
    batch = sample(cls, text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det, herald = batch.det_bool(), batch.herald_bool()
    np.testing.assert_array_equal(det[:, 0], ~lost)
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])
    np.testing.assert_array_equal(herald, np.stack([lost, np.zeros_like(lost)], axis=1))


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_lost_target_gives_no_z_kickback(cls: Factory) -> None:
    text = """
        RX 0 1
        Z_ERROR(1) 1
        I_ERROR[loss](0.5) 1
        CX 0 1
        MX 0
        DETECTOR rec[-1]
    """
    batch = sample(cls, text, alternating(SHOTS, 1))
    np.testing.assert_array_equal(batch.det_bool()[:, 0], ~lost_events(batch)[:, 0])


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_shuttle_swap_moves_loss(cls: Factory) -> None:
    text = """
        R 0 1 2
        I_ERROR[loss](0.5) 0
        SWAP[SHUTTLING_SWAP] 0 1
        X_ERROR(1) 2
        CX 2 0 2 1
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
    """
    batch = sample(cls, text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det, herald = batch.det_bool(), batch.herald_bool()
    np.testing.assert_array_equal(det[:, 0], True)
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])
    np.testing.assert_array_equal(herald[:, 1], lost)
    assert not herald[:, [0, 2]].any()


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_refill_and_measurement_clear_loss(cls: Factory) -> None:
    refill = "R 0 1\nI_ERROR[loss](0.5) 0\nR[REFILL] 0\nX_ERROR(1) 1\nCX 1 0\nM 0\nDETECTOR rec[-1]"
    batch = sample(cls, refill, alternating(64, 1))
    assert batch.det_bool().all() and not batch.herald_bool().any()
    measured = """
        R 0 1
        I_ERROR[loss](0.5) 0
        M 0
        X_ERROR(1) 1
        CX 1 0
        M 0
        DETECTOR rec[-1] rec[-2]
    """
    batch = sample(cls, measured, alternating(64, 1))
    lost = lost_events(batch)[:, 0]
    assert batch.det_bool().all()
    np.testing.assert_array_equal(batch.herald_bool(), np.stack([lost, np.zeros_like(lost)], 1))


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_lost_physical_swap_is_dropped(cls: Factory) -> None:
    text = """
        R 0 1
        X_ERROR(1) 0
        I_ERROR[loss](0.5) 1
        SWAP 0 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """
    batch = sample(cls, text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det = batch.det_bool()
    np.testing.assert_array_equal(det[:, 0], lost)
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])
    np.testing.assert_array_equal(batch.herald_bool()[:, 1], lost)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_lost_control_drops_cz(cls: Factory) -> None:
    text = """
        R 0
        RX 1
        X_ERROR(1) 0
        I_ERROR[loss](0.5) 0
        CZ 0 1
        M 0
        MX 1
        DETECTOR rec[-1]
    """
    with pytest.warns(UserWarning, match="CSS"):
        batch = sample(cls, text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    np.testing.assert_array_equal(batch.det_bool()[:, 0], ~lost)
    np.testing.assert_array_equal(batch.herald_bool(), np.stack([lost, np.zeros_like(lost)], 1))


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize("pauli_free", [False, True])
def test_lost_measurements_are_random_in_both_bases(cls: Factory, pauli_free: bool) -> None:
    text = """
        R 0
        RX 1
        I_ERROR[loss](1) 0 1
        MR 0
        MX 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """
    batch = sample(cls, text, pauli_free=pauli_free)
    det = batch.det_bool()
    assert_half(det[:, 0])
    assert_half(det[:, 1])
    assert batch.herald_bool().all()


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_pauli_free_removes_noise_only(cls: Factory) -> None:
    text = "R 0 1\nX_ERROR(1) 0\nM(1) 1\nM 0\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
    assert sample(cls, text).det_bool().all()
    assert not sample(cls, text, pauli_free=True).det_bool().any()
    assert cls(stim.Circuit(text), 0.0, pauli_free=True).program.num_sites == 0


# --------------------------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gate", ["X", "Y", "Z"])
def test_rejects_deterministic_pauli_gates(gate: str) -> None:
    with pytest.raises(ValueError, match="deterministic Pauli"):
        MaskedFrameSampler(stim.Circuit(f"R 0\nI_ERROR[loss](0.1) 0\n{gate} 0\nM 0"), 0.0)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize("gate", ["H 0", "S 0", "S_DAG 0", "SQRT_Y 0", "CZ 0 1"])
def test_warns_on_non_css_gates(cls: Factory, gate: str) -> None:
    with pytest.warns(UserWarning, match="CSS"):
        sampler = cls(stim.Circuit(f"R 0 1\nI_ERROR[loss](0.1) 0\n{gate}\nM 0 1"), 0.0)
    assert not sampler.program.css
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cls(golden("midswap_mem_alt_d3_mix"), 0.0)  # CSS circuits do not warn


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize(
    "text",
    [
        "R 0\nX_ERROR(1) 0\nH 0\nMX 0",  # X -> Z
        "RX 0\nZ_ERROR(1) 0\nSQRT_Y 0\nM 0",  # Z -> X
        "RX 0\nS 0\nX_ERROR(1) 0\nS_DAG 0\nMX 0",  # X -> Y
        "R 0\nRX 1\nX_ERROR(1) 0\nCZ 0 1\nMX 1",  # X_0 -> X_0 Z_1
    ],
)
def test_non_css_gates_act(cls: Factory, text: str) -> None:
    with pytest.warns(UserWarning, match="CSS"):
        batch = sample(cls, text + "\nDETECTOR rec[-1]")
    assert batch.det_bool().all()


PAULI_PAIRS = [a + b for a in "IXYZ" for b in "IXYZ"][1:]  # PAULI_CHANNEL_2 argument order


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_pauli_channel_components(cls: Factory) -> None:
    """Each component of PAULI_CHANNEL_1 / 2, made certain, flips what its Paulis flip (qubit 0
    measured in Z, qubit 1 in X)."""
    for k, pauli in enumerate(["X", "Y", "Z", *PAULI_PAIRS]):
        two = len(pauli) == 2
        args = ["0"] * (15 if two else 3)
        args[k - 3 if two else k] = "1"
        channel = f"PAULI_CHANNEL_{2 if two else 1}({','.join(args)}) 0 1"
        batch = sample(cls, f"R 0\nRX 1\n{channel}\nM 0\nMX 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
        on_0, on_1 = (pauli[0], pauli[1]) if two else (pauli, pauli)
        assert (batch.det_bool() == [on_0 in "XY", on_1 in "YZ"]).all(), pauli


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_component_choice_rates(cls: Factory) -> None:
    """The component of a fired site at its exact rate: equally likely components (DEPOLARIZE1)
    and the cumulative choice of non-uniform channels (PAULI_CHANNEL_1 / 2)."""
    probs = 0.6 * np.random.default_rng(5).dirichlet(np.ones(15))
    text = f"""
        R 0 2 4
        RX 1 3 5
        PAULI_CHANNEL_1(0.2, 0.1, 0.5) 0 1
        PAULI_CHANNEL_2({", ".join(map(repr, probs.tolist()))}) 2 3
        DEPOLARIZE1(0.6) 4 5
        M 0 2 4
        MX 1 3 5
    """
    circuit = stim.Circuit(text)
    for k in range(-6, 0):
        circuit.append("DETECTOR", [stim.target_rec(k)])
    n = 1 << 14
    det = cls(circuit, 0.0).sample(1, n, 3).det_bool().astype(np.int64)
    q = dict(zip([0, 2, 4, 1, 3, 5], det.T, strict=True))  # detector of each qubit
    cells = np.zeros(4)  # (qubit 2 flipped, qubit 3 flipped) = (a, b) at index 2 a + b
    cells[0] = 1 - probs.sum()
    for pauli, p in zip(PAULI_PAIRS, probs, strict=True):
        cells[2 * (pauli[0] in "XY") + (pauli[1] in "YZ")] += p
    want = np.array([0.3, 0.6, 0.4, 0.4, *cells])
    joint = np.bincount(2 * q[2] + q[3], minlength=4) / n
    got = np.array([q[0].mean(), q[1].mean(), q[4].mean(), q[5].mean(), *joint])
    assert (np.abs(got - want) < 5 * np.sqrt(want * (1 - want) / n)).all(), (got, want)


@pytest.mark.parametrize("text", ["M 0\nCX rec[-1] 1", "OBSERVABLE_INCLUDE(0) X0", "MY 0"])
def test_rejects_instructions_outside_the_vocabulary(text: str) -> None:
    with pytest.raises(ValueError, match=r"in a loss circuit|non-qubit target|measurement records"):
        MaskedFrameSampler(stim.Circuit("R 0 1\n" + text), 0.0)


# --------------------------------------------------------------------------------------------
# Exactness: port vs masked evaluation, port model vs stim DEM of the regenerated circuits
# --------------------------------------------------------------------------------------------

D3_CASES = ["midswap_mem_alt_d3_prod", "swap_mem_alt_d3_mix", "physical:midswap_mem_alt_d3_mix"]


def case(name: str) -> stim.Circuit:
    if name.startswith("physical:"):
        return physical_swaps(golden(name.split(":", 1)[1]))
    return golden(name)


@pytest.mark.parametrize("name", D3_CASES)
def test_port_evaluation_is_bit_exact(name: str) -> None:
    assert bitexact_check(case(name), trials=150, seed=1) == 0


@pytest.mark.parametrize("name", D3_CASES)
def test_port_model_matches_stim_dem(name: str) -> None:
    model = LossModel.from_circuit(case(name))
    rng = np.random.default_rng(3)
    patterns = [rng.choice(model.num_loss, size=k, replace=False) for k in (0, 1, 2, 4, 8, 8)]
    for result in dem_equivalence_check(model, patterns):
        assert result.ok, result


@pytest.mark.parametrize(
    "noise",
    [
        "X_ERROR(0.5) 1",
        "X_ERROR(0.5) 1\nX_ERROR(0.3) 1",
        "DEPOLARIZE1(0.75) 1",  # independent X, Y, Z of probability 1/2 each
        "DEPOLARIZE2(0.9375) 0 1",
    ],
)
def test_dem_check_treats_probability_one_half_as_gauge(noise: str) -> None:
    text = f"""
        R 0 1
        I_ERROR[loss](0.1) 0
        X_ERROR(0.2) 0
        {noise}
        CX 0 1
        M 0 1
        DETECTOR rec[-1]
        DETECTOR rec[-2]
    """
    results = dem_equivalence_check(stim.Circuit(text), [[], [0]])
    assert all(r.ok for r in results), results


def test_exact_on_random_non_css_circuits() -> None:
    """H / S / CZ circuits (with refills, shuttles, MR and random, partly non-deterministic
    detectors): the port model matches the regenerated circuits' DEMs and the scalar frame
    rules. Random detectors leave few mechanisms outside the gauge span; the memory circuit
    below carries the comparison."""
    rng = np.random.default_rng(11)
    compared = 0
    for _ in range(8):
        circuit = with_detectors(random_loss_circuit(rng, num_qubits=5, length=40), rng)
        model = LossModel.from_circuit(circuit)
        assert bitexact_check(model, trials=40, seed=2, p_site=0.2) == 0
        patterns = [rng.random(model.num_loss) < density for density in (0.1, 0.5)]
        results = dem_equivalence_check(model, [np.flatnonzero(p) for p in patterns])
        assert all(r.ok for r in results), str(circuit)
        compared += sum(r.num_mechanisms for r in results)
    assert compared > 0


def non_css(circuit: stim.Circuit) -> stim.Circuit:
    """``circuit`` with every CX as H CZ H and an X error conjugated by S after every reset: the
    same deterministic detectors, reached through H, S and CZ gates."""
    out = stim.Circuit()
    for op in circuit.flattened():
        assert isinstance(op, stim.CircuitInstruction)
        qubits = [t.value for t in op.targets_copy()]
        if op.name == "CX":
            for a, b in zip(qubits[::2], qubits[1::2], strict=True):
                out.append("H", [b])
                out.append("CZ", [a, b])
                out.append("H", [b])
            continue
        out.append(op)
        if op.name in ("R", "RX") and not op.tag:
            out.append("S", qubits)
            out.append("X_ERROR", qubits, 0.01)
            out.append("S_DAG", qubits)
    return out


def test_exact_on_non_css_memory_circuit() -> None:
    """Deterministic detectors through H / S / CZ: hundreds of mechanisms per pattern."""
    model = LossModel.from_circuit(non_css(golden("midswap_mem_alt_d3_prod")))
    assert bitexact_check(model, trials=100, seed=4) == 0
    rng = np.random.default_rng(5)
    patterns = [rng.choice(model.num_loss, size=k, replace=False) for k in (0, 1, 2, 4, 8)]
    for result in dem_equivalence_check(model, patterns):
        assert result.ok and result.num_mechanisms >= 100, result


@pytest.mark.parametrize("gate", ["S", "CZ"])
def test_dem_check_detects_wrong_gate_semantics(gate: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: regenerated circuits whose S / S_DAG (or CZ) gates act as the identity
    must not match the port model."""
    model = LossModel.from_circuit(non_css(golden("midswap_mem_alt_d3_prod")))
    pattern = re.compile(rf"^{gate}(_DAG)? ", re.MULTILINE)

    def regen(loss_model: LossModel, events: np.ndarray) -> stim.Circuit:
        text = str(circuit_from_loss_events(loss_model, events))
        return stim.Circuit(pattern.sub("I ", text))

    monkeypatch.setattr(validation, "circuit_from_loss_events", regen)
    assert not any(r.ok for r in dem_equivalence_check(model, [[], [0]]))


# --------------------------------------------------------------------------------------------
# Packed-bit kernels
# --------------------------------------------------------------------------------------------


def as_words(bits_: np.ndarray) -> np.ndarray:
    """bool [R, n] -> uint64 rows [R, words(n)]."""
    packed = np.packbits(bits_, axis=1, bitorder="little")
    out = np.zeros((bits_.shape[0], -(-bits_.shape[1] // 64) * 8), dtype=np.uint8)
    out[:, : packed.shape[1]] = packed
    return out.view("<u8").astype(np.uint64)


def from_words(rows: np.ndarray, n: int) -> np.ndarray:
    return np.unpackbits(rows.view(np.uint8), axis=1, count=n, bitorder="little").astype(bool)


@pytest.mark.parametrize(("n", "reps"), [(1, 1), (1, 200), (13, 7), (64, 3), (100, 5)])
def test_replicate_and_scatter(n: int, reps: int) -> None:
    rng = np.random.default_rng(n * reps)
    rows = rng.random((5, n)) < 0.5
    rows[1] = False
    tile = replicate(as_words(rows), n, reps)
    np.testing.assert_array_equal(from_words(tile, n * reps), np.tile(rows, reps))
    total, first, rep0 = n + 9, 4, 2  # this tile is patterns 4 .. 4 + n of replicas 2 .. 2 + reps
    dst = np.zeros((5, -(-total * (rep0 + reps) // 64)), dtype=np.uint64)
    scatter(dst, tile, total, first, n, rep0, reps)
    got = from_words(dst, total * (rep0 + reps)).reshape(5, rep0 + reps, total)
    want = np.zeros_like(got)
    want[:, rep0:, first : first + n] = rows[:, None, :]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(("shots", "rows"), [(1, 1), (63, 65), (130, 200)])
def test_transpose_bits(shots: int, rows: int) -> None:
    data = np.random.default_rng(rows).random((shots, rows)) < 0.3
    np.testing.assert_array_equal(from_words(transpose_bits(as_words(data), rows), shots), data.T)


def test_tile_shapes_cover_the_block() -> None:
    for count, m in [(16384, 1), (16384, 3), (100, 1000), (1, 10**5), (5000, 2)]:
        width, reps = tile_shape(count, m, 4096)
        assert width * reps <= max(4096, width) and (width == count or width % 64 == 0)


# --------------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["masked", "port"])
def test_bench_tool_runs(kind: str, capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("bench_sampler", ROOT / "tools/bench_sampler.py")
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    path = ROOT / "tests/fixtures/golden/circuits/midswap_mem_alt_d3_prod.stim.gz"
    if not path.is_file():
        pytest.skip("golden fixtures missing")
    tool.main(["--circuit", str(path), "--sampler", kind, "--patterns", "64", "--repeats", "1"])
    out = capsys.readouterr().out
    assert f"[{kind}]" in out and "shots/s/core" in out and "dropped gates per shot" in out
