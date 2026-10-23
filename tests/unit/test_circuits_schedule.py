"""Logical plans, observable backpropagation, physical schedule and the noise emitter."""

from __future__ import annotations

import pytest
import stim

from atomloss.circuits.emit import Emitter
from atomloss.circuits.experiments import EXPERIMENTS
from atomloss.circuits.layout import Role
from atomloss.circuits.logical import CnotOp, InitOp, MeasureOp, RoundOp, SwapPatchesOp
from atomloss.circuits.schedule import (
    Cnot,
    Detectors,
    IdealBegin,
    IdealEnd,
    Shuttle,
    Tick,
    physical_schedule,
)
from atomloss.circuits.spec import CircuitSpec, NoiseRates
from atomloss.circuits.tags import ObsFrame, backpropagate, initial_frames, round_detector_tag
from atomloss.circuits.variants import VARIANTS
from atomloss.config.enums import Basis, Experiment, Order, Variant

Z, X = Basis.Z, Basis.X
ZERO = NoiseRates(
    reset=0, gate1=0, gate2=0, measure=0, idle_pauli=0, loss=0, idle_loss=0, herald_flip=0
)


def plan(spec: CircuitSpec, d: int = 3, rounds: int | None = None):
    exp = EXPERIMENTS[spec.experiment]
    return exp.plan(spec, d, exp.rounds(spec, d) if rounds is None else rounds)


def test_memory_plan():
    spec = CircuitSpec(variant=Variant.SWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0,))
    ops = plan(spec)
    assert isinstance(ops[0], InitOp) and ops[0].basis is Z and ops[0].x_order is Order.N0
    rounds = [op for op in ops if isinstance(op, RoundOp)]
    assert len(rounds) == 9
    assert [r.x_order for r in rounds[:3]] == [Order.N0, Order.N3, Order.N0]
    assert all(r.z_order is Order.Z0 for r in rounds)
    assert ops[-1] == MeasureOp((0,), (Z,))


def test_final_measurement_in_init_basis():
    ops = plan(CircuitSpec(variant=Variant.ROTATED, bases=(X,)))
    assert ops[-1] == MeasureOp((0,), (X,))
    ops = plan(
        CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT, bases=(Z, X))
    )
    assert ops[-1] == MeasureOp((0, 1), (Z, X))


def test_noiseless_flags():
    spec = CircuitSpec(variant=Variant.ROTATED, noiseless_init=True, noiseless_final_round=True)
    ops = plan(spec, rounds=3)
    assert isinstance(ops[0], InitOp) and ops[0].noiseless
    rounds = [op for op in ops if isinstance(op, RoundOp)]
    assert [r.noiseless for r in rounds] == [False, False, True]


def test_cnot_plan_and_init_grouping():
    spec = CircuitSpec(
        variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT, bases=(Z, X)
    )
    ops = plan(spec, rounds=3)
    assert [type(op) for op in ops] == [
        InitOp,
        InitOp,
        RoundOp,
        CnotOp,
        RoundOp,
        CnotOp,
        RoundOp,
        MeasureOp,
    ]
    init0, init1 = ops[0], ops[1]
    assert isinstance(init0, InitOp) and isinstance(init1, InitOp)
    assert init0.patches == (0,) and init1.patches == (1,) and init1.basis is X
    # A single basis is broadcast; both patches share one init block.
    ops = plan(
        CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT), rounds=2
    )
    assert isinstance(ops[0], InitOp) and ops[0].patches == (0, 1)
    assert sum(isinstance(op, CnotOp) for op in ops) == 1


def test_cnot_plan_rejections():
    base = {"variant": Variant.ROTATED, "experiment": Experiment.TRANSVERSAL_CNOT}
    with pytest.raises(ValueError, match="not deterministic"):
        plan(CircuitSpec(**base, bases=(X, Z)), rounds=2)  # Bell pair: random observables
    # An even number of CNOT(0, 1) is the identity, so the same bases are fine there.
    plan(CircuitSpec(**base, bases=(X, Z)), rounds=3)
    with pytest.raises(ValueError, match="invalid cnot pair"):
        plan(CircuitSpec(**base, cnot_pairs=((0, 2),)))
    with pytest.raises(ValueError, match="invalid cnot pair"):
        plan(CircuitSpec(**base, cnot_pairs=((1, 1),)))


def test_teleportation_plan():
    spec = CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TELEPORTATION)
    ops = plan(spec, d=5)
    assert len(ops) == 1 + 5 * 9 + 1
    assert sum(isinstance(op, SwapPatchesOp) for op in ops) == 5
    assert [op.ideal for op in ops if isinstance(op, CnotOp)][:4] == [False, True, False, True]
    assert ops[-1] == MeasureOp((0,), (Z,), True, compare_prev=True)
    with pytest.raises(ValueError, match="TELEPORTATION"):
        plan(CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TELEPORTATION, bases=(X,)))


def test_backprop_transversal_cnot_frames():
    spec = CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT)
    ops = plan(spec, rounds=5)
    frames = backpropagate(ops)
    assert sorted(frames) == [0, 1, 3, 5, 7, 9]
    plain = (ObsFrame(z=frozenset({0})), ObsFrame(z=frozenset({1})))
    spread = (ObsFrame(z=frozenset({0})), ObsFrame(z=frozenset({0, 1})))
    assert frames[9] == frames[5] == frames[1] == frames[0] == plain
    assert frames[7] == frames[3] == spread
    assert round_detector_tag(frames[3], 0, Z) == "Z_0,Z_1"
    assert round_detector_tag(frames[3], 1, Z) == "Z_1"
    assert round_detector_tag(frames[3], 0, X) == "X_0"  # fallback to the patch id


def test_backprop_x_basis_and_swap():
    f = ObsFrame(x=frozenset({0}))
    assert f.before_cnot(0, 1) == ObsFrame(x=frozenset({0, 1}))
    assert f.before_cnot(1, 0) == f
    assert ObsFrame(z=frozenset({1})).before_cnot(0, 1) == ObsFrame(z=frozenset({0, 1}))
    assert ObsFrame(z=frozenset({0})).before_swap(0, 2) == ObsFrame(z=frozenset({2}))
    spec = CircuitSpec(
        variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT, bases=(X, X)
    )
    ops = plan(spec, rounds=2)
    assert initial_frames(ops) == (ObsFrame(x=frozenset({0, 1})), ObsFrame(x=frozenset({1})))


def _round_slices(phys):
    """Physical ops of each round (from the round's first op to its Detectors)."""
    out, cur = [], []
    for op in phys:
        cur.append(op)
        if isinstance(op, Detectors):
            out.append(cur)
            cur = []
    return out


def test_tick_counts_per_round():
    """6 time steps per round, except end-swap variants (5)."""
    for variant, ticks in [
        (Variant.ROTATED, 6),
        (Variant.MIDSWAP, 6),
        (Variant.METEOR, 6),
        (Variant.SWAP, 5),
        (Variant.METEORSWAP, 5),
        (Variant.TORIC_MIDSWAP, 6),
    ]:
        spec = CircuitSpec(variant=variant)
        logical = plan(spec, d=4 if variant.is_toric else 3, rounds=2)
        phys = physical_schedule(logical, VARIANTS[variant], backpropagate(logical))
        init_end = next(i for i, op in enumerate(phys) if isinstance(op, Tick) and i > 10)
        rounds = _round_slices(phys[init_end + 1 :])
        assert len(rounds) == 2
        assert [sum(isinstance(op, Tick) for op in r) for r in rounds] == [ticks, ticks]


def test_meteorswap_final_layer_structure():
    """4 contiguous swaps after 4 time steps, preceded by the final CNOTs."""
    rnd = physical_schedule([RoundOp((0,), Order.N0, Order.Z0)], VARIANTS[Variant.METEORSWAP], {})
    swaps = [i for i, op in enumerate(rnd) if isinstance(op, Shuttle)]
    assert len(swaps) == 4 and swaps == list(range(swaps[0], swaps[0] + 4))
    assert sum(isinstance(op, Tick) for op in rnd[: swaps[0]]) == 4
    final = [op for op in rnd[swaps[0] - 4 : swaps[0]] if isinstance(op, Cnot)]
    assert len(final) == 4
    assert {op.anc.role: op.data_control for op in final} == {
        Role.X: True,
        Role.Z: False,
        Role.RX: False,
        Role.RZ: True,
    }


def test_ideal_sections_nest():
    spec = CircuitSpec(variant=Variant.SWAP, noiseless_final_round=True)
    logical = plan(spec, rounds=1)
    phys = physical_schedule(logical, VARIANTS[Variant.SWAP], backpropagate(logical))
    depth, max_depth = 0, 0
    for op in phys:
        if isinstance(op, IdealBegin):
            depth += 1
            max_depth = max(max_depth, depth)
        elif isinstance(op, IdealEnd):
            depth -= 1
        elif isinstance(op, Tick) and max_depth == 2:
            assert depth >= 1  # the final tick of the noiseless round stays ideal
    assert depth == 0 and max_depth == 2


def test_emitter_noise_constants():
    em = Emitter(
        [(1, 1, 0, 0), (2, 0, 0, 0)],
        NoiseRates(
            reset=0.01,
            gate1=0,
            gate2=0.02,
            measure=0.03,
            idle_pauli=0.04,
            loss=0.05,
            idle_loss=0.06,
            herald_flip=0,
        ),
        [True, False],
    )
    em.reset("R", [0, 1])
    em.cx([0, 1])
    em.idle([0, 1])
    em.shuttle([0, 1])
    em.measure("M", [0, 1])
    em.begin_ideal()
    em.cx([0, 1])
    em.measure("MX", [1])
    em.end_ideal()
    em.detector([1, 0, -1], (2, 0, 0, 0, 0), "Z_0")
    em.observable([0], "Z_0")
    assert str(em.finish()) == "\n".join(
        [
            "QUBIT_COORDS(1, 1, 0, 0) 0",
            "QUBIT_COORDS(2, 0, 0, 0) 1",
            "R 0 1",
            "DEPOLARIZE1(0.015) 0 1",
            "I_ERROR[loss](0.05) 0",
            "CX 0 1",
            "DEPOLARIZE2(0.02) 0 1",
            "I_ERROR[loss](0.05) 0",
            "DEPOLARIZE1(0.04) 0 1",
            "I_ERROR[loss](0.06) 0",
            "SWAP[SHUTTLING_SWAP] 0 1",
            "DEPOLARIZE1(0.045) 0 1",
            "M[LOSS_RESOLVING_READOUT](0) 0 1",
            "CX 0 1",
            "MX(0) 1",
            "DETECTOR[Z_0](2, 0, 0, 0, 0) rec[-2] rec[-3]",
            "OBSERVABLE_INCLUDE[Z_0](0) rec[-3]",
        ]
    )
    assert em.detector_tags == [("Z_0",)] and em.observable_tags == ["Z_0"]
    with pytest.raises(RuntimeError):
        em.end_ideal()


def test_emitter_x_error_and_exact_args():
    p = 0.0131 * 0.25
    em = Emitter(
        [(1, 1, 0, 0)],
        NoiseRates(
            reset=p, gate1=p, gate2=p, measure=p, idle_pauli=p, loss=p, idle_loss=p, herald_flip=p
        ),
        [True],
        x_error=True,
    )
    em.reset("RX", [0])
    em.idle([0])
    em.measure("M", [0])
    c = em.finish()
    insts = [inst for inst in c if isinstance(inst, stim.CircuitInstruction)]
    names = [inst.name for inst in insts]
    assert names[1:4] == ["RX", "X_ERROR", "I_ERROR"]
    assert "DEPOLARIZE1" in names  # measurement noise stays depolarizing
    args = [inst.gate_args_copy() for inst in insts if inst.name in ("X_ERROR", "I_ERROR")]
    assert args[0] == [p * 3 / 2] and args[1] == [p]  # exact doubles survive the text round trip
    via_append = stim.Circuit()
    via_append.append("X_ERROR", [0], p * 3 / 2)
    assert str(via_append) in str(c)
