"""atomloss.decoders.marginal_matching: walker semantics, tagged-pass marginal edges, the
reweighted-matching engine (vs a per-shot pymatching procedure) and the session."""

from __future__ import annotations

import math
import pickle
from collections.abc import Sequence
from functools import cache
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pymatching
import pytest
import scipy.sparse as sp
import stim

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import MarginalMatchingConfig
from atomloss.config.enums import Basis, Experiment, Variant
from atomloss.decoders.base import PreparedDecoder, Status
from atomloss.decoders.dem import SparseDEM
from atomloss.decoders.marginal_matching import (
    BaseGraph,
    EdgeTable,
    ReweightedMatchingSession,
    _marginal_program,
    conditional_marginals,
    log_factor_of_probability,
    log_factor_of_weight,
    marginal_dem_task,
    marginal_edges,
    marginal_error,
    prepare,
    weight_of_log_factor,
)
from atomloss.decoders.naive_matching import NaiveFallback
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

NOISE = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.01,
    idle_loss=0.005,
    herald_flip=0.002,
)
PAULI_FREE = NoiseRates(
    reset=0.0,
    gate1=0.0,
    gate2=0.0,
    measure=0.0,
    idle_pauli=0.0,
    loss=0.01,
    idle_loss=0.005,
    herald_flip=0.0,
)


@cache
def bundle(experiment: Experiment = Experiment.MEMORY, d: int = 3) -> CircuitBundle:
    bases = (Basis.Z,) if experiment is Experiment.MEMORY else (Basis.Z, Basis.Z)
    spec = CircuitSpec(variant=Variant.MIDSWAP, experiment=experiment, bases=bases)
    return build_circuit(spec, d, NOISE)


@cache
def memory_problem() -> LossProblem:
    return LossProblem.build(bundle(), ["Z_0"], "")


@cache
def transversal_problem() -> LossProblem:
    return LossProblem.build(bundle(Experiment.TRANSVERSAL_CNOT), ["Z_1"], "Z_1")


@cache
def shots(experiment: Experiment = Experiment.MEMORY, m: int = 1) -> ShotBatch:
    return LossSampler(bundle(experiment).circuit, NOISE.herald_flip).sample(240, m, seed=5)


def custom_problem(text: str) -> LossProblem:
    """A problem of a hand-written loss circuit (every DETECTOR / OBSERVABLE tagged Z_0)."""
    circuit = stim.Circuit(text)
    bundle = CircuitBundle(
        circuit=circuit,
        spec=CircuitSpec(variant=Variant.ROTATED),
        d=3,
        noise=NOISE,
        rounds=1,
        num_patches=1,
        detector_tags=(("Z_0",),) * circuit.num_detectors,
        observable_tags=("Z_0",) * circuit.num_observables,
    )
    return LossProblem.build(bundle, ["Z_0"], "")


# --------------------------------------------------------------------------------------------
# Per-shot reference: for every shot, from_check_matrix of the sorted merged matching DEM and one
# add_edge(..., merge_strategy="independent") per contribution of its heralded measurements.
# --------------------------------------------------------------------------------------------

Contribution = tuple[tuple[int, ...], bool, float, int]  # (detectors, observable, weight, mult)


def reference_check_matrix(problem: LossProblem) -> tuple[sp.csc_matrix, np.ndarray, sp.csc_matrix]:
    base = SparseDEM.from_stim(problem.matching_dem(), problem.obs_index, decompose=True)
    base = base.merged().sorted()
    faults = sp.csc_matrix(base.obs.astype(np.uint8).reshape(1, -1))
    return sp.csc_matrix(base.H, dtype=np.uint8), base.weights(), faults


def per_shot_matching(
    problem: LossProblem, contributions: Sequence[Contribution]
) -> pymatching.Matching:
    h, w, f = reference_check_matrix(problem)
    matching = pymatching.Matching.from_check_matrix(
        h, weights=w, faults_matrix=f, use_virtual_boundary_node=True
    )
    for dets, obs, weight, mult in contributions:
        fault_ids = {0} if obs else set()
        for _ in range(mult):
            if len(dets) == 1:
                matching.add_boundary_edge(
                    dets[0], fault_ids=fault_ids, weight=weight, merge_strategy="independent"
                )
            else:
                matching.add_edge(
                    dets[0],
                    dets[1],
                    fault_ids=fault_ids,
                    weight=weight,
                    merge_strategy="independent",
                )
    return matching


def per_shot_decode(
    problem: LossProblem,
    batch: ShotBatch,
    contributions: Sequence[Sequence[Contribution]],
) -> np.ndarray:
    """Per-shot predictions; ``contributions[m]``: what a herald of measurement m adds."""
    det = batch.det_bool(problem.det_columns)
    heralds = batch.herald_bool()
    out = np.zeros(batch.num_shots, dtype=np.bool_)
    for s in range(batch.num_shots):
        added = [c for m in np.flatnonzero(heralds[s]).tolist() for c in contributions[m]]
        matching = per_shot_matching(problem, added)
        out[s] = bool(np.asarray(matching.decode(det[s].astype(np.uint8)))[0])
    return out


def marginal_contributions(problem: LossProblem) -> list[list[Contribution]]:
    return [
        [(d, o, math.log((1 - q) / q), 1) for d, o, q in edges] for edges in marginal_edges(problem)
    ]


def edge_weights(matching: pymatching.Matching) -> dict[tuple[int, ...], float]:
    return {
        (u,) if v is None else (min(u, v), max(u, v)): data["weight"]
        for u, v, data in matching.edges()
    }


# --------------------------------------------------------------------------------------------
# Marginal edges
# --------------------------------------------------------------------------------------------


def test_marginal_error() -> None:
    assert marginal_error(1.0) == 0.5
    assert marginal_error(1.5) == 0.5  # clipped
    assert marginal_error(0.0) == 0.0
    assert marginal_error(1 / 3) == pytest.approx(0.0917517095361369, abs=1e-15)


def test_conditional_marginals() -> None:
    problem = custom_problem(
        """
        R 0 1
        I_ERROR[loss](0.1) 0
        CX 0 1
        I_ERROR[loss](0.3) 0 1
        CX 0 1
        M 0
        I_ERROR[loss](0.2) 1
        R[REFILL] 1
        M 1
        DETECTOR[Z_0] rec[-2]
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
        """
    )
    c = conditional_marginals(problem.model)
    np.testing.assert_allclose(c, [0.25, 1.0, 0.0, 0.0])  # qubit 1 is refilled: never measured
    assert c[1] == 1.0  # exact: the cumulative sum ends at the total


def program(text: str) -> str:
    return _marginal_program(custom_problem(text)).text()


def test_walker_errors_after_gates_and_before_measurement() -> None:
    text = program(
        """
        R 0 1
        I_ERROR[loss](0.1) 0
        CX 0 1
        H 0
        M 0 1
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-2]
        """
    )
    q = repr(marginal_error(1.0))
    insert = f"X_ERROR[M0]({q}) 0\nZ_ERROR[M0]({q}) 0"
    want = ["R 0 1", "CX 0 1", insert, "H 0", insert, insert, "M 0 1"]  # no error at the loss
    assert text.startswith("\n".join(want) + "\n")


def test_walker_only_shuttling_swaps_move_loss() -> None:
    body = """
        R 0 1
        I_ERROR[loss](0.1) 0
        SWAP{tag} 0 1
        H 1
        M 0 1
        DETECTOR[Z_0] rec[-2]
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
        """
    shuttled = program(body.format(tag="[SHUTTLING_SWAP]"))
    assert "X_ERROR[M1]" in shuttled and "[M0]" not in shuttled  # the atom is measured as M1
    assert "H 1\nX_ERROR[M1]" in shuttled
    plain = program(body.format(tag=""))
    assert "[M1]" not in plain
    assert "SWAP 0 1\nX_ERROR[M0]" in plain  # a plain SWAP is a gate on the lost atom


def test_walker_refill_ends_loss_and_plain_reset_does_not() -> None:
    body = """
        R 0
        I_ERROR[loss](0.1) 0
        R{tag} 0
        H 0
        M 0
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
        """
    refilled = program(body.format(tag="[REFILL]"))
    assert "_ERROR" not in refilled and refilled.count("R 0") == 1  # REFILL is not emitted
    reset = program(body.format(tag=""))
    assert reset.count("R 0") == 2 and reset.count("X_ERROR[M0]") == 2  # after H, before M


# Hand-written Pauli-free loss circuits: shuttling swaps moving lost atoms (also onto positions
# that were lost themselves), a plain SWAP on a lost atom, a refill and a plain reset, repeated
# losses of one atom (also within one instruction), MR / MX and fused two-qubit instructions.
WALKER_CIRCUITS = {
    "shuttle_and_plain_swap": """
        R 0 1 2 3 4 5
        I_ERROR[loss](0.02) 0 1 2 3 4
        CX 0 1 2 3
        I_ERROR[loss](0.03) 1 3
        CX 2 1 4 3
        SWAP[SHUTTLING_SWAP] 1 5
        X 5
        X 5
        I_ERROR[loss](0.01) 5 1
        SWAP 3 4
        CX 0 1
        MR 5 4
        DETECTOR[Z_0] rec[-2]
        DETECTOR[Z_0] rec[-1]
        I_ERROR[loss](0.02) 0 2 3
        CX 0 5 2 5
        CX 2 4 3 4
        MR 5 4 1
        DETECTOR[Z_0] rec[-3] rec[-5]
        DETECTOR[Z_0] rec[-2] rec[-4]
        DETECTOR[Z_0] rec[-1]
        M 0 2 3
        DETECTOR[Z_0] rec[-3] rec[-2] rec[-6]
        DETECTOR[Z_0] rec[-2] rec[-1] rec[-5]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-3]
    """,
    "refill_and_reset": """
        R 0 1 2
        I_ERROR[loss](0.05) 0 1 2
        CX 2 0
        CX 2 0
        CX 0 1
        R[REFILL] 0
        I_ERROR[loss](0.04) 0
        CX 2 1
        R 2
        CX 0 1
        I_ERROR[loss](0.07) 2
        CX 2 1
        M 1
        DETECTOR[Z_0] rec[-1]
        I_ERROR[loss](0.03) 1
        CX 0 1 2 1
        M 0 1 2
        DETECTOR[Z_0] rec[-2] rec[-4]
        DETECTOR[Z_0] rec[-1] rec[-2] rec[-3]
        DETECTOR[Z_0] rec[-3]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
    """,
    "repeated_losses": """
        R 0 1 2 3
        I_ERROR[loss](0.01) 0 1 2 3
        I_ERROR[loss](0.02) 0
        CX 0 1 2 3
        SWAP[SHUTTLING_SWAP] 0 2 1 3
        I_ERROR[loss](0.03) 0 2
        CX 0 1 2 3
        SWAP[SHUTTLING_SWAP] 0 2
        I_ERROR[loss](0.015) 0 0
        X 0
        X 0
        CX 1 0
        RX 3
        MX 3
        M 0 1 2
        DETECTOR[Z_0] rec[-4]
        DETECTOR[Z_0] rec[-3]
        DETECTOR[Z_0] rec[-2] rec[-3]
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-3]
    """,
}


Step = tuple[str, stim.CircuitInstruction, list[int], list[int]]  # kind, inst, qubits, atoms


def walker_steps(circuit: stim.Circuit) -> list[Step]:
    """The circuit as steps of the walker semantics, with the atom at every touched position:
    ``loss`` (one per target), ``gate`` (one per target or pair), ``move`` (a shuttling swap: the
    atoms trade positions), ``refill``, ``measure`` and ``other``."""
    atom: dict[int, int] = {}  # position -> atom id (the atom's initial position)

    def at(x: int) -> int:
        return atom.setdefault(x, x)

    steps: list[Step] = []
    for inst in circuit.flattened():
        assert isinstance(inst, stim.CircuitInstruction)
        q = [t.value for t in inst.targets_copy()]
        if inst.tag == "loss":
            steps += [("loss", inst, [x], [at(x)]) for x in q]
        elif inst.name in ("CX", "SWAP"):
            for a, b in zip(q[::2], q[1::2], strict=True):
                ids = [at(a), at(b)]
                if inst.tag == "SHUTTLING_SWAP":
                    atom[a], atom[b] = ids[1], ids[0]
                    steps.append(("move", inst, [a, b], ids))
                else:
                    steps.append(("gate", inst, [a, b], ids))
        elif inst.name == "X":
            steps += [("gate", inst, [x], [at(x)]) for x in q]
        elif inst.name in ("R", "RX") and inst.tag == "REFILL":
            steps.append(("refill", inst, q, [at(x) for x in q]))
        elif inst.name in ("M", "MX", "MR"):
            steps.append(("measure", inst, q, [at(x) for x in q]))
        else:
            steps.append(("other", inst, q, []))
    return steps


def reference_marginal_edges(
    circuit: stim.Circuit,
) -> tuple[list[list[int]], list[dict[tuple[tuple[int, ...], bool], float]]]:
    """Independent reference of the walker semantics: (loss events of every measurement, marginal
    edges of every measurement from a circuit holding only its own insertions)."""
    steps = walker_steps(circuit)
    probs = [inst.gate_args_copy()[0] for kind, inst, _, _ in steps if kind == "loss"]
    m2l: list[list[int]] = []
    pending: dict[int, list[int]] = {}  # atom -> its loss events since its last measurement
    event = 0
    for kind, _, _, atoms in steps:
        if kind == "loss":
            pending.setdefault(atoms[0], []).append(event)
            event += 1
        elif kind == "refill":
            for a in atoms:
                pending.pop(a, None)
        elif kind == "measure":
            m2l += [pending.pop(a, []) for a in atoms]
    out = []
    for events in m2l:
        total, cum, c = sum(probs[e] for e in events), 0.0, {}
        for e in events:
            cum += probs[e]
            c[e] = cum / total
        lines: list[str] = []
        lost: dict[int, float] = {}  # atom -> marginal of its latest loss event
        event = 0
        for kind, inst, q, atoms in steps:
            errors = [
                f"{name}({marginal_error(lost[a])!r}) {x}"
                for x, a in zip(q, atoms, strict=False)
                if a in lost
                for name in ("X_ERROR", "Z_ERROR")
            ]
            if kind == "loss":
                if event in c:
                    lost[atoms[0]] = c[event]
                event += 1
            elif kind == "refill":
                for a in atoms:
                    lost.pop(a, None)
            elif kind == "measure":
                lines += [*errors, f"{inst.name} {' '.join(map(str, q))}"]
                for a in atoms:
                    lost.pop(a, None)
            elif kind == "gate":
                lines += [f"{inst.name} {' '.join(map(str, q))}", *errors]
            elif kind == "move":
                lines.append(f"SWAP {q[0]} {q[1]}")
            else:
                lines.append(
                    str(
                        stim.CircuitInstruction(
                            inst.name, inst.targets_copy(), inst.gate_args_copy()
                        )
                    )
                )
        dem = stim.Circuit("\n".join(lines)).detector_error_model(decompose_errors=True)
        merged: dict[tuple[tuple[int, ...], bool], float] = {}
        for inst in dem.flattened():
            if isinstance(inst, stim.DemInstruction) and inst.type == "error":
                x = inst.args_copy()[0]
                for group in inst.target_groups():
                    dets = tuple(sorted(t.val for t in group if t.is_relative_detector_id()))
                    flip = sum(t.is_logical_observable_id() for t in group) % 2 == 1
                    if dets:
                        y = merged.get((dets, flip))
                        merged[(dets, flip)] = x if y is None else y * (1 - x) + x * (1 - y)
        out.append(merged)
    return m2l, out


@pytest.mark.parametrize("name", list(WALKER_CIRCUITS))
def test_walker_matches_an_independent_reference(name: str) -> None:
    problem = custom_problem(WALKER_CIRCUITS[name])
    m2l, want = reference_marginal_edges(problem.pauli_free_circuit)
    assert problem.model.measurement_to_loss.to_lists() == m2l
    got = marginal_edges(problem)
    assert len(got) == len(want) and any(want)
    for m, edges in enumerate(got):
        assert {(d, o): q for d, o, q in edges} == pytest.approx(want[m], rel=1e-14), m


def test_walker_needs_a_pauli_free_circuit() -> None:
    problem = memory_problem()
    noisy = SimpleNamespace(model=problem.model, pauli_free_circuit=problem.circuit)
    with pytest.raises(ValueError, match="Pauli-free"):
        _marginal_program(cast(Any, noisy))


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_tagged_pass_equals_per_measurement_dems(which: str) -> None:
    """Every measurement's edges equal those of a DEM of its own insertions only."""
    problem = memory_problem() if which == "memory" else transversal_problem()
    edges = marginal_edges(problem)
    prog = _marginal_program(problem)
    owners = set(prog.owner.tolist()) - {-1}
    assert owners and any(edges)
    for m in range(problem.num_measurements):
        if m not in owners:
            assert edges[m] == []
            continue
        ((dets, obs, p),) = marginal_dem_task((prog.lines, prog.owner, [m], problem.obs_index))
        merged: dict[tuple[tuple[int, ...], bool], float] = {}
        for d, o, x in zip(dets, obs, p, strict=True):
            q = merged.get((tuple(d), o))
            merged[(tuple(d), o)] = x if q is None else q * (1 - x) + x * (1 - q)
        got = {(d, o): q for d, o, q in edges[m]}
        assert got.keys() == merged.keys(), m
        for k, q in merged.items():
            assert got[k] == pytest.approx(q, rel=1e-13, abs=1e-15)
    assert all(0 < q <= 0.5 for m in edges for _, _, q in m)


def test_transversal_needs_per_measurement_decomposition() -> None:
    """stim decomposes hyperedges with the graphlike errors of the whole model, so a single
    combined pass gets some measurements wrong; ``marginal_edges`` recomputes those."""
    problem = transversal_problem()
    prog = _marginal_program(problem)
    dem = stim.Circuit(prog.text()).detector_error_model(decompose_errors=True)
    decomposed = {
        int(inst.tag[1:])
        for inst in dem.flattened()
        if isinstance(inst, stim.DemInstruction)
        and inst.type == "error"
        and len(inst.target_groups()) > 1
    }
    single_pass: dict[int, set[tuple[tuple[int, ...], bool]]] = {m: set() for m in decomposed}
    for inst in dem.flattened():
        if isinstance(inst, stim.DemInstruction) and inst.type == "error":
            m = int(inst.tag[1:])
            for group in inst.target_groups() if m in decomposed else ():
                dets = tuple(sorted(t.val for t in group if t.is_relative_detector_id()))
                flip = any(t.is_logical_observable_id() for t in group)
                if dets:
                    single_pass[m].add((dets, flip))
    edges = marginal_edges(problem)
    assert any({(d, o) for d, o, _ in edges[m]} != single_pass[m] for m in decomposed)


# --------------------------------------------------------------------------------------------
# Reweighted matching engine
# --------------------------------------------------------------------------------------------


def test_base_graph_matches_reference_check_matrix() -> None:
    problem = memory_problem()
    base = BaseGraph.from_problem(problem)
    assert BaseGraph.from_problem(problem) is base  # memoised
    h, w, f = reference_check_matrix(problem)
    np.testing.assert_array_equal(base.H.toarray(), h.toarray())  # no parallel columns here
    np.testing.assert_array_equal(base.weight, w)
    np.testing.assert_array_equal(base.fault, f.toarray()[0].astype(bool))
    assert base.avg_weight == pytest.approx(float(np.mean(w)), rel=1e-13)


def test_parallel_base_columns_keep_the_smallest_weight() -> None:
    problem = custom_problem(
        """
        R 0 1
        X_ERROR(0.01) 0
        CX 0 1
        X_ERROR(0.2) 0
        M 0 1
        DETECTOR[Z_0] rec[-2]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
        """
    )
    # X before the CX flips D0 and L0; X after it flips D0 only: parallel boundary columns
    base = BaseGraph.from_problem(problem)
    assert base.num_pairs == 1
    assert base.weight[0] == pytest.approx(math.log(0.8 / 0.2))
    assert not base.fault[0]


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_merged_weights_equal_pymatching_independent_merges(which: str) -> None:
    problem = memory_problem() if which == "memory" else transversal_problem()
    prepared = prepare(problem, MarginalMatchingConfig(detectors=problem.detectors))
    session = prepared.open()
    contributions = marginal_contributions(problem)
    rng = np.random.default_rng(3)
    measured = [m for m, c in enumerate(contributions) if c]
    for _ in range(10):
        heralds = np.sort(rng.choice(measured, size=6, replace=False))
        ours = edge_weights(session.matching(heralds))
        ref = edge_weights(
            per_shot_matching(problem, [c for m in heralds for c in contributions[m]])
        )
        assert ours.keys() == ref.keys()
        for k, w in ref.items():
            assert ours[k] == pytest.approx(w, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("experiment", [Experiment.MEMORY, Experiment.TRANSVERSAL_CNOT])
def test_predictions_equal_per_shot_procedure(experiment: Experiment) -> None:
    problem = memory_problem() if experiment is Experiment.MEMORY else transversal_problem()
    prepared: PreparedDecoder = prepare_decoder(
        problem,
        MarginalMatchingConfig(detectors=problem.detectors, observable=problem.observable),
    )
    assert prepared.kind == "matching"
    batch = shots(experiment)
    result = prepared.open().decode(batch)
    assert result.pred.shape == result.status.shape == (batch.num_shots,)
    assert not result.status.any() and result.seconds > 0
    want = per_shot_decode(problem, batch, marginal_contributions(problem))
    np.testing.assert_array_equal(result.pred, want)
    if experiment is Experiment.MEMORY:  # (the transversal circuit is far above threshold)
        obs = batch.obs_bool()[:, problem.obs_index]
        naive = NaiveFallback.from_problem(problem).predict(batch.det_bool(problem.det_columns))
        assert np.sum(result.pred != obs) < np.sum(naive != obs)  # loss information helps


def test_replicas_share_graphs() -> None:
    """m > 1 replicas without herald flips share their heralds: one graph per group."""
    problem = memory_problem()
    batch = LossSampler(bundle().circuit, 0.0).sample(60, 4, seed=8)
    result = prepare(problem, MarginalMatchingConfig(detectors=("Z_0",))).open().decode(batch)
    np.testing.assert_array_equal(
        result.pred, per_shot_decode(problem, batch, marginal_contributions(problem))
    )


def test_selection_and_hard_timeout() -> None:
    problem = memory_problem()
    session = prepare(problem, MarginalMatchingConfig(detectors=("Z_0",))).open()
    batch = shots()
    full = session.decode(batch)
    idx = np.array([7, 3, 200, 3], dtype=np.int64)
    np.testing.assert_array_equal(session.decode(batch, idx).pred, full.pred[idx])
    np.testing.assert_array_equal(session.decode(batch, slice(10, 50)).pred, full.pred[10:50])
    res = session.decode(batch, idx, hard_timeout=[1, 2], on_shot=lambda k: None)
    assert res.status.tolist() == [0, Status.HARD_TIMEOUT, Status.HARD_TIMEOUT, 0]
    naive = NaiveFallback.from_problem(problem).predict(batch.det_bool(problem.det_columns))
    np.testing.assert_array_equal(res.pred[1:3], naive[idx[1:3]])
    np.testing.assert_array_equal(res.pred[[0, 3]], full.pred[idx[[0, 3]]])
    quiet = ~batch.det_bool(problem.det_columns).any(axis=1)
    assert quiet.any() and not full.pred[quiet].any()
    session.close()


def test_pickled_prepared_decoder() -> None:
    problem = memory_problem()
    prepared = prepare(problem, MarginalMatchingConfig(detectors=("Z_0",)))
    clone = pickle.loads(pickle.dumps(prepared))
    batch = shots()
    np.testing.assert_array_equal(
        clone.open().decode(batch).pred, prepared.open().decode(batch).pred
    )


def test_extra_pairs_take_the_first_contributors_observable() -> None:
    problem = memory_problem()
    base = BaseGraph.from_problem(problem)
    index = base.index()
    num = problem.num_detectors
    outside = next((a, b) for a in range(num) for b in range(a + 1, num) if (a, b) not in index)
    inside = next(iter(index))
    m0, m1 = 0, 1
    edges: list[list[tuple[tuple[int, ...], bool]]] = [[] for _ in range(problem.num_measurements)]
    edges[m0] = [(outside, True), (inside, not bool(base.fault[index[inside]]))]
    edges[m1] = [(outside, False)]
    table = EdgeTable.build(base, edges)
    assert table.extra.shape[1] == 1 and table.measurement_edges(m0)[0] == (outside, True)
    factor = np.array([0.2, 0.5, 0.6])
    session = ReweightedMatchingSession(
        problem.view, table, np.log(factor), NaiveFallback.from_problem(problem)
    )
    pairs, weights, faults = session.merged_weights(np.array([m0, m1]))
    assert len(pairs) == base.num_pairs + 1 and pairs[-1] == base.num_pairs
    assert faults[-1] == 1  # first contributor (m0) flips the observable
    assert weights[-1] == pytest.approx(2 * math.atanh(0.2 * 0.6))
    j = index[inside]
    assert faults[j] == base.fault[j]  # base pairs keep the base observable
    flip = math.tanh(base.weight[j] / 2)
    assert weights[j] == pytest.approx(2 * math.atanh(flip * 0.5))
    pairs, _, faults = session.merged_weights(np.array([m1]))
    assert faults[-1] == 0
    ref = per_shot_matching(
        problem,
        [
            (outside, True, 2 * math.atanh(0.2), 1),
            (inside, False, 2 * math.atanh(0.5), 1),
            (outside, False, 2 * math.atanh(0.6), 1),
        ],
    )
    got = session.matching(np.array([m0, m1]))
    assert edge_weights(got).keys() == edge_weights(ref).keys()
    assert got.get_edge_data(*outside)["fault_ids"] == ref.get_edge_data(*outside)["fault_ids"]


def test_factor_validation_and_unit_factors() -> None:
    problem = memory_problem()
    prepared = prepare(problem, MarginalMatchingConfig(detectors=("Z_0",)))
    fallback = prepared.fallback
    with pytest.raises(ValueError, match="log factors"):
        ReweightedMatchingSession(problem.view, prepared.table, prepared.log_factor[:-1], fallback)
    for bad in (0.1, np.nan):  # a factor above 1 or no factor at all
        with pytest.raises(ValueError, match="1 - 2q"):
            ReweightedMatchingSession(
                problem.view, prepared.table, np.full_like(prepared.log_factor, bad), fallback
            )
    ones = ReweightedMatchingSession(
        problem.view, prepared.table, np.zeros_like(prepared.log_factor), fallback
    )
    assert not ones.useful_meas.any()  # factor 1 = no reweighting: the base graph
    batch = shots()
    naive = fallback.predict(batch.det_bool(problem.det_columns))
    np.testing.assert_array_equal(ones.decode(batch).pred, naive)


def test_unmatchable_syndrome_predicts_zero() -> None:
    """Without Pauli noise the base graph is empty; an unexplained detection event predicts 0."""
    spec = CircuitSpec(variant=Variant.MIDSWAP)
    problem = LossProblem.build(build_circuit(spec, 3, PAULI_FREE), ["Z_0"], "")
    session = prepare(problem, MarginalMatchingConfig(detectors=("Z_0",))).open()
    assert session.num_base == 0
    batch = LossSampler(problem.bundle.circuit, 0.0).sample(16, 1, seed=2)
    det = np.zeros_like(batch.det)
    det[problem.det_columns[0], 0] = 1  # shot 0: one detection event and no herald
    broken = ShotBatch(
        det=det, obs=batch.obs, herald=np.zeros_like(batch.herald), n_patterns=16, m=1
    )
    result = session.decode(broken)
    assert not result.pred.any() and session.unmatched == 1
    assert result.status[0] == Status.UNMATCHED and not result.status[1:].any()
    assert session.decode(broken, hard_timeout=[0]).status[0] == Status.HARD_TIMEOUT
    assert session.decode(batch).pred.shape == (16,)


def test_merge_precision_at_extreme_probabilities() -> None:
    """Merged weights equal pymatching's independent merges within 1e-12 (absolute or relative)
    also for p -> 0 and p = 0.5 edges, where 1 - 2p loses all digits in float64."""
    problem = custom_problem(
        """
        R 0 1 2
        X_ERROR(1e-13) 0
        X_ERROR(0.5) 1
        X_ERROR(0.01) 2
        CX 0 1
        M 0 1 2
        DETECTOR[Z_0] rec[-3]
        DETECTOR[Z_0] rec[-3] rec[-2]
        DETECTOR[Z_0] rec[-1]
        OBSERVABLE_INCLUDE[Z_0](0) rec[-1]
        """
    )
    base = BaseGraph.from_problem(problem)
    assert sorted(base.index()) == [(0,), (1,), (2,)]  # p = 1e-13, 0.5 and 0.01
    spec = [  # per measurement: (detectors, observable, q); (0, 2) and (1, 2) are extra pairs
        [((0,), False, 1e-12), ((1,), True, 1e-9), ((0, 2), True, 1e-15)],
        [((0,), False, 1e-15), ((2,), True, 0.5), ((1, 2), False, 0.4999999)],
        [((2,), True, 1e-9), ((0, 2), False, 1e-12), ((0,), False, 0.3)],
    ]
    edges = [[(d, o) for d, o, _ in m] for m in spec]
    q = [x for m in spec for _, _, x in m]
    table = EdgeTable.build(base, edges)
    session = ReweightedMatchingSession(
        problem.view,
        table,
        log_factor_of_probability(np.asarray(q)),
        NaiveFallback.from_problem(problem),
    )
    contributions = [[(d, o, math.log((1 - x) / x), 1) for d, o, x in m] for m in spec]
    for heralds in ([0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]):
        ours = edge_weights(session.matching(np.asarray(heralds)))
        ref = edge_weights(
            per_shot_matching(problem, [c for m in heralds for c in contributions[m]])
        )
        assert ours.keys() == ref.keys()
        for k, w in ref.items():
            assert ours[k] == pytest.approx(w, rel=1e-12, abs=1e-12), (heralds, k)


def test_log_factor_helpers() -> None:
    q = np.array([0.0, 1e-300, 1e-15, 1e-9, 0.01, 0.3, 0.4999999, 0.5])
    lf = log_factor_of_probability(q)
    assert lf[0] == 0.0 and lf[-1] == -np.inf and np.all(np.diff(lf) < 0)
    w = np.array([1e-12, 1e-8, 0.5, 0.999, 1.0, 1.001, 3.0, 19.0, 40.0, 700.0])
    ref = [math.log(math.tanh(x / 2)) if x < 19 else math.log1p(-2 / (math.exp(x) + 1)) for x in w]
    np.testing.assert_allclose(log_factor_of_weight(w), ref, rtol=1e-14)
    np.testing.assert_array_equal(log_factor_of_weight(-w), log_factor_of_weight(w))  # |tanh|
    np.testing.assert_allclose(weight_of_log_factor(log_factor_of_weight(w)), w, rtol=1e-12)
    assert weight_of_log_factor(np.array(-np.inf)) == 0.0
    assert log_factor_of_weight(np.array(0.0)) == -np.inf
