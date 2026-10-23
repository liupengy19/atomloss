"""Envelope-MLE and Average-MLE against an exact pure-numpy MLE oracle on small real circuits.

The oracle is a min-plus dynamic programme over the 2**(D+1) (syndrome, observable) states of a
problem with D <= 16 detectors, built independently of the decoder code: the Pauli mechanisms
come from ``gauge_tolerant_dem`` of the loss-free circuit, the remove-gates rows of every event
from its own per-event DEM (``circuit_from_loss_events`` + ``gauge_tolerant_dem``), the
Pauli-envelope rows from ``EventRows`` (pinned by the golden regression tests), and the loss
patterns of a measurement by plain subset enumeration with Python dicts.

- Envelope-MLE: minimise ``sum_i x_i ln((1 - p_i) / p_i) + sum_m -ln P_m(pattern_m)`` over Pauli
  mechanisms ``x`` and one pattern per heralded measurement with candidates, subject to the
  syndrome; the decoder must return that optimum and an optimal observable (either on a tie).
- Average-MLE: the per-shot DEM (Pauli mechanisms XOR-combined with every heralded measurement's
  loss-averaged mechanisms) decoded exactly by the same programme.

Shots: heralds on random measurements, on two consecutive measurements of one atom slot, on
final-round measurements and on measurements without candidate events (FLAG_NO_CANDIDATE), no
herald at all; syndromes drawn from the remove-gates model or uniformly (toric: odd parity is
impossible and must raise ``MilpInfeasibleError``). MIPGap 0.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import AverageMLEConfig, EnvelopeMLEConfig
from atomloss.config.enums import Basis, Envelope, Experiment, Order, Variant
from atomloss.decoders.base import Status
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss import LossModel, circuit_from_loss_events, gauge_tolerant_dem
from atomloss.loss.batch import ShotBatch

P = 0.02402123320025837  # golden "prod" p


def alternating(variant: Variant, **kw: object) -> CircuitSpec:
    """``variant`` with alternating CNOT orders (N0/N3, Z0/Z3)."""
    orders = {"x_order": (Order.N0, Order.N3), "z_order": (Order.Z0, Order.Z3)}
    return CircuitSpec(variant=variant, **orders, **kw)  # pyright: ignore[reportArgumentType]


TOL = 1e-6  # relative: objective agreement and oracle ties


def rates(loss_scale: float = 1.0) -> NoiseRates:
    pauli, loss = 0.5 * P, 0.25 * P * loss_scale
    return NoiseRates(
        reset=pauli,
        gate1=pauli,
        gate2=pauli,
        measure=pauli,
        idle_pauli=pauli,
        loss=loss,
        idle_loss=loss,
        herald_flip=0.25 * P,
    )


@dataclass(frozen=True)
class Case:
    spec: CircuitSpec
    d: int
    rounds: int
    detectors: tuple[str, ...] = ()
    observable: str = ""
    loss_scale: float = 1.0


CNOT = alternating(
    Variant.MIDSWAP, experiment=Experiment.TRANSVERSAL_CNOT, bases=(Basis.Z, Basis.Z)
)
CASES = {
    "midswap_r1": Case(alternating(Variant.MIDSWAP), 3, 1),
    "rotated_no_data_loss": Case(
        CircuitSpec(variant=Variant.ROTATED, loss_on_data=False), 3, 2, ("Z_0",)
    ),
    "toric_r1": Case(alternating(Variant.TORIC_MIDSWAP), 4, 1, ("Z_0",)),
}
SLOW_CASES = {
    "midswap_r3": Case(alternating(Variant.MIDSWAP), 3, 3, ("Z_0",)),
    "swap_r3": Case(alternating(Variant.SWAP), 3, 3, ("Z_0",)),
    "rotated_no_ancilla_loss": Case(
        CircuitSpec(variant=Variant.ROTATED, loss_on_ancilla=False), 3, 3, ("Z_0",)
    ),
    "meteor_r2": Case(CircuitSpec(variant=Variant.METEOR), 3, 2, ("Z_0",)),
    "cnot_r2": Case(CNOT, 3, 2, ("Z_1",), "Z_1"),
    "midswap_r3_loss_x10": Case(alternating(Variant.MIDSWAP), 3, 3, ("Z_0",), "", 10.0),
}


def masks(dem: stim.DetectorErrorModel, obs_index: int, num_dets: int) -> list[tuple[int, float]]:
    """(bit mask, p) per error: bit d = detector d, bit num_dets = observable ``obs_index``."""
    out = []
    for inst in dem.flattened():
        assert isinstance(inst, stim.DemInstruction)
        if inst.type != "error" or inst.args_copy()[0] == 0:
            continue
        mask = 0
        for t in inst.targets_copy():
            if not isinstance(t, stim.DemTarget):
                continue  # separators
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id() and t.val == obs_index:
                mask ^= 1 << num_dets
        out.append((mask, inst.args_copy()[0]))
    return out


def xor_p(a: float, b: float) -> float:
    return a + b - 2 * a * b


class Oracle:
    """Exact MLE of the decoders' models by min-plus DP (see the module docstring)."""

    def __init__(self, problem: LossProblem) -> None:
        self.D = d = problem.num_detectors
        assert d <= 16
        self.idx = np.arange(1 << (d + 1), dtype=np.int64)
        self.pauli: dict[int, float] = {}
        for mask, p in masks(
            gauge_tolerant_dem(problem.circuit_without_loss), problem.obs_index, d
        ):
            self.pauli[mask] = xor_p(self.pauli.get(mask, 0.0), p)
        self.dp_pauli = self.dp(self.pauli)
        model = problem.model
        self.m2l = [
            model.measurement_to_loss.row(m).tolist() for m in range(model.num_measurements)
        ]
        self.p_loss = model.loss_prob.tolist()
        events = sorted({e for row in self.m2l for e in row})
        pauli_free = LossModel.from_circuit(problem.pauli_free_circuit)
        envelope = EventRows.build(problem, Envelope.PAULI)
        self.rows = {Envelope.REMOVE_GATES: {}, Envelope.PAULI: {}}
        for e in events:
            dem = gauge_tolerant_dem(circuit_from_loss_events(pauli_free, [e]))
            self.rows[Envelope.REMOVE_GATES][e] = masks(dem, problem.obs_index, d)
            keys, q = envelope.event_keys(e), envelope.dem.p[envelope.rows(e)].tolist()
            self.rows[Envelope.PAULI][e] = [
                (sum(1 << t for t in dets) | (int(o) << d), qq)
                for (dets, o), qq in zip(keys, q, strict=True)
            ]
        self.patterns = {env: [self._patterns(env, ev) for ev in self.m2l] for env in self.rows}

    def dp(self, mechanisms: dict[int, float]) -> np.ndarray:
        """Minimum cost of reaching every state with independent mechanisms {mask: p}."""
        cost = np.full(len(self.idx), np.inf)
        cost[0] = 0.0
        for mask, p in mechanisms.items():
            cost = np.minimum(cost, cost[self.idx ^ mask] + math.log((1 - p) / p))
        return cost

    def _patterns(self, env: Envelope, events: list[int]) -> dict[int, float]:
        prob: dict[int, float] = {}
        for e in events:
            rows = self.rows[env][e]
            for bits in itertools.product((False, True), repeat=len(rows)):
                mask, p = 0, self.p_loss[e]
                for b, (row, q) in zip(bits, rows, strict=True):
                    mask ^= row if b else 0
                    p *= q if b else 1 - q
                prob[mask] = prob.get(mask, 0.0) + p
        total = sum(prob.values())
        return {k: -math.log(v / total) for k, v in prob.items()}

    def envelope_mle(self, env: Envelope, s: int, heralds: list[int]) -> tuple[float, float]:
        """Optimal cost with observable 0 and with observable 1."""
        combos = {0: 0.0}
        for m in heralds:
            if not self.m2l[m]:
                continue  # no candidate event: its constraint is dropped
            new: dict[int, float] = {}
            for cm, cc in combos.items():
                for pm, pw in self.patterns[env][m].items():
                    if cc + pw < new.get(cm ^ pm, math.inf):
                        new[cm ^ pm] = cc + pw
            combos = new
        keys = np.fromiter(combos, dtype=np.int64)
        costs = np.fromiter(combos.values(), dtype=np.float64)
        return tuple(  # type: ignore[return-value]
            float(np.min(self.dp_pauli[(s | (b << self.D)) ^ keys] + costs)) for b in (0, 1)
        )

    def average_mle(self, s: int, heralds: list[int]) -> tuple[float, float]:
        mech = dict(self.pauli)
        for m in heralds:
            events = self.m2l[m]
            total = sum(self.p_loss[e] for e in events)
            averaged: dict[int, float] = {}
            for e in events:
                for row, q in self.rows[Envelope.REMOVE_GATES][e]:
                    averaged[row] = xor_p(averaged.get(row, 0.0), q * self.p_loss[e] / total)
            for row, q in averaged.items():
                mech[row] = xor_p(mech.get(row, 0.0), q)
        cost = self.dp(mech)
        return float(cost[s]), float(cost[s | (1 << self.D)])

    def sample(self, rng: np.random.Generator, heralds: list[int]) -> int:
        """A syndrome of the remove-gates model (Pauli errors + one event per herald)."""
        s = 0
        for mask, p in self.pauli.items():
            s ^= mask if rng.random() < p else 0
        for m in heralds:
            if self.m2l[m]:
                w = np.array([self.p_loss[e] for e in self.m2l[m]])
                e = self.m2l[m][rng.choice(len(w), p=w / w.sum())]
                for row, _ in self.rows[Envelope.REMOVE_GATES][e]:
                    s ^= row if rng.random() < 0.5 else 0
        return s & ((1 << self.D) - 1)


def shots(problem: LossProblem, oracle: Oracle, n: int, seed: int):
    """(syndromes, heralds) of n shots; see the module docstring."""
    rng = np.random.default_rng(seed)
    qubits = [
        t.value
        for op in problem.circuit
        if isinstance(op, stim.CircuitInstruction) and op.name in ("M", "MX", "MR")
        for t in op.targets_copy()
    ]
    slots = defaultdict(list)
    for m, q in enumerate(qubits):
        slots[q].append(m)
    repeated = [ms for ms in slots.values() if len(ms) > 1]
    with_events = [m for m, ev in enumerate(oracle.m2l) if ev]
    without = [m for m, ev in enumerate(oracle.m2l) if not ev]
    final = list(range(problem.num_measurements - len(slots) // 2, problem.num_measurements))
    out = []
    for _ in range(n):
        h: set[int] = set()
        if rng.random() > 0.05:
            h.update(rng.choice(with_events, size=int(rng.integers(1, 4)), replace=False).tolist())
            if rng.random() < 0.4:
                ms = repeated[int(rng.integers(len(repeated)))]
                j = int(rng.integers(len(ms) - 1))
                h.update(ms[j : j + 2])
            if rng.random() < 0.4:
                h.add(int(rng.choice(final)))
            if without and rng.random() < 0.4:
                h.add(int(rng.choice(without)))
        heralds = sorted(h)
        if rng.random() < 0.15:
            s = int(rng.integers(0, 1 << oracle.D)) if rng.random() < 0.7 else 0
        else:
            s = oracle.sample(rng, heralds)
        out.append((s, heralds))
    return out


def batch_of(problem: LossProblem, shot_list) -> ShotBatch:
    n = len(shot_list)
    det = np.zeros((n, problem.bundle.num_detectors), dtype=np.uint8)
    herald = np.zeros((n, problem.num_measurements), dtype=np.uint8)
    for i, (s, heralds) in enumerate(shot_list):
        det[i, problem.det_columns] = [(s >> k) & 1 for k in range(problem.num_detectors)]
        herald[i, heralds] = 1
    obs = np.zeros((n, problem.bundle.circuit.num_observables), dtype=np.uint8)

    def pack(bits: np.ndarray) -> np.ndarray:
        return np.packbits(bits.T, axis=1, bitorder="little")

    return ShotBatch(det=pack(det), obs=pack(obs), herald=pack(herald), n_patterns=n, m=1)


def check(case: Case, n: int, seed: int, gurobi_env) -> None:
    from atomloss.decoders.gurobi import MilpInfeasibleError

    del gurobi_env
    bundle = build_circuit(case.spec, case.d, rates(case.loss_scale), rounds=case.rounds)
    problem = LossProblem.build(bundle, case.detectors, case.observable)
    oracle = Oracle(problem)
    shot_list = shots(problem, oracle, n, seed)
    batch = batch_of(problem, shot_list)
    common = {
        "detectors": case.detectors,
        "observable": case.observable,
        "mip_gap": 0.0,
        "gurobi_params": {"Threads": 1},
    }
    configs = [
        EnvelopeMLEConfig(envelope=Envelope.PAULI, **common),
        EnvelopeMLEConfig(envelope=Envelope.REMOVE_GATES, **common),
        AverageMLEConfig(**common),
    ]
    flagged = np.array([any(not oracle.m2l[m] for m in h) for _, h in shot_list])
    for cfg in configs:
        if isinstance(cfg, EnvelopeMLEConfig):
            best = [oracle.envelope_mle(cfg.envelope, s, h) for s, h in shot_list]
        else:
            best = [oracle.average_mle(s, h) for s, h in shot_list]
        session = prepare_decoder(problem, cfg).open()
        infeasible = [i for i, b in enumerate(best) if math.isinf(min(b))]
        for i in infeasible:
            with pytest.raises(MilpInfeasibleError, match=f"batch shot {i},"):
                session.decode(batch, [i])
        ok = np.array([i for i in range(n) if i not in infeasible], dtype=np.int64)
        result = session.decode(batch, ok)
        assert result.objective is not None
        for k, i in enumerate(ok.tolist()):
            b0, b1 = best[i]
            opt, tol = min(b0, b1), TOL * max(1.0, min(b0, b1))
            assert abs(result.objective[k] - opt) <= tol, (cfg, i, result.objective[k], b0, b1)
            assert abs(b0 - b1) <= tol or bool(result.pred[k]) == (b1 < b0), (cfg, i)
        want = np.where(flagged[ok], Status.FLAG_NO_CANDIDATE, Status.OK)
        np.testing.assert_array_equal(result.status, want)


@pytest.mark.gurobi
@pytest.mark.parametrize("name", list(CASES))
def test_matches_exact_mle(name: str, gurobi_env) -> None:
    check(CASES[name], 60, sum(map(ord, name)), gurobi_env)


@pytest.mark.gurobi
@pytest.mark.slow
@pytest.mark.parametrize("name", list(SLOW_CASES))
def test_matches_exact_mle_slow(name: str, gurobi_env) -> None:
    check(SLOW_CASES[name], 150, sum(map(ord, name)), gurobi_env)


def test_cases_exercise_every_situation() -> None:
    """The default cases contain flags without candidates and impossible (odd) toric syndromes."""
    rot = CASES["rotated_no_data_loss"]
    problem = LossProblem.build(
        build_circuit(rot.spec, rot.d, rates(), rounds=rot.rounds), rot.detectors, ""
    )
    assert not problem.view.has_candidate.all()
    tor = CASES["toric_r1"]
    problem = LossProblem.build(
        build_circuit(tor.spec, tor.d, rates(), rounds=tor.rounds), tor.detectors, ""
    )
    oracle = Oracle(problem)
    assert math.isinf(min(oracle.envelope_mle(Envelope.PAULI, 1, [])))  # odd parity
