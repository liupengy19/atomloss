"""LossSampler and circuit_from_loss_events on random small CSS loss circuits.

The oracle does not use ``atomloss.loss``: ``naive_regen`` walks the input instructions with a lost
flag per qubit slot (a loss lasts until the atom is measured or refilled,
shuttling swaps move it, every gate touching a lost atom is dropped and a lost measurement gets
``X_ERROR(0.5)`` + ``Z_ERROR(0.5)``), and the exact joint distribution of all detectors and
observables comes from convolving the mechanisms of stim's gauge DEM over every outcome. Sampled
shots are compared with it on the full joint histogram (chi-square; outcomes of probability 0 must
never occur) and heralds must be exact. The random circuits repeat qubits inside instructions,
lose atoms several times before a measurement, and put losses next to shuttles and refills.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import stim
from scipy.stats import chi2
from test_sampler_stats import Sampler

from atomloss.loss import LossModel, LossSampler, circuit_from_loss_events
from atomloss.loss.sampler import _Gate2, _Run

PAULI = ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR")
MEASUREMENTS = ("M", "MX", "MR")


def random_circuit(rng: np.random.Generator) -> stim.Circuit:
    """A random CSS loss circuit on 2-5 qubits with at most 9 detectors and 2 observables."""
    nq = int(rng.integers(2, 6))
    circuit = stim.Circuit()
    num_meas = num_det = num_inc = 0

    def qubits(k: int) -> list[int]:
        return rng.integers(0, nq, size=k).tolist()

    def pairs(k: int) -> list[int]:
        return [q for _ in range(k) for q in rng.choice(nq, size=2, replace=False).tolist()]

    def records(k: int) -> list[stim.GateTarget]:
        picks = rng.choice(np.arange(1, num_meas + 1), size=min(k, num_meas), replace=False)
        return [stim.target_rec(-int(r)) for r in picks]

    for q in range(nq):
        circuit.append(str(rng.choice(["R", "RX"])), [q])
    for _ in range(int(rng.integers(8, 30))):
        r = rng.random()
        if r < 0.18:
            circuit.append("CX", pairs(int(rng.integers(1, 4))))
        elif r < 0.24:
            circuit.append("SWAP", pairs(int(rng.integers(1, 3))))
        elif r < 0.30:
            circuit.append("SWAP", pairs(int(rng.integers(1, 3))), tag="SHUTTLING_SWAP")
        elif r < 0.45:
            p = float(rng.choice([0.1, 0.3]))
            circuit.append("I_ERROR", qubits(int(rng.integers(1, 4))), p, tag="loss")
        elif r < 0.50:
            circuit.append(
                str(rng.choice(["R", "RX"])), qubits(int(rng.integers(1, 3))), tag="REFILL"
            )
        elif r < 0.55:
            circuit.append(str(rng.choice(["R", "RX"])), qubits(int(rng.integers(1, 3))))
        elif r < 0.72:
            targets = qubits(int(rng.integers(1, 4)))
            args = [float(rng.choice([0.0, 0.05]))] if rng.random() < 0.5 else []
            circuit.append(str(rng.choice(MEASUREMENTS)), targets, args)
            num_meas += len(targets)
        elif r < 0.82:
            if rng.random() < 0.3:
                circuit.append("DEPOLARIZE2", pairs(int(rng.integers(1, 3))), 0.08)
            else:
                circuit.append(str(rng.choice(PAULI[::2])), qubits(int(rng.integers(1, 3))), 0.07)
        elif r < 0.85:
            circuit.append("TICK", [])
        elif num_meas and num_det < 7 and r < 0.95:
            circuit.append("DETECTOR", records(int(rng.integers(1, 4))))
            num_det += 1
        elif num_meas and num_inc < 3:
            circuit.append(
                "OBSERVABLE_INCLUDE", records(int(rng.integers(1, 3))), int(rng.integers(2))
            )
            num_inc += 1
    circuit.append("M", list(range(nq)))
    num_meas += nq
    for _ in range(int(rng.integers(1, 4))):
        if num_det < 9:
            circuit.append("DETECTOR", records(int(rng.integers(1, 4))))
            num_det += 1
    if num_inc == 0:
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return circuit


def without_pauli_noise(circuit: stim.Circuit) -> stim.Circuit:
    out = stim.Circuit()
    for op in circuit:
        assert isinstance(op, stim.CircuitInstruction)
        if op.name in MEASUREMENTS:
            out.append(op.name, op.targets_copy(), tag=op.tag)
        elif op.name not in PAULI:
            out.append(op)
    return out


def naive_regen(circuit: stim.Circuit, pattern: np.ndarray) -> tuple[stim.Circuit, np.ndarray]:
    """Gate-deleted circuit of one loss pattern and its true heralds, one target at a time."""
    lost = [False] * circuit.num_qubits
    event = 0
    heralds: list[bool] = []
    out = stim.Circuit()
    for op in circuit:
        assert isinstance(op, stim.CircuitInstruction)
        name, tag = op.name, op.tag
        targets = [t.value for t in op.targets_copy()]
        pairs = (
            list(zip(targets[::2], targets[1::2], strict=True))
            if name == "SWAP" or name == "CX"
            else []
        )
        if tag == "loss":
            for q in targets:
                lost[q] |= bool(pattern[event])
                event += 1
        elif tag == "REFILL":
            for q in targets:
                lost[q] = False
        elif name == "SWAP" and tag == "SHUTTLING_SWAP":
            for a, b in pairs:
                lost[a], lost[b] = lost[b], lost[a]
            out.append(op)
        elif name in ("CX", "SWAP"):
            for a, b in pairs:
                if not (lost[a] or lost[b]):
                    out.append(name, [a, b], tag=tag)
        elif name in MEASUREMENTS:
            for q in targets:
                heralds.append(lost[q])
                if lost[q]:
                    out.append("X_ERROR", [q], 0.5)
                    out.append("Z_ERROR", [q], 0.5)
                    lost[q] = False
            out.append(op)
        else:
            out.append(op)
    assert event == len(pattern)
    return out, np.asarray(heralds, dtype=np.bool_)


def exact_joint(circuit: stim.Circuit) -> np.ndarray:
    """Probability of every outcome; index bit i is detector i, then observable bits."""
    num_det = circuit.num_detectors
    converted = stim.Circuit()
    bit_of: list[int] = []  # per converted detector: its output bit
    for op in circuit:
        assert isinstance(op, stim.CircuitInstruction)
        if op.name == "OBSERVABLE_INCLUDE":
            bit_of.append(1 << (num_det + int(op.gate_args_copy()[0])))
            converted.append("DETECTOR", op.targets_copy())
        else:
            if op.name == "DETECTOR":
                bit_of.append(1 << sum(b < 1 << num_det for b in bit_of))
            converted.append(op)
    dem = converted.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    size = 1 << (num_det + circuit.num_observables)
    dist = np.zeros(size)
    dist[0] = 1.0
    index = np.arange(size)
    for inst in dem.flattened():
        if not isinstance(inst, stim.DemInstruction) or inst.type != "error":
            continue
        (p,) = inst.args_copy()
        mask = 0
        for t in inst.targets_copy():
            if isinstance(t, stim.DemTarget) and t.is_relative_detector_id():
                mask ^= bit_of[t.val]
        if mask and p > 0:
            dist = (1 - p) * dist + p * dist[index ^ mask]
    return dist


def chi2_pvalue(counts: np.ndarray, probs: np.ndarray) -> tuple[float, int]:
    """Goodness of fit (cells below 5 expected counts pooled) and hits of impossible outcomes."""
    impossible = probs < 1e-14
    violations = int(counts[impossible].sum())
    expected = probs[~impossible] * counts.sum()
    observed = counts[~impossible]
    small = expected < 5
    if small.any():
        expected = np.append(expected[~small], expected[small].sum())
        observed = np.append(observed[~small], observed[small].sum())
    if len(expected) < 2:
        return 1.0, violations
    stat = float(((observed - expected) ** 2 / expected).sum())
    return float(chi2.sf(stat, len(expected) - 1)), violations


@dataclass(frozen=True, slots=True)
class FuzzResult:
    pvalues: list[float]
    violations: int
    herald_errors: int

    @property
    def bonferroni(self) -> float:
        return min(1.0, min(self.pvalues) * len(self.pvalues))


Factory = Callable[..., Sampler]  # (circuit, herald_flip, *, pauli_free) -> sampler
LAYOUTS = [(1, 8192), (7, 1200), (9, 1000), (1000, 8)]  # (n_patterns, m)


def fuzz(
    seed: int, circuits: int, factory: Factory, pauli_free: bool, scale: int = 1
) -> FuzzResult:
    rng = np.random.default_rng(seed)
    pvalues: list[float] = []
    violations = herald_errors = 0
    for c in range(circuits):
        circuit = random_circuit(rng)
        sampler = factory(circuit, 0.0, pauli_free=pauli_free)
        reference = without_pauli_noise(circuit) if pauli_free else circuit
        n, m = LAYOUTS[c % len(LAYOUTS)]
        pool = min(n, 5)
        density = rng.choice([0.2, 0.5, 0.9, 1.0], size=(pool, 1))
        distinct = rng.random((pool, sampler.num_loss)) < density
        which = rng.permutation(np.arange(n) % pool)
        oracle = [naive_regen(reference, row) for row in distinct]
        probs = [exact_joint(regen) for regen, _ in oracle]
        counts = [np.zeros(len(p), dtype=np.int64) for p in probs]
        for _ in range(scale):
            batch = sampler.sample(n, m, int(rng.integers(2**63)), forced=distinct[which])
            bits = np.concatenate([batch.det_bool(), batch.obs_bool()], axis=1).astype(np.int64)
            codes = bits @ (1 << np.arange(bits.shape[1], dtype=np.int64))
            pattern_of_shot = which[batch.pattern_index()]
            heralds = batch.herald_bool()
            for u in range(pool):
                shots = pattern_of_shot == u
                counts[u] += np.bincount(codes[shots], minlength=len(probs[u]))
                herald_errors += int((heralds[shots] != oracle[u][1]).sum())
        for u in range(pool):
            p, v = chi2_pvalue(counts[u], probs[u])
            pvalues.append(p)
            violations += v
    return FuzzResult(pvalues, violations, herald_errors)


class EagerMigration(LossSampler):
    """Replaces the simulator before nearly every step."""

    record_bytes = 0
    min_record_rows = 0


class LostFrames(EagerMigration):
    """Negative control: the new simulator does not receive the Pauli frames."""

    def _migrate(self, run: _Run) -> None:
        self._harvest(run)
        run.generation += 1
        run.sim = self._simulator(run.sim.batch_size, run.seed + run.generation)


class NoUndo(LossSampler):
    """Negative control: dropped gates still act."""

    def _gate2(self, run: _Run, step: _Gate2) -> None:
        run.sim.do(step.circuit)


def assert_exact(result: FuzzResult) -> None:
    assert result.violations == 0 and result.herald_errors == 0, result
    assert result.bonferroni > 1e-4, result


@pytest.mark.parametrize(
    ("factory", "pauli_free"),
    [(LossSampler, False), (EagerMigration, False), (EagerMigration, True)],
    ids=["default", "migrating", "migrating-pauli-free"],
)
def test_sampler_matches_exact_joint_distribution(factory: Factory, pauli_free: bool) -> None:
    assert_exact(fuzz(seed=1, circuits=12, factory=factory, pauli_free=pauli_free))


@pytest.mark.parametrize("bug", [LostFrames, NoUndo], ids=lambda b: b.__name__)
def test_fuzz_detects_injected_bug(bug: Factory) -> None:
    result = fuzz(seed=2, circuits=12, factory=bug, pauli_free=False)
    assert result.violations > 0 or result.bonferroni < 1e-12, result


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("pauli_free", [False, True])
def test_sampler_matches_exact_joint_distribution_full(seed: int, pauli_free: bool) -> None:
    factory = EagerMigration if seed % 2 else LossSampler
    assert_exact(
        fuzz(seed=100 + seed, circuits=40, factory=factory, pauli_free=pauli_free, scale=3)
    )


@pytest.mark.parametrize("seed", range(4))
def test_regen_matches_naive_semantics(seed: int) -> None:
    """circuit_from_loss_events and the loss tables give the naive circuit's exact distribution."""
    rng = np.random.default_rng(1000 + seed)
    for _ in range(25):
        circuit = random_circuit(rng)
        model = LossModel.from_circuit(circuit)
        for density in (0.2, 0.6, 1.0):
            pattern = rng.random(model.num_loss) < density
            naive, heralds = naive_regen(circuit, pattern)
            events = np.flatnonzero(pattern)
            ours = circuit_from_loss_events(model, events)
            tv = np.abs(exact_joint(naive) - exact_joint(ours)).sum() / 2
            assert tv < 1e-9, (str(circuit), events.tolist())
            want = np.flatnonzero(heralds)
            np.testing.assert_array_equal(np.unique(model.loss_to_measurement.take(events)), want)
