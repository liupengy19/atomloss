"""LossSampler statistics against exact oracles.

Fixed loss patterns: every detector / observable rate and every pairwise XOR rate is compared with
its exact value from the DEM of the regenerated circuit (``circuit_from_loss_events`` +
``gauge_tolerant_dem``): P(c) = (1 - prod(1 - 2 p_e)) / 2 over the mechanisms flipping c, with any
error(0.5) mechanism making it exactly 1/2. Negative controls inject eight sampler bugs and
require the checker to see them. Random patterns: loss counts and herald rates against their
exact means. Unmarked tests are the fast default versions; ``statistical`` ones are heavier.
"""

from __future__ import annotations

import dataclasses
import gzip
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pytest
import stim
from scipy.stats import chi2

from atomloss.loss import (
    LossModel,
    LossSampler,
    ReferenceSampler,
    ShotBatch,
    circuit_from_loss_events,
    gauge_tolerant_dem,
)
from atomloss.loss.sampler import _Gate2, _Measure, _Run, _Shuttle, controlled_paulis

GOLDEN = Path(__file__).parents[1] / "fixtures" / "golden"
LOSS_ARG = re.compile(r"I_ERROR\[loss\]\(([^)]*)\)")


def golden(name: str) -> stim.Circuit:
    path = GOLDEN / "circuits" / f"{name}.stim.gz"
    if not path.is_file():
        pytest.skip("golden fixtures missing; run tools/make_fixtures.py")
    return stim.Circuit(gzip.decompress(path.read_bytes()).decode())


def physical_swap_variant(circuit: stim.Circuit) -> stim.Circuit:
    """Shuttling swaps turned into droppable physical swaps (exercises the SWAP undo path)."""
    return stim.Circuit(str(circuit).replace("SWAP[SHUTTLING_SWAP]", "SWAP"))


def scale_loss(circuit: stim.Circuit, factor: float) -> stim.Circuit:
    """Multiply every loss probability by ``factor`` (capped at 0.5)."""
    return stim.Circuit(
        LOSS_ARG.sub(lambda m: f"I_ERROR[loss]({min(0.5, factor * float(m[1]))!r})", str(circuit))
    )


# --------------------------------------------------------------------------------------------
# Exact oracle and scores
# --------------------------------------------------------------------------------------------


def dem_columns(circuit: stim.Circuit) -> dict[int, int]:
    """gauge_tolerant_dem detector id -> sampler column (converted observables are skipped)."""
    out: dict[int, int] = {}
    dem_id = column = 0
    for op in circuit.flattened():
        if op.name == "OBSERVABLE_INCLUDE":
            dem_id += 1
        elif op.name == "DETECTOR":
            out[dem_id] = column
            dem_id += 1
            column += 1
    return out


def exact_rates(
    dem: stim.DetectorErrorModel, columns: dict[int, int], num_det: int, num_obs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact P(c) [n] and P(c_i xor c_j) [n, n] over detector + observable columns."""
    ncol = num_det + num_obs
    rows: list[list[int]] = []
    logs: list[float] = []
    gauge: list[list[int]] = []
    for inst in dem.flattened():
        if not isinstance(inst, stim.DemInstruction) or inst.type != "error":
            continue
        (p,) = inst.args_copy()
        parity: dict[int, int] = {}
        for t in inst.targets_copy():
            if not isinstance(t, stim.DemTarget) or t.is_separator():
                continue
            col = columns[t.val] if t.is_relative_detector_id() else num_det + t.val
            parity[col] = parity.get(col, 0) ^ 1
        hit = [c for c, v in parity.items() if v]
        if not hit or p == 0:
            continue
        assert p <= 0.5
        if abs(p - 0.5) < 1e-12:
            gauge.append(hit)
        else:
            rows.append(hit)
            logs.append(math.log1p(-2 * p))
    h = np.zeros((len(rows), ncol))
    g = np.zeros((len(gauge), ncol))
    for i, hit in enumerate(rows):
        h[i, hit] = 1
    for i, hit in enumerate(gauge):
        g[i, hit] = 1
    w = np.asarray(logs)
    s1 = h.T @ w
    sx = s1[:, None] + s1[None, :] - 2 * ((h * w[:, None]).T @ h)
    g1 = g.sum(0)
    gx = g1[:, None] + g1[None, :] - 2 * (g.T @ g)
    p1 = np.where(g1 > 0, 0.5, -np.expm1(s1) / 2)
    px = np.where(gx > 0.5, 0.5, -np.expm1(sx) / 2)
    return p1, px


@dataclass(frozen=True, slots=True)
class Score:
    tests: int
    max_abs_z: float
    mean_z2: float
    violations: int  # samples that contradict an exactly deterministic rate
    herald_errors: int = 0  # wrong herald bits (exact with herald_flip = 0)

    @property
    def bonferroni_p(self) -> float:
        return min(1.0, self.tests * math.erfc(self.max_abs_z / math.sqrt(2)))


def score(x: np.ndarray, p1: np.ndarray, px: np.ndarray) -> Score:
    """z-scores of all single and pairwise-XOR rates of bool [S, n] samples against exact p."""
    shots = len(x)
    xf = x.astype(np.float32)
    n1 = xf.sum(0).astype(np.float64)
    n12 = (xf.T @ xf).astype(np.float64)
    upper = np.triu_indices(len(p1), 1)
    observed = np.concatenate([n1, (n1[:, None] + n1[None, :] - 2 * n12)[upper]]) / shots
    exact = np.concatenate([p1, px[upper]])
    zero, one = exact < 1e-15, exact > 1 - 1e-15
    violations = int(((observed > 0) & zero).sum() + ((observed < 1) & one).sum())
    ok = ~zero & ~one
    z = (observed[ok] - exact[ok]) / np.sqrt(exact[ok] * (1 - exact[ok]) / shots)
    return Score(
        len(z), float(np.abs(z).max(initial=0)), float(np.mean(z**2)) if len(z) else 1, violations
    )


def pick_patterns(model: LossModel, count: int, factor: float, seed: int) -> list[np.ndarray]:
    """``count`` non-empty Bernoulli patterns at ``factor`` x the circuit's loss rates."""
    rng = np.random.default_rng(seed)
    prob = np.minimum(factor * model.loss_prob, 0.5)
    out: list[np.ndarray] = []
    while len(out) < count:
        pattern = rng.random(model.num_loss) < prob
        if pattern.any() or model.num_loss == 0:
            out.append(pattern)
    return out


class Sampler(Protocol):
    """What the checks need of a loss sampler (LossSampler, ReferenceSampler, the frame samplers
    of atomloss.loss.frames)."""

    num_loss: int

    def sample(
        self,
        n_patterns: int,
        m: int,
        seed: int,
        *,
        forced: np.ndarray | None = None,
        return_patterns: bool = False,
    ) -> ShotBatch: ...


SamplerFactory = Callable[[stim.Circuit, float], Sampler]


def fixed_pattern_scores(
    circuit: stim.Circuit,
    patterns: list[np.ndarray],
    shots: int,
    seed: int,
    factory: SamplerFactory = LossSampler,
) -> list[Score]:
    """Sample each pattern ``shots`` times (8 patterns x shots/8 replicas) and score it."""
    model = LossModel.from_circuit(circuit)
    sampler = factory(circuit, 0.0)
    num_det, num_obs = circuit.num_detectors, circuit.num_observables
    columns = dem_columns(circuit)
    m2l = model.loss_to_measurement
    out = []
    for k, pattern in enumerate(patterns):
        events = np.flatnonzero(pattern)
        dem = gauge_tolerant_dem(circuit_from_loss_events(model, events))
        p1, px = exact_rates(dem, columns, num_det, num_obs)
        batch = sampler.sample(8, shots // 8, seed + k, forced=np.repeat(pattern[None], 8, axis=0))
        x = np.concatenate([batch.det_bool(), batch.obs_bool()], axis=1)
        want = np.zeros(model.num_measurements, dtype=np.bool_)
        want[m2l.take(events)] = True
        herald_errors = int((batch.herald_bool() != want).sum())
        out.append(dataclasses.replace(score(x, p1, px), herald_errors=herald_errors))
    return out


def assert_consistent(scores: list[Score]) -> None:
    assert sum(s.violations + s.herald_errors for s in scores) == 0, scores
    assert min(s.bonferroni_p for s in scores) > 1e-4, scores
    for s in scores:
        if s.tests >= 500:
            assert 0.6 < s.mean_z2 < 1.5, s


# --------------------------------------------------------------------------------------------
# Fixed patterns vs exact DEM
# --------------------------------------------------------------------------------------------

FAST_CASES = [  # (circuit, loss factor of the patterns, number of patterns)
    ("midswap_mem_alt_d3_prod", 1.0, 2),
    ("midswap_mem_alt_d3_prod", 10.0, 2),
    ("swap_mem_alt_d3_mix", 10.0, 1),
    ("meteorswap_mem_fixed_d3_mix", 10.0, 1),
    ("midswap_cnot_alt_d3_mix", 10.0, 1),
    ("rotated_tele_fixed_d3_mix", 10.0, 1),
    ("toric_midswap_mem_alt_d4_mix", 10.0, 1),
    ("midswap_mem_alt_d3_pure_loss", 10.0, 1),
    ("physical_swap:midswap_mem_alt_d3_mix", 10.0, 1),
]
SLOW_CASES = [
    *(
        (name, factor, 6)
        for name in ("midswap_mem_alt_d3_prod", "swap_mem_alt_d3_prod")
        for factor in (1.0, 10.0)
    ),
    ("meteor_mem_fixed_d3_prod", 10.0, 6),
    ("meteorswap_mem_fixed_d3_mix", 10.0, 6),
    ("rotated_mem_fixed_d3_mix_combo", 10.0, 6),
    ("midswap_mem_alt_d3_mix_x_error", 10.0, 6),
    ("midswap_cnot_alt_d3_prod", 4.0, 6),
    ("rotated_tele_fixed_d3_mix", 10.0, 6),
    ("toric_midswap_mem_alt_d4_prod", 4.0, 6),
    ("midswap_mem_alt_d3_pure_loss", 10.0, 6),
    ("physical_swap:midswap_mem_alt_d3_mix", 10.0, 6),
    ("midswap_mem_alt_d5_prod", 1.0, 4),
    ("midswap_mem_alt_d5_mix", 10.0, 4),
    ("meteorswap_mem_fixed_d5_mix", 10.0, 2),
    ("rotated_cnot_alt_d5_mix", 10.0, 2),
]


def case_circuit(name: str) -> stim.Circuit:
    if name.startswith("physical_swap:"):
        return physical_swap_variant(golden(name.split(":", 1)[1]))
    return golden(name)


@pytest.mark.parametrize(("name", "factor", "count"), FAST_CASES)
def test_fixed_patterns_vs_exact_dem(name: str, factor: float, count: int) -> None:
    circuit = case_circuit(name)
    patterns = pick_patterns(LossModel.from_circuit(circuit), count, factor, seed=17)
    assert_consistent(fixed_pattern_scores(circuit, patterns, 1 << 15, seed=100))


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.parametrize(("name", "factor", "count"), SLOW_CASES)
def test_fixed_patterns_vs_exact_dem_full(name: str, factor: float, count: int) -> None:
    circuit = case_circuit(name)
    patterns = pick_patterns(LossModel.from_circuit(circuit), count, factor, seed=23)
    assert_consistent(fixed_pattern_scores(circuit, patterns, 1 << 16, seed=200))


def test_zero_loss_circuit_matches_stim() -> None:
    circuit = golden("midswap_mem_alt_d3_no_loss")
    model = LossModel.from_circuit(circuit)
    assert model.num_loss == 0
    assert_consistent(fixed_pattern_scores(circuit, [np.zeros(0, np.bool_)], 1 << 15, seed=5))
    # Same rates as stim's own detector sampler (two-sample z per detector).
    shots = 1 << 15
    ours = LossSampler(circuit, 0.0).sample(shots, 1, 6).det_bool().mean(0)
    theirs = np.asarray(circuit.compile_detector_sampler(seed=6).sample(shots)).mean(0)
    pooled = (ours + theirs) / 2
    z = (ours - theirs) / np.sqrt(np.maximum(pooled * (1 - pooled), 1e-12) * 2 / shots)
    assert np.abs(z).max() < 5


def test_reference_sampler_vs_exact_dem() -> None:
    circuit = golden("midswap_mem_alt_d3_prod")
    patterns = pick_patterns(LossModel.from_circuit(circuit), 2, 10.0, seed=3)
    assert_consistent(fixed_pattern_scores(circuit, patterns, 1 << 14, 7, ReferenceSampler))


# --------------------------------------------------------------------------------------------
# Negative controls: the checker must see each injected bug
# --------------------------------------------------------------------------------------------


class NoUndo(LossSampler):
    def _gate2(self, run: _Run, step: _Gate2) -> None:
        run.sim.do(step.circuit)


class SwapRoles(LossSampler):
    def _gate2(self, run: _Run, step: _Gate2) -> None:
        run.sim.do(step.circuit)
        dropped = self._dropped(run, step)
        if dropped.any():
            run.sim.to_numpy(bit_packed=True, output_xs=run.xs, output_zs=run.zs)
            run.sim.append_measurement_flips(
                np.concatenate([run.xs[step.b] & dropped, run.zs[step.a] & dropped])
            )
            ops = [("X", int(q)) for q in step.a] + [("Z", int(q)) for q in step.b]
            run.sim.do(controlled_paulis(ops))


class ControlOnly(LossSampler):
    def _dropped(self, run: _Run, step: _Gate2) -> np.ndarray:
        return run.lost[step.a].copy()


class NoMeasurementRandomization(LossSampler):
    def _measure(self, run: _Run, step: _Measure) -> None:
        n = len(step.qubits)
        run.herald[step.first : step.first + n] = run.lost[step.qubits]
        self._read_out(run, step)
        run.lost[step.qubits] = 0


class XOnlyRandomization(LossSampler):
    def _measure(self, run: _Run, step: _Measure) -> None:
        saved = run.lost[step.qubits].copy()
        run.lost[step.qubits] = 0
        n = len(step.qubits)
        if saved.any():
            rows = run.sim.generate_bernoulli_samples(saved.size * 8, p=0.5, bit_packed=True)
            rows = rows.reshape(saved.shape) & saved
            run.sim.append_measurement_flips(rows)
            run.sim.do(controlled_paulis([("X", int(q)) for q in step.qubits]))
        run.herald[step.first : step.first + n] = saved
        self._read_out(run, step)


class NoImplicitRefill(LossSampler):
    def _measure(self, run: _Run, step: _Measure) -> None:
        saved = run.lost[step.qubits].copy()
        super()._measure(run, step)
        run.lost[step.qubits] = saved


class NoShuttleState(LossSampler):
    def _shuttle(self, run: _Run, step: _Shuttle) -> None:
        pass


class NoStabilizerRandomization(LossSampler):
    def _simulator(self, batch_size: int, seed: int) -> stim.FlipSimulator:
        return stim.FlipSimulator(
            batch_size=batch_size,
            num_qubits=self.num_qubits,
            seed=seed,
            disable_stabilizer_randomization=True,
        )


BUGS = [
    NoUndo,
    SwapRoles,
    ControlOnly,
    NoMeasurementRandomization,
    XOnlyRandomization,
    NoImplicitRefill,
    NoShuttleState,
    NoStabilizerRandomization,
]


@pytest.mark.parametrize("bug", BUGS, ids=lambda b: b.__name__)
def test_checker_detects_injected_bug(bug: type[LossSampler]) -> None:
    circuit = golden("midswap_mem_alt_d3_prod")
    patterns = pick_patterns(LossModel.from_circuit(circuit), 2, 10.0, seed=17)
    scores = fixed_pattern_scores(circuit, patterns, 1 << 14, seed=300, factory=bug)
    assert max(s.max_abs_z for s in scores) > 20, scores


# --------------------------------------------------------------------------------------------
# Random patterns: exact means
# --------------------------------------------------------------------------------------------


def z_family(observed: np.ndarray, exact: np.ndarray, n: int) -> np.ndarray:
    ok = (exact > 0) & (exact < 1)
    return (observed[ok] - exact[ok]) / np.sqrt(exact[ok] * (1 - exact[ok]) / n)


def bonferroni(z: np.ndarray) -> float:
    return min(1.0, len(z) * math.erfc(np.abs(z).max() / math.sqrt(2))) if len(z) else 1.0


def check_exact_means(
    circuit: stim.Circuit,
    herald_flip: float,
    n: int,
    m: int,
    seed: int,
    factory: SamplerFactory = LossSampler,
) -> None:
    model = LossModel.from_circuit(circuit)
    batch: ShotBatch = factory(circuit, herald_flip).sample(n, m, seed, return_patterns=True)
    assert batch.loss_patterns is not None
    patterns = np.unpackbits(batch.loss_patterns, axis=1, count=n, bitorder="little").T
    p = model.loss_prob
    # Per-event frequencies, loss count mean and variance.
    z_events = z_family(patterns.mean(0), p, n)
    assert bonferroni(z_events) > 1e-3
    counts = patterns.sum(1).astype(np.float64)
    mean, var = p.sum(), (p * (1 - p)).sum()
    assert abs(counts.mean() - mean) / math.sqrt(var / n) < 4
    m4 = np.mean((counts - counts.mean()) ** 4)
    assert abs(counts.var(ddof=1) - var) / math.sqrt((m4 - var**2) / n) < 4
    # Herald rates q_k (1 - r) + (1 - q_k) r per measurement; the m replicas of a pattern share
    # its losses, so the variance of a pattern's replica mean is (1-2r)^2 q(1-q) + r(1-r)/m.
    q = np.zeros(model.num_measurements)
    m2l = model.measurement_to_loss
    for k in range(model.num_measurements):
        q[k] = -np.expm1(np.log1p(-p[m2l.row(k)]).sum())
    r = herald_flip
    rate = q * (1 - r) + (1 - q) * r
    var_rate = ((1 - 2 * r) ** 2 * q * (1 - q) + r * (1 - r) / m) / n
    herald = batch.herald_bool()
    ok = var_rate > 0
    z_herald = (herald.mean(0)[ok] - rate[ok]) / np.sqrt(var_rate[ok])
    assert bonferroni(z_herald) > 1e-3
    assert chi2.sf(np.sum(z_herald**2), len(z_herald)) > 1e-3
    per_pattern = herald.sum(1).reshape(m, n).mean(0)
    assert abs(per_pattern.mean() - rate.sum()) / math.sqrt(per_pattern.var() / n) < 4


def test_exact_means() -> None:
    circuit = scale_loss(golden("midswap_mem_alt_d3_prod"), 4.0)
    check_exact_means(circuit, 0.02, 1 << 16, 1, seed=41)
    check_exact_means(circuit, 0.0, 1 << 14, 2, seed=42)


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.parametrize(
    "name", ["midswap_mem_alt_d5_prod", "toric_midswap_mem_alt_d4_prod", "midswap_cnot_alt_d3_prod"]
)
def test_exact_means_full(name: str) -> None:
    check_exact_means(scale_loss(golden(name), 4.0), 0.01, 1 << 17, 1, seed=43)
