"""LossSampler end to end against the stored ReferenceSampler shots (regression fixtures ``shots/``).

The stored shots have m = 2 replicas per loss pattern; a fresh LossSampler batch (twice as many
patterns, same m) is compared family by family with cluster-robust two-sample z. Both batches are
replica-major and regrouped to [pattern, replica, ...], so each pattern's replica mean is one
observation and the shared loss of the replicas is accounted for. Scalar families need |z| < 4;
vector families need Bonferroni p > 1e-3, plus chi^2 p > 1e-3 (single rates) or 0.6 < <z^2> < 1.5
(strongly overlapping pairwise families). Circuits are rebuilt from the stored spec and noise.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.stats import chi2
from test_sampler_stats import Sampler

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.loader import build_section
from atomloss.loss import LossModel, LossSampler, ReferenceSampler, ShotBatch
from atomloss.loss.model import flat_instructions

GOLDEN = Path(__file__).parents[1] / "fixtures" / "golden"
SHOT_CASES = sorted(p.stem for p in (GOLDEN / "shots").glob("*.json"))
CHUNK = 512  # columns per block when building per-pattern sums


@dataclass(frozen=True, slots=True)
class Shots:
    """bool arrays [n_patterns, m, K] of one sample, plus the loss count of each pattern."""

    det: np.ndarray
    obs: np.ndarray
    herald: np.ndarray
    loss_count: np.ndarray  # [n_patterns]

    @property
    def n(self) -> int:
        return self.det.shape[0]


@functools.cache
def fixture_circuit(name: str) -> tuple[stim.Circuit, float]:
    """The full-precision circuit of a fixture case and its herald flip probability."""
    index = {e["name"]: e for e in json.loads((GOLDEN / "circuits" / "index.json").read_text())}
    entry = index[name]
    noise = NoiseRates(**entry["noise"])
    spec = build_section(CircuitSpec, entry["spec"], ("spec",))
    return build_circuit(spec, int(entry["d"]), noise).circuit, noise.herald_flip


def grouped(batch: ShotBatch) -> Shots:
    """A replica-major batch regrouped as [pattern, replica, ...]."""
    n, m = batch.n_patterns, batch.m

    def regroup(x: np.ndarray) -> np.ndarray:  # [m * n, K] -> [n, m, K]
        return x.reshape(m, n, -1).transpose(1, 0, 2)

    assert batch.loss_patterns is not None
    patterns = np.unpackbits(batch.loss_patterns, axis=1, count=n, bitorder="little")
    return Shots(
        det=regroup(batch.det_bool()),
        obs=regroup(batch.obs_bool()),
        herald=regroup(batch.herald_bool()),
        loss_count=patterns.sum(0),
    )


def stored_shots(name: str) -> Shots:
    with np.load(GOLDEN / "shots" / f"{name}.npz") as data:
        batch = ShotBatch(
            det=data["det"],
            obs=data["obs"],
            herald=data["herald"],
            n_patterns=int(data["n_patterns"]),
            m=int(data["m"]),
            loss_patterns=data["loss_patterns"],
        )
    return grouped(batch)


def cluster_stats(columns: Callable[[Shots, slice], np.ndarray], shots: Shots, k: int):
    """Mean and variance of the mean of K per-shot features, clustered by pattern."""
    mean = np.empty(k)
    var = np.empty(k)
    for lo in range(0, k, CHUNK):
        block = slice(lo, min(k, lo + CHUNK))
        y = columns(shots, block).sum(axis=1, dtype=np.int32) / shots.det.shape[1]
        mean[block] = y.mean(0)
        var[block] = y.var(0, ddof=1) / shots.n
    return mean, var


def two_sample_z(columns: Callable[[Shots, slice], np.ndarray], a: Shots, b: Shots, k: int):
    ma, va = cluster_stats(columns, a, k)
    mb, vb = cluster_stats(columns, b, k)
    ok = (va + vb) > 0
    return (ma[ok] - mb[ok]) / np.sqrt(va[ok] + vb[ok])


def bonferroni(z: np.ndarray) -> float:
    return min(1.0, len(z) * math.erfc(np.abs(z).max() / math.sqrt(2))) if len(z) else 1.0


@dataclass(frozen=True, slots=True)
class Family:
    name: str
    columns: Callable[[Shots, slice], np.ndarray]
    size: int
    kind: str  # "scalar", "rates" or "pairs"


def families(circuit: stim.Circuit, max_pairs: int, seed: int) -> Iterator[Family]:
    d, o, nm = circuit.num_detectors, circuit.num_observables, circuit.num_measurements
    yield Family("detector rates", lambda s, c: s.det[:, :, c], d, "rates")
    yield Family("observable rates", lambda s, c: s.obs[:, :, c], o, "scalar")
    yield Family("herald rates", lambda s, c: s.herald[:, :, c], nm, "rates")
    yield Family("herald count", lambda s, c: s.herald.sum(2, keepdims=True), 1, "scalar")
    yield Family("detector count", lambda s, c: s.det.sum(2, keepdims=True), 1, "scalar")
    i, j = np.triu_indices(d, 1)
    if len(i) > max_pairs:
        pick = np.random.default_rng(seed).choice(len(i), max_pairs, replace=False)
        i, j = i[pick], j[pick]
    yield Family(
        "detector-pair XOR", lambda s, c: s.det[:, :, i[c]] ^ s.det[:, :, j[c]], len(i), "pairs"
    )
    # Herald of measurement k jointly with a detector reading k.
    meas_ids, det_ids = _detector_measurements(circuit)
    yield Family(
        "herald & detector",
        lambda s, c: s.herald[:, :, meas_ids[c]] & s.det[:, :, det_ids[c]],
        len(meas_ids),
        "pairs",
    )


def _detector_measurements(circuit: stim.Circuit) -> tuple[np.ndarray, np.ndarray]:
    """(measurement id, detector id) for every record target of every detector."""
    meas, dets = [], []
    num_meas = num_det = 0
    for op in flat_instructions(circuit.flattened()):
        if op.name in ("M", "MX", "MR"):
            num_meas += len(op.targets_copy())
        elif op.name == "DETECTOR":
            for t in op.targets_copy():
                meas.append(num_meas + t.value)
                dets.append(num_det)
            num_det += 1
    return np.asarray(meas, dtype=np.int64), np.asarray(dets, dtype=np.int64)


def compare(circuit: stim.Circuit, a: Shots, b: Shots, max_pairs: int) -> dict[str, tuple]:
    """Run every family; return name -> (n, max|z|, <z^2>, chi^2 p, Bonferroni p)."""
    report: dict[str, tuple] = {}
    for fam in families(circuit, max_pairs, seed=0):
        z = two_sample_z(fam.columns, a, b, fam.size)
        p_chi2 = float(chi2.sf(np.sum(z**2), len(z))) if len(z) else 1.0
        report[fam.name] = (
            len(z),
            float(np.abs(z).max(initial=0)),
            float(np.mean(z**2)),
            p_chi2,
            bonferroni(z),
        )
        if fam.kind == "scalar":
            assert np.abs(z).max(initial=0) < 4, (fam.name, report[fam.name])
        else:
            assert bonferroni(z) > 1e-3, (fam.name, report[fam.name])
            if fam.kind == "rates":
                assert p_chi2 > 1e-3, (fam.name, report[fam.name])
            elif len(z) >= 500:
                assert 0.6 < np.mean(z**2) < 1.5, (fam.name, report[fam.name])
    # Loss count per pattern: both samples against each other and against the exact mean.
    model = LossModel.from_circuit(circuit)
    mean, var = model.loss_prob.sum(), (model.loss_prob * (1 - model.loss_prob)).sum()
    for s in (a, b):
        assert abs(s.loss_count.mean() - mean) / math.sqrt(var / s.n) < 4
    za = (a.loss_count.mean() - b.loss_count.mean()) / math.sqrt(var / a.n + var / b.n)
    report["loss count"] = (1, abs(za), za**2, 1.0, 1.0)
    assert abs(za) < 4
    return report


def run_case(
    name: str,
    factor: int,
    max_pairs: int,
    seed: int,
    factory: Callable[[stim.Circuit, float], Sampler] = LossSampler,
) -> dict[str, tuple]:
    stored = stored_shots(name)
    circuit, herald_flip = fixture_circuit(name)
    m = stored.det.shape[1]
    batch = factory(circuit, herald_flip).sample(factor * stored.n, m, seed, return_patterns=True)
    return compare(circuit, stored, grouped(batch), max_pairs)


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


def test_end_to_end_vs_reference_fast() -> None:
    run_case("midswap_mem_alt_d3_prod", 2, max_pairs=500, seed=2024)


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.parametrize("name", SHOT_CASES)
def test_end_to_end_vs_reference(name: str) -> None:
    run_case(name, 2, max_pairs=5000, seed=2025)


@pytest.mark.statistical
@pytest.mark.slow
def test_fresh_reference_sample_vs_stored() -> None:
    """A ReferenceSampler batch with another seed passes the same criteria (a check of the
    statistics themselves)."""
    name = "midswap_mem_alt_d3_prod"
    stored = stored_shots(name)
    circuit, herald_flip = fixture_circuit(name)
    batch = ReferenceSampler(circuit, herald_flip).sample(4000, 2, 7, return_patterns=True)
    compare(circuit, stored, grouped(batch), max_pairs=1000)
