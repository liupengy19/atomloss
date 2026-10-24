"""The frame samplers (``atomloss.loss.frames``) against exact oracles and the reference shots.

The ``LossSampler`` checks run unchanged on ``MaskedFrameSampler`` and ``PortSampler``: fixed loss
patterns against the exact single and pairwise rates of the regenerated circuits' DEMs
(``test_sampler_stats``; here also with the depolarizing channels as non-uniform Pauli channels),
the exact joint distribution of random small CSS circuits with an independent oracle
(``test_sampler_fuzz``), random-pattern loss counts and herald rates against their exact means,
and the stored ``ReferenceSampler`` shots (``test_sampler_reference``). Random circuits with H /
S / CZ-type gates are compared with the exact joint distribution of their regenerated circuits.
Negative controls break the masks, the port gauge bits and the forward substitution, and the
checker must see each. Every test here is ``statistical``.
"""

from __future__ import annotations

import dataclasses
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import stim
from test_sampler_fuzz import (
    FuzzResult,
    assert_exact,
    chi2_pvalue,
    exact_joint,
    fuzz,
    random_circuit,
)
from test_sampler_reference import run_case
from test_sampler_stats import (
    assert_consistent,
    case_circuit,
    check_exact_means,
    fixed_pattern_scores,
    golden,
    pick_patterns,
    scale_loss,
)

from atomloss.loss import LossModel, circuit_from_loss_events
from atomloss.loss.frames import MaskedFrameSampler, PortSampler
from atomloss.loss.frames.ports import PortModel
from atomloss.loss.model import Csr

pytestmark = pytest.mark.statistical

SAMPLERS = [MaskedFrameSampler, PortSampler]
type Factory = type[MaskedFrameSampler] | type[PortSampler]


def by_name(cls: type) -> str:
    return cls.__name__


DEPOLARIZE = re.compile(r"DEPOLARIZE([12])\(([^)]*)\)")
CHANNEL_WEIGHTS = {"1": [0.6, 0.1, 0.3], "2": (np.arange(1, 16) / 120).tolist()}


def pauli_channel_variant(circuit: stim.Circuit) -> stim.Circuit:
    """Every DEPOLARIZE1 / 2 as a non-uniform PAULI_CHANNEL_1 / 2 of the same total. The DEM
    oracle treats such channels' components as independent, which is exact only to second order:
    keep the probabilities small."""

    def channel(m: re.Match[str]) -> str:
        args = ", ".join(repr(float(m[2]) * w) for w in CHANNEL_WEIGHTS[m[1]])
        return f"PAULI_CHANNEL_{m[1]}({args})"

    return stim.Circuit(DEPOLARIZE.sub(channel, str(circuit)))


def frames_case(name: str) -> stim.Circuit:
    if name.startswith("pauli_channel:"):
        return pauli_channel_variant(golden(name.split(":", 1)[1]))
    return case_circuit(name)


CASES = [  # (circuit, loss factor of the patterns, number of patterns)
    ("midswap_mem_alt_d3_prod", 1.0, 2),
    ("midswap_mem_alt_d3_prod", 10.0, 2),
    ("swap_mem_alt_d3_prod", 10.0, 2),
    ("meteorswap_mem_fixed_d3_mix", 10.0, 1),
    ("midswap_cnot_alt_d3_mix", 10.0, 1),
    ("rotated_tele_fixed_d3_mix", 10.0, 1),
    ("toric_midswap_mem_alt_d4_mix", 10.0, 1),
    ("midswap_mem_alt_d3_mix_rm1", 10.0, 1),
    ("midswap_mem_alt_d3_pure_loss", 10.0, 1),
    ("physical_swap:midswap_mem_alt_d3_mix", 10.0, 2),
    ("midswap_mem_alt_d5_prod", 1.0, 2),
    ("swap_mem_alt_d5_mix", 10.0, 1),
    ("pauli_channel:midswap_mem_alt_d3_mix", 10.0, 2),
]


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize(("name", "factor", "count"), CASES)
def test_fixed_patterns_vs_exact_dem(cls: Factory, name: str, factor: float, count: int) -> None:
    circuit = frames_case(name)
    patterns = pick_patterns(LossModel.from_circuit(circuit), count, factor, seed=31)
    assert_consistent(fixed_pattern_scores(circuit, patterns, 1 << 15, seed=400, factory=cls))


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
@pytest.mark.parametrize("pauli_free", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_exact_joint_distribution(cls: Factory, pauli_free: bool, seed: int) -> None:
    assert_exact(fuzz(seed=500 + seed, circuits=30, factory=cls, pauli_free=pauli_free, scale=2))


def non_css_variant(circuit: stim.Circuit, rng: np.random.Generator) -> stim.Circuit:
    """``circuit`` with about half of its CX gates as CZ and random H / S-type gates inserted
    (some detectors turn random; the oracle is exact either way)."""
    out = stim.Circuit()
    for op in circuit:
        assert isinstance(op, stim.CircuitInstruction)
        name = "CZ" if op.name == "CX" and rng.random() < 0.5 else op.name
        out.append(name, op.targets_copy(), op.gate_args_copy(), tag=op.tag)
        if rng.random() < 0.3:
            qubits = rng.integers(circuit.num_qubits, size=int(rng.integers(1, 3)))
            out.append(str(rng.choice(["H", "S", "S_DAG", "SQRT_Y"])), qubits.tolist())
    return out


def non_css_fuzz(seed: int, circuits: int, factory: Factory, shots: int = 4000) -> FuzzResult:
    """Random non-CSS loss circuits with three forced patterns each against the exact joint
    distribution of ``circuit_from_loss_events`` (the regenerated circuits)."""
    rng = np.random.default_rng(seed)
    pvalues: list[float] = []
    violations = herald_errors = 0
    for _ in range(circuits):
        circuit = non_css_variant(random_circuit(rng), rng)
        model = LossModel.from_circuit(circuit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the non-CSS warning
            sampler = factory(circuit, 0.0)
        density = rng.choice([0.2, 0.5, 1.0], size=(3, 1))
        patterns = rng.random((3, model.num_loss)) < density
        batch = sampler.sample(3, shots, int(rng.integers(2**63)), forced=patterns)
        bits = np.concatenate([batch.det_bool(), batch.obs_bool()], axis=1).astype(np.int64)
        codes = (bits @ (1 << np.arange(bits.shape[1], dtype=np.int64))).reshape(shots, 3)
        heralds = batch.herald_bool().reshape(shots, 3, -1)
        for u, pattern in enumerate(patterns):
            events = np.flatnonzero(pattern)
            probs = exact_joint(circuit_from_loss_events(model, events))
            p, v = chi2_pvalue(np.bincount(codes[:, u], minlength=len(probs)), probs)
            pvalues.append(p)
            violations += v
            want = np.zeros(model.num_measurements, dtype=np.bool_)
            want[model.loss_to_measurement.take(events)] = True
            herald_errors += int((heralds[:, u] != want).sum())
    return FuzzResult(pvalues, violations, herald_errors)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_non_css_joint_distribution(cls: Factory) -> None:
    assert_exact(non_css_fuzz(seed=600, circuits=30, factory=cls))


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_exact_means(cls: Factory) -> None:
    circuit = scale_loss(golden("midswap_mem_alt_d3_prod"), 4.0)
    check_exact_means(circuit, 0.02, 1 << 16, 1, seed=41, factory=cls)
    check_exact_means(circuit, 0.0, 1 << 14, 3, seed=42, factory=cls)


@pytest.mark.parametrize("cls", SAMPLERS, ids=by_name)
def test_end_to_end_vs_reference_shots(cls: Factory, golden_dir: Path) -> None:
    del golden_dir  # skips without the stored shots
    run_case("midswap_mem_alt_d3_prod", 2, max_pairs=1000, seed=2026, factory=cls)


# --------------------------------------------------------------------------------------------
# Negative controls
# --------------------------------------------------------------------------------------------


def _empty_rows(num_rows: int) -> Csr:
    return Csr(indptr=np.zeros(num_rows + 1, dtype=np.int64), indices=np.zeros(0, dtype=np.int32))


class NeverDrops(MaskedFrameSampler):
    """Loss events drop no gate (lost measurements are still randomized and heralded)."""

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        super().__init__(circuit, herald_flip, pauli_free=pauli_free)
        self.program = dataclasses.replace(self.program, loss_slot=_empty_rows(self.num_loss))


class PortBug(PortSampler):
    """A port sampler with one of its sparse maps broken (``broken``)."""

    broken = ""

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        super().__init__(circuit, herald_flip, pauli_free=pauli_free)
        pm = self.port_model
        if self.broken == "port_gauge":  # gauge bits never reach the dropped gates
            pm = dataclasses.replace(pm, port_gauge=_empty_rows(pm.port_gauge.num_rows))
        else:  # corrections of dropped gates do not reach later dropped gates
            keep = np.arange(pm.num_sources) < pm.base_virtual
            to_ports = _without_rows(pm.to_ports, keep)
            pm = dataclasses.replace(pm, to_ports=to_ports)
        self.port_model: PortModel = pm


class NoGaugeAtPorts(PortBug):
    broken = "port_gauge"


class NoForwardSubstitution(PortBug):
    broken = "virtual"


def _without_rows(csr: Csr, keep: np.ndarray) -> Csr:
    """``csr`` with the rows where ``keep`` is False emptied."""
    lengths = np.where(keep, csr.lengths(), 0)
    indptr = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    return Csr(indptr=indptr, indices=csr.take(np.flatnonzero(keep)).astype(np.int32))


@pytest.mark.parametrize("bug", [NeverDrops, NoGaugeAtPorts, NoForwardSubstitution], ids=by_name)
def test_checker_detects_injected_bug(bug: type) -> None:
    circuit = golden("midswap_mem_alt_d3_prod")
    patterns = pick_patterns(LossModel.from_circuit(circuit), 2, 10.0, seed=17)
    scores = fixed_pattern_scores(circuit, patterns, 1 << 14, seed=300, factory=bug)
    assert max(s.max_abs_z for s in scores) > 20, scores
