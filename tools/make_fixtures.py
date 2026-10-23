"""Regenerate the regression fixtures of the golden tests (``tests/fixtures/golden``) with atomloss.

    uv run python tools/make_fixtures.py --out tests/fixtures/golden \
        [--sections circuits,loss,regen,shots,decoders] [--jobs N] [--check]

The fixtures are snapshots of what atomloss computes: circuits and their DEMs, loss tables,
regenerated per-pattern circuits, reference shots, decoder precomputations and decoder outputs.
The ``golden`` tests rebuild everything from the stored inputs and compare, so an unintended
change of behaviour fails them; after an intended change, rerun this tool and review the diff.
The decoders section reads the shots section and needs gurobipy with a license.

Output is deterministic (gzip mtime 0, fixed zip metadata, sorted JSON keys, seeded sampling,
Gurobi with Threads 1): a rerun with the same library versions on the same machine gives identical
bytes. A rerun of a section deletes files of that section it no longer produces. ``--check``
regenerates the requested sections in a temporary copy of ``--out`` and compares the sha256 of
every file (exit status 1 on any difference). The file formats are documented in the README.md
written next to the fixtures (``README_TEMPLATE`` below).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import importlib.metadata
import importlib.util
import io
import itertools
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import tomllib
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
import stim

import atomloss
from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import (
    AverageMLEConfig,
    DecoderConfig,
    EnvelopeMatchingConfig,
    EnvelopeMLEConfig,
    MarginalMatchingConfig,
    NaiveMatchingConfig,
)
from atomloss.config.enums import Basis, Envelope, Experiment, Order, PatternType, Side, Variant
from atomloss.config.schema import PatternSpec
from atomloss.decoders.base import shot_inputs, take_shot_bits
from atomloss.decoders.dem import SparseDEM, logit_weights
from atomloss.decoders.envelope_matching import envelope_edges
from atomloss.decoders.marginal_matching import BaseGraph, marginal_edges
from atomloss.decoders.patterns import MeasurementPatterns
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss import (
    LossModel,
    ReferenceSampler,
    ShotBatch,
    circuit_from_loss_events,
    draw_patterns,
    gauge_tolerant_dem,
)

if TYPE_CHECKING:
    from atomloss.decoders.gurobi import MilpSession, ParityMilp

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "atomloss.fixtures/1"
GENERATOR = "tools/make_fixtures.py"
SECTIONS = ("circuits", "loss", "regen", "shots", "decoders")
LOSS_TABLES = ("loss_to_gate", "gate_to_loss", "loss_to_measurement", "measurement_to_loss")
LIBRARIES = ("numpy", "scipy", "stim", "pymatching", "gurobipy")
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

# The "prod" noise setting: the middle sweep point and the noise multipliers of this config.
PROD_CONFIG = "configs/near_threshold/envelope_mle/mid_swap/p0.5_l0.5.toml"
PROD_P = 0.02402123320025837
PROD_SEED = 50

REGEN_SEED = 7  # numpy default_rng seed of the random regen patterns
REGEN_RANDOM_PATTERNS = 50
REGEN_DENSE_STRIDE = 17  # the "dense" regen pattern loses every 17th loss id

DECODER_SHOTS = 300  # decoder outputs cover the first shots of the stored batch
MIP_GAP = 0.0
TIME_LIMIT = 600.0
THREADS = 1
TIE_TOLERANCE = 1e-6  # obj_flip - obj <= this: both predictions are optimal
ENVELOPE_WEIGHTS = {"default": (0.1, 0.5), "alt": (0.23, 0.61)}  # (w_time, w_space)
GRB_OPTIMAL = 2  # Gurobi status code of a proven optimum


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NoiseSetting:
    multipliers: NoiseRates  # absolute rate = multiplier * p
    p: float


def multipliers(*values: float) -> NoiseRates:
    names = [f.name for f in dataclasses.fields(NoiseRates)]
    return NoiseRates(**dict(zip(names, values, strict=True)))


NOISE: dict[str, NoiseSetting] = {
    "mix": NoiseSetting(multipliers(0.7, 0.3, 1.1, 0.9, 0.4, 0.25, 0.15, 0.2), 0.01),
    "pure_loss": NoiseSetting(multipliers(0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.15, 0.2), 0.01),
    "no_loss": NoiseSetting(multipliers(0.7, 0.3, 1.1, 0.9, 0.4, 0.0, 0.0, 0.2), 0.01),
    "prod": NoiseSetting(multipliers(0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25), PROD_P),
}

ORDERS = {
    "fixed": ((Order.N0,), (Order.Z0,)),
    "alt": ((Order.N0, Order.N3), (Order.Z0, Order.Z3)),
}
BASES = {
    Experiment.MEMORY: (Basis.Z,),
    Experiment.TRANSVERSAL_CNOT: (Basis.Z, Basis.Z),
    Experiment.TELEPORTATION: (Basis.Z, Basis.X, Basis.Z),
}
EXPERIMENT_SLUG = {
    Experiment.MEMORY: "mem",
    Experiment.TRANSVERSAL_CNOT: "cnot",
    Experiment.TELEPORTATION: "tele",
}


@dataclass(frozen=True, slots=True)
class Case:
    """One fixture circuit: a CircuitSpec at distance ``d`` under a named noise setting."""

    name: str
    spec: CircuitSpec
    d: int
    noise: str

    @property
    def setting(self) -> NoiseSetting:
        return NOISE[self.noise]

    def noise_rates(self) -> NoiseRates:
        return NoiseRates.scaled(self.setting.multipliers, self.setting.p)

    def bundle(self) -> CircuitBundle:
        return build_circuit(self.spec, self.d, self.noise_rates())


def _case(
    variant: Variant,
    d: int,
    noise: str = "mix",
    *,
    experiment: Experiment = Experiment.MEMORY,
    orders: str = "fixed",
    rm: int = 3,
    suffix: str = "",
    **ablation: Any,
) -> Case:
    name = f"{variant.name.lower()}_{EXPERIMENT_SLUG[experiment]}_{orders}_d{d}_{noise}"
    if rm != 3:
        name += f"_rm{rm}"
    if suffix:
        name += f"_{suffix}"
    x_order, z_order = ORDERS[orders]
    spec = CircuitSpec(
        variant=variant,
        experiment=experiment,
        bases=BASES[experiment],
        rounds_per_distance=rm,
        x_order=x_order,
        z_order=z_order,
        **ablation,
    )
    return Case(name, spec, d, noise)


ABLATIONS: dict[str, dict[str, Any]] = {
    "no_data_loss": {"loss_on_data": False},
    "no_ancilla_loss": {"loss_on_ancilla": False},
    "excl_up": {"exclude_boundary_loss": frozenset({Side.UP})},
    "excl_down": {"exclude_boundary_loss": frozenset({Side.DOWN})},
    "excl_left": {"exclude_boundary_loss": frozenset({Side.LEFT})},
    "excl_right": {"exclude_boundary_loss": frozenset({Side.RIGHT})},
    "x_error": {"x_error_instead_of_depolarize": True},
    "noiseless_init": {"noiseless_init": True},
    "noiseless_final": {"noiseless_final_round": True},
    "combo": {
        "exclude_boundary_loss": frozenset({Side.UP, Side.LEFT}),
        "loss_on_ancilla": False,
        "noiseless_init": True,
        "noiseless_final_round": True,
    },
}


def _build_cases() -> tuple[Case, ...]:
    v, cnot, tele = Variant, Experiment.TRANSVERSAL_CNOT, Experiment.TELEPORTATION
    cases: list[Case] = []
    add = cases.append
    # Memory matrix, "mix" noise.
    for variant in (v.ROTATED, v.SWAP, v.MIDSWAP):
        for d in (3, 5):
            for orders in ("fixed", "alt"):
                add(_case(variant, d, orders=orders))
    for variant in (v.METEOR, v.METEORSWAP):
        for d in (3, 5):
            add(_case(variant, d))
    for d in (4, 6):
        for orders in ("fixed", "alt"):
            add(_case(v.TORIC_MIDSWAP, d, orders=orders))
    # One round per distance.
    add(_case(v.ROTATED, 3, rm=1))
    add(_case(v.SWAP, 3, orders="alt", rm=1))
    add(_case(v.MIDSWAP, 3, orders="alt", rm=1))
    add(_case(v.METEOR, 3, rm=1))
    add(_case(v.TORIC_MIDSWAP, 4, orders="alt", rm=1))
    # Zero Pauli noise / zero loss.
    for noise in ("pure_loss", "no_loss"):
        add(_case(v.ROTATED, 3, noise))
        add(_case(v.SWAP, 3, noise, orders="alt"))
        add(_case(v.MIDSWAP, 3, noise, orders="alt"))
        add(_case(v.MIDSWAP, 5, noise, orders="alt"))
        add(_case(v.METEOR, 3, noise))
        add(_case(v.METEORSWAP, 3, noise))
        add(_case(v.TORIC_MIDSWAP, 4, noise, orders="alt"))
    # Transversal CNOT [Z, Z], pairs [(0, 1)].
    for variant in (v.ROTATED, v.SWAP, v.MIDSWAP):
        for d in (3, 5):
            for orders in ("fixed", "alt"):
                add(_case(variant, d, experiment=cnot, orders=orders))
    add(_case(v.METEOR, 3, experiment=cnot))
    add(_case(v.METEORSWAP, 3, experiment=cnot))
    for noise in ("pure_loss", "no_loss"):
        add(_case(v.MIDSWAP, 3, noise, experiment=cnot, orders="alt"))
    # Teleportation (3 patches, d cycles).
    for d in (3, 5):
        add(_case(v.ROTATED, d, experiment=tele))
    for noise in ("pure_loss", "no_loss"):
        add(_case(v.ROTATED, 3, noise, experiment=tele))
    # Production noise; the shots and decoders sections use these circuits.
    for d in (3, 5, 7):
        add(_case(v.MIDSWAP, d, "prod", orders="alt"))
    add(_case(v.SWAP, 3, "prod", orders="alt"))
    add(_case(v.METEOR, 3, "prod"))
    add(_case(v.MIDSWAP, 3, "prod", experiment=cnot, orders="alt"))
    add(_case(v.TORIC_MIDSWAP, 4, "prod", orders="alt"))
    # Physics ablations.
    for variant, orders in ((v.MIDSWAP, "alt"), (v.ROTATED, "fixed")):
        for suffix, flags in ABLATIONS.items():
            add(_case(variant, 3, orders=orders, suffix=suffix, **flags))
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise AssertionError("duplicate fixture case names")
    return tuple(cases)


CIRCUIT_CASES: tuple[Case, ...] = _build_cases()
CASES: dict[str, Case] = {c.name: c for c in CIRCUIT_CASES}

LOSS_CASES: tuple[str, ...] = (
    *(c.name for c in CIRCUIT_CASES if c.d <= 5),
    "midswap_mem_alt_d7_prod",
)

REGEN_CASES: tuple[str, ...] = (
    "rotated_mem_fixed_d3_mix",
    "swap_mem_fixed_d3_mix",
    "swap_mem_alt_d3_mix",
    "midswap_mem_fixed_d3_mix",
    "midswap_mem_alt_d3_mix",
    "meteor_mem_fixed_d3_mix",
    "meteorswap_mem_fixed_d3_mix",
    "toric_midswap_mem_alt_d4_mix",
    "midswap_cnot_alt_d3_mix",
    "rotated_tele_fixed_d3_mix",
    "midswap_mem_alt_d3_pure_loss",
    "midswap_mem_alt_d3_mix_combo",
    "midswap_mem_alt_d3_prod",
    "midswap_mem_alt_d5_mix",
)


@dataclass(frozen=True, slots=True)
class ShotsCase:
    circuit: str  # case name; also the shots file stem
    n_patterns: int
    m: int
    seed: int


SHOTS_CASES: tuple[ShotsCase, ...] = (
    ShotsCase("midswap_mem_alt_d3_prod", 10_000, 2, PROD_SEED),
    ShotsCase("swap_mem_alt_d3_prod", 10_000, 2, PROD_SEED),
    ShotsCase("meteor_mem_fixed_d3_prod", 10_000, 2, PROD_SEED),
    ShotsCase("midswap_mem_alt_d5_prod", 2_500, 2, PROD_SEED),
    ShotsCase("midswap_cnot_alt_d3_prod", 5_000, 2, PROD_SEED),
    ShotsCase("toric_midswap_mem_alt_d4_prod", 5_000, 2, PROD_SEED),
)


@dataclass(frozen=True, slots=True)
class Problem:
    """A decoder's view of the unfiltered circuit (``LossProblem.build`` arguments)."""

    detectors: tuple[str, ...]
    observable: str  # "" = the circuit's only observable


@dataclass(frozen=True, slots=True)
class DecoderCase:
    circuit: str  # case name: circuits/, loss/ and shots/ use the same stem
    mle: Problem  # filters of Envelope-MLE and Average-MLE
    matching: Problem  # filters of Naive, Marginal- and Envelope-Matching

    @property
    def d(self) -> int:
        return CASES[self.circuit].d

    def problem(self, name: str) -> Problem:
        return self.mle if name == "mle" else self.matching


MEMORY_MLE = Problem((), "")
MEMORY_MATCHING = Problem(("Z_0",), "")
CNOT_MLE = Problem((), "Z_1")
CNOT_MATCHING = Problem(("Z_1",), "Z_1")

DECODER_CASES: tuple[DecoderCase, ...] = (
    DecoderCase("midswap_mem_alt_d3_prod", MEMORY_MLE, MEMORY_MATCHING),
    DecoderCase("swap_mem_alt_d3_prod", MEMORY_MLE, MEMORY_MATCHING),
    DecoderCase("meteor_mem_fixed_d3_prod", MEMORY_MLE, MEMORY_MATCHING),
    DecoderCase("midswap_mem_alt_d5_prod", MEMORY_MLE, MEMORY_MATCHING),
    DecoderCase("toric_midswap_mem_alt_d4_prod", MEMORY_MLE, MEMORY_MATCHING),
    DecoderCase("midswap_cnot_alt_d3_prod", CNOT_MLE, CNOT_MATCHING),
)
PROBLEMS = ("mle", "matching")
MILP_LABELS = ("envelope_mle_pauli", "envelope_mle_remove_gates", "average_mle")

# Recommended test subsets (number of groups; absent = all groups): d >= 5, and d <= 4.
SUBSET_D5 = {
    "rows_pauli": 200,
    "rows_remove_gates": 100,
    "patterns_pauli": 40,
    "patterns_remove_gates": 40,
    "average_mle_dem": 40,
    "marginal": 40,
    "envelope_pauli": 40,
}
SUBSET_SMALL = {"rows_remove_gates": 300, "patterns_remove_gates": 40, "average_mle_dem": 60}

for _name in (
    *LOSS_CASES,
    *REGEN_CASES,
    *(s.circuit for s in SHOTS_CASES),
    *(c.circuit for c in DECODER_CASES),
):
    if _name not in CASES:
        raise AssertionError(f"unknown fixture case {_name!r}")
if {c.circuit for c in DECODER_CASES} - {s.circuit for s in SHOTS_CASES}:
    raise AssertionError("every decoder case needs a shots case")


def decoder_configs(case: DecoderCase) -> dict[str, tuple[str, DecoderConfig]]:
    """Label -> (problem name, decoder config) of the decoders run on the case's shots."""
    milp: dict[str, Any] = {
        "time_limit": TIME_LIMIT,
        "mip_gap": MIP_GAP,
        "gurobi_params": {"Threads": THREADS},
    }
    mle = {"detectors": case.mle.detectors, "observable": case.mle.observable}
    matching = {"detectors": case.matching.detectors, "observable": case.matching.observable}
    out: dict[str, tuple[str, DecoderConfig]] = {
        "naive_matching": ("matching", NaiveMatchingConfig(**matching)),
        "marginal_matching": ("matching", MarginalMatchingConfig(**matching)),
    }
    for name, weights in ENVELOPE_WEIGHTS.items():
        cfg = EnvelopeMatchingConfig(**matching, weights={case.d: weights})
        out[f"envelope_matching_{name}"] = ("matching", cfg)
    for envelope in Envelope:
        cfg = EnvelopeMLEConfig(**mle, **milp, envelope=envelope)
        out[f"envelope_mle_{envelope.value}"] = ("mle", cfg)
    out["average_mle"] = ("mle", AverageMLEConfig(**mle, **milp))
    return out


# --------------------------------------------------------------------------------------------
# Deterministic serialisation
# --------------------------------------------------------------------------------------------


def sha256_hex(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def text_sha256(obj: object) -> str:
    """sha256 of ``str(obj)`` (circuits, DEMs)."""
    return sha256_hex(str(obj))


def gzip_text(text: str) -> bytes:
    return gzip.compress(text.encode(), compresslevel=9, mtime=0)


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """An ``np.load``-compatible deflated npz with fixed member order and timestamps."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for key in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(
                member, np.asarray(arrays[key], order="C"), allow_pickle=False
            )
            info = zipfile.ZipInfo(f"{key}.npy", date_time=ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, member.getvalue(), compresslevel=9)
    return buf.getvalue()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def prune(directory: Path, keep: set[str]) -> None:
    """Delete the files below ``directory`` (relative paths) that this run did not produce."""
    for path in sorted(directory.rglob("*"), reverse=True):
        rel = path.relative_to(directory).as_posix()
        if path.is_file() and rel not in keep:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def csr(rows: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(r) for r in rows])
    indices = np.fromiter(
        itertools.chain.from_iterable(rows), dtype=np.int32, count=int(indptr[-1])
    )
    return indptr, indices


def hist(values: Iterable[int]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(values).items())}


def spec_json(spec: CircuitSpec) -> dict[str, Any]:
    """CircuitSpec as JSON: enums by member name, ``exclude_boundary_loss`` in Side order."""
    return {
        "variant": spec.variant.name,
        "experiment": spec.experiment.name,
        "bases": [b.name for b in spec.bases],
        "rounds_per_distance": spec.rounds_per_distance,
        "x_order": [o.name for o in spec.x_order],
        "z_order": [o.name for o in spec.z_order],
        "cnot_pairs": [list(pair) for pair in spec.cnot_pairs],
        "loss_on_data": spec.loss_on_data,
        "loss_on_ancilla": spec.loss_on_ancilla,
        "exclude_boundary_loss": [s.name for s in Side if s in spec.exclude_boundary_loss],
        "x_error_instead_of_depolarize": spec.x_error_instead_of_depolarize,
        "noiseless_init": spec.noiseless_init,
        "noiseless_final_round": spec.noiseless_final_round,
    }


def noise_json(noise: NoiseRates) -> dict[str, float]:
    return dataclasses.asdict(noise)


@dataclass(frozen=True, slots=True)
class Runner:
    jobs: int

    def map[T, R](self, fn: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
        """Ordered parallel map over a fresh fork pool (workers inherit module globals)."""
        items = list(items)
        if self.jobs <= 1 or len(items) <= 1:
            yield from map(fn, items)
            return
        with mp.get_context("fork").Pool(min(self.jobs, len(items))) as pool:
            yield from pool.imap(fn, items)


# --------------------------------------------------------------------------------------------
# circuits, loss, regen
# --------------------------------------------------------------------------------------------


def circuit_task(name: str) -> tuple[str, bytes, dict[str, Any]]:
    case = CASES[name]
    circuit = case.bundle().circuit
    text = str(circuit)
    entry = {
        "name": name,
        "spec": spec_json(case.spec),
        "d": case.d,
        "noise": noise_json(case.noise_rates()),
        "noise_multipliers": noise_json(case.setting.multipliers),
        "p": case.setting.p,
        "file": f"circuits/{name}.stim.gz",
        "sha256": sha256_hex(text),
        # str(circuit) rounds arguments to 6 significant digits; DEM text is full precision.
        "dem_sha256": text_sha256(circuit.detector_error_model()),
        "num_detectors": circuit.num_detectors,
        "num_observables": circuit.num_observables,
        "num_qubits": circuit.num_qubits,
    }
    return name, gzip_text(text), entry


def loss_task(name: str) -> tuple[str, bytes, dict[str, Any]]:
    model = LossModel.from_circuit(CASES[name].bundle().circuit)
    arrays: dict[str, np.ndarray] = {
        "loss_prob": np.asarray(model.loss_prob, dtype=np.float64),
        "num_gates": np.asarray(model.num_gates, dtype=np.int64),
        "num_measurements": np.asarray(model.num_measurements, dtype=np.int64),
    }
    for table in LOSS_TABLES:
        rows = getattr(model, table)
        arrays[f"{table}_indptr"] = np.asarray(rows.indptr, dtype=np.int64)
        arrays[f"{table}_indices"] = np.asarray(rows.indices, dtype=np.int32)
    meta = {
        "circuit_without_loss_sha256": text_sha256(model.circuit_without_loss),
        "pauli_free_sha256": text_sha256(model.pauli_free_circuit),
    }
    return name, npz_bytes(arrays), meta


@dataclass(frozen=True, slots=True)
class LossSites:
    shuttled: list[int]  # loss ids carried by a SWAP[SHUTTLING_SWAP] before measurement/refill
    same_atom: list[int]  # first pair of loss ids live on one atom at the same time


def loss_sites(circuit: stim.Circuit) -> LossSites:
    """Walk the loss state of every atom (a measurement or ``R[REFILL]`` ends it)."""
    atoms: list[set[int]] = [set() for _ in range(circuit.num_qubits)]
    shuttled: set[int] = set()
    same_atom: list[int] = []
    next_id = 0
    for inst in circuit:
        assert isinstance(inst, stim.CircuitInstruction)
        qubits = [t.value for t in inst.targets_copy()]
        if inst.tag == "loss":
            for q in qubits:
                if atoms[q] and not same_atom:
                    same_atom = [min(atoms[q]), next_id]
                atoms[q].add(next_id)
                next_id += 1
        elif inst.name == "SWAP" and inst.tag == "SHUTTLING_SWAP":
            for a, b in itertools.batched(qubits, 2, strict=True):
                shuttled |= atoms[a] | atoms[b]
                atoms[a], atoms[b] = atoms[b], atoms[a]
        elif inst.name in ("M", "MR", "MX") or (inst.name == "R" and inst.tag == "REFILL"):
            for q in qubits:
                atoms[q] = set()
    return LossSites(shuttled=sorted(shuttled), same_atom=same_atom)


def regen_patterns(circuit: stim.Circuit, model: LossModel) -> list[tuple[str, list[int]]]:
    n_loss = model.num_loss
    sites = loss_sites(circuit)
    hand: list[tuple[str, list[int]]] = [("empty", []), ("first", [0]), ("last", [n_loss - 1])]
    if sites.shuttled:
        shuttled = sites.shuttled
        hand += [
            ("shuttle_first", [shuttled[0]]),
            ("shuttle_mid", [shuttled[len(shuttled) // 2]]),
            ("shuttle_last", [shuttled[-1]]),
        ]
    if sites.same_atom:
        hand.append(("same_atom", sites.same_atom))
    hand.append(("dense", list(range(0, n_loss, REGEN_DENSE_STRIDE))))
    picked: list[tuple[str, list[int]]] = []
    for label, events in hand:  # drop hand-picked duplicates (e.g. loss id 0 is shuttled)
        if all(events != seen for _, seen in picked):
            picked.append((label, events))
    rng = np.random.default_rng(REGEN_SEED)
    spec = PatternSpec(type=PatternType.BERNOULLI)
    randoms = draw_patterns(model, REGEN_RANDOM_PATTERNS, rng, spec)
    picked.extend(
        (f"random_{i:02d}", np.flatnonzero(row).tolist()) for i, row in enumerate(randoms)
    )
    return picked


def regen_task(name: str) -> tuple[str, list[dict[str, Any]]]:
    circuit = CASES[name].bundle().circuit
    model = LossModel.from_circuit(circuit)
    entries = []
    for label, events in regen_patterns(circuit, model):
        regen = circuit_from_loss_events(model, events)
        entries.append(
            {
                "label": label,
                "events": events,
                "circuit_sha256": text_sha256(regen),
                "dem_sha256": text_sha256(gauge_tolerant_dem(regen)),
            }
        )
    return name, entries


def make_circuits(out: Path, run: Runner) -> None:
    directory = out / "circuits"
    index, keep = [], {"index.json"}
    for name, gz, entry in run.map(circuit_task, [c.name for c in CIRCUIT_CASES]):
        write_atomic(directory / f"{name}.stim.gz", gz)
        keep.add(f"{name}.stim.gz")
        index.append(entry)
    write_atomic(directory / "index.json", json_bytes(index))
    prune(directory, keep)


def make_loss(out: Path, run: Runner) -> None:
    directory = out / "loss"
    keep: set[str] = set()
    for name, npz, meta in run.map(loss_task, LOSS_CASES):
        write_atomic(directory / f"{name}.npz", npz)
        write_atomic(directory / f"{name}.json", json_bytes(meta))
        keep |= {f"{name}.npz", f"{name}.json"}
    prune(directory, keep)


def make_regen(out: Path, run: Runner) -> None:
    directory = out / "regen"
    keep: set[str] = set()
    for name, entries in run.map(regen_task, REGEN_CASES):
        write_atomic(directory / f"{name}.json", json_bytes(entries))
        keep.add(f"{name}.json")
    prune(directory, keep)


# --------------------------------------------------------------------------------------------
# shots
# --------------------------------------------------------------------------------------------


def shots_task(case: ShotsCase) -> tuple[ShotsCase, bytes, dict[str, Any], float]:
    t0 = time.perf_counter()
    setting = CASES[case.circuit].setting
    circuit = CASES[case.circuit].bundle().circuit
    herald_flip = CASES[case.circuit].noise_rates().herald_flip
    sampler = ReferenceSampler(circuit, herald_flip)
    batch = sampler.sample(case.n_patterns, case.m, case.seed, return_patterns=True)
    assert batch.loss_patterns is not None
    arrays = {
        "det": batch.det,
        "obs": batch.obs,
        "herald": batch.herald,
        "loss_patterns": batch.loss_patterns,
        "n_patterns": np.asarray(batch.n_patterns, dtype=np.int64),
        "m": np.asarray(batch.m, dtype=np.int64),
    }
    meta = {
        "circuit": case.circuit,
        "n_patterns": case.n_patterns,
        "m": case.m,
        "seed": case.seed,
        "sampler": "ReferenceSampler",
        "p": setting.p,
        "noise_multipliers": noise_json(setting.multipliers),
    }
    return case, npz_bytes(arrays), meta, time.perf_counter() - t0


def load_batch(path: Path) -> ShotBatch:
    """A stored shots file as the ShotBatch it was written from."""
    with np.load(path) as data:
        return ShotBatch(
            det=data["det"],
            obs=data["obs"],
            herald=data["herald"],
            n_patterns=int(data["n_patterns"]),
            m=int(data["m"]),
            loss_patterns=data["loss_patterns"],
        )


def make_shots(out: Path, run: Runner) -> None:
    directory = out / "shots"
    keep: set[str] = set()
    for case, npz, meta, seconds in run.map(shots_task, SHOTS_CASES):
        write_atomic(directory / f"{case.circuit}.npz", npz)
        write_atomic(directory / f"{case.circuit}.json", json_bytes(meta))
        keep |= {f"{case.circuit}.npz", f"{case.circuit}.json"}
        print(f"  shots {case.circuit}: {seconds:.1f} s", flush=True)
    prune(directory, keep)


# --------------------------------------------------------------------------------------------
# decoders: hyperedge tables
# --------------------------------------------------------------------------------------------

Item = tuple[Sequence[int], bool, Sequence[Any]]


def edge_table(
    groups: Sequence[tuple[int, Sequence[Item]]],
    columns: dict[str, type[np.generic]],
    **scalars: Any,
) -> dict[str, np.ndarray]:
    """Grouped hyperedge table from ``[(group id, [(dets, obs, column values), ...]), ...]``."""
    group_ptr, item_ptr = [0], [0]
    dets: list[int] = []
    obs: list[int] = []
    values: dict[str, list[Any]] = {name: [] for name in columns}
    for _, items in groups:
        for item_dets, item_obs, item_values in items:
            if list(item_dets) != sorted(set(item_dets)):
                raise AssertionError("detector ids must be sorted and distinct")
            dets.extend(item_dets)
            item_ptr.append(len(dets))
            obs.append(int(item_obs))
            for name, value in zip(columns, item_values, strict=True):
                values[name].append(value)
        group_ptr.append(len(obs))
    arrays: dict[str, np.ndarray] = {
        "group": np.asarray([g for g, _ in groups], dtype=np.int64),
        "group_ptr": np.asarray(group_ptr, dtype=np.int64),
        "item_ptr": np.asarray(item_ptr, dtype=np.int64),
        "dets": np.asarray(dets, dtype=np.int32),
        "obs": np.asarray(obs, dtype=np.uint8),
    }
    for name, dtype in columns.items():
        arrays[name] = np.asarray(values[name], dtype=dtype)
    for name, value in scalars.items():
        arrays[name] = np.asarray(value)
    return arrays


def dem_items(dem: SparseDEM, *columns: np.ndarray) -> list[Item]:
    """The mechanisms of ``dem`` as table items with the given per-mechanism value columns."""
    values = [c.tolist() for c in columns]
    return [(dets, obs, [v[j] for v in values]) for j, (dets, obs) in enumerate(dem.column_keys())]


def rows_table(rows: EventRows) -> dict[str, np.ndarray]:
    """Envelope rows of every reachable event (groups = loss ids)."""
    groups = []
    for e in np.flatnonzero(rows.reachable).tolist():
        dem = rows.event_dem(e)
        groups.append((e, dem_items(dem, dem.p)))
    return edge_table(groups, {"p": np.float64})


def patterns_table(patterns: MeasurementPatterns) -> dict[str, np.ndarray]:
    groups = []
    for m in range(patterns.num_measurements):
        sl = patterns.patterns(m)
        prob, weight = patterns.prob[sl].tolist(), patterns.weight[sl].tolist()
        items: list[Item] = [
            (dets, obs, (p, w))
            for (dets, obs), p, w in zip(patterns.keys(m), prob, weight, strict=True)
        ]
        groups.append((m, items))
    return edge_table(groups, {"prob": np.float64, "weight": np.float64})


def recommended_subset(case: DecoderCase, table: str, groups: Sequence[int]) -> list[int] | None:
    """A seeded subset of ``groups`` for slow per-group tests (None: test all groups)."""
    k = (SUBSET_D5 if case.d >= 5 else SUBSET_SMALL).get(table)
    if k is None or k >= len(groups):
        return None
    return sorted(random.Random(f"{case.circuit}:{table}").sample(list(groups), k))


def table_meta(case: DecoderCase, prefix: str, tables: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for name, arrays in tables.items():
        groups = [int(g) for g in arrays["group"]]
        out[f"{prefix}/{name}.npz"] = {
            "groups": len(groups),
            "items": int(arrays["obs"].shape[0]),
            "test_subset": recommended_subset(case, name, groups),
        }
    return out


def problem_meta(problem: LossProblem) -> dict[str, Any]:
    return {
        "detectors": list(problem.detectors),
        "observable": problem.observable,
        "num_detectors": problem.num_detectors,
        "num_unfiltered_detectors": problem.bundle.num_detectors,
        "det_columns": problem.det_columns.tolist(),
        "obs_index": problem.obs_index,
        "num_loss": problem.num_loss,
        "num_measurements": problem.num_measurements,
        "circuit_sha256": text_sha256(problem.circuit),
        "circuit_without_loss_sha256": text_sha256(problem.circuit_without_loss),
        "dem_sha256": text_sha256(gauge_tolerant_dem(problem.circuit_without_loss)),
    }


def row_tables(problem: LossProblem, run: Runner) -> tuple[dict[str, Any], dict[str, Any]]:
    tables: dict[str, Any] = {}
    stats: dict[str, Any] = {"rows_per_event": {}, "unreachable_events": {}}
    for envelope in Envelope:
        rows = EventRows.build(problem, envelope, map_fn=run.map)
        tables[f"rows_{envelope.value}"] = rows_table(rows)
        stats["rows_per_event"][envelope.value] = hist(rows.counts()[rows.reachable].tolist())
        stats["unreachable_events"][envelope.value] = int((~rows.reachable).sum())
    return tables, stats


def mle_tables(problem: LossProblem, run: Runner) -> tuple[dict[str, Any], dict[str, Any]]:
    """Envelope-MLE and Average-MLE precomputation of the ``mle`` problem."""
    tables, stats = row_tables(problem, run)
    pauli = problem.loss_free_dem()
    tables["pauli_dem"] = edge_table(
        [(0, dem_items(pauli, pauli.p, pauli.weights()))], {"p": np.float64, "weight": np.float64}
    )
    stats["pauli_dem_errors"] = pauli.num_errors
    stats["patterns_per_measurement"] = {}
    for envelope in Envelope:
        patterns = MeasurementPatterns.build(problem, envelope, map_fn=run.map)
        tables[f"patterns_{envelope.value}"] = patterns_table(patterns)
        counts = patterns.counts()
        stats["patterns_per_measurement"][envelope.value] = hist(counts[counts > 0].tolist())
    from atomloss.decoders.average_mle import AveragedDems  # imports gurobipy

    model = problem.model
    rows = EventRows.build(problem, Envelope.REMOVE_GATES, map_fn=run.map)
    dems = AveragedDems.build(pauli, rows, model.measurement_to_loss, model.loss_prob)
    groups = []
    for m in range(dems.num_measurements):
        dem = dems.measurement_dem(m)
        groups.append((m, dem_items(dem, dem.p)))
    tables["average_mle_dem"] = edge_table(groups, {"p": np.float64})
    stats["average_mle_union_columns"] = dems.num_union
    return tables, stats


def matching_tables(problem: LossProblem, run: Runner) -> tuple[dict[str, Any], dict[str, Any]]:
    """Naive, Marginal- and Envelope-Matching precomputation of the ``matching`` problem."""
    tables, stats = row_tables(problem, run)
    base = SparseDEM.from_stim(
        problem.matching_dem(),
        problem.obs_index,
        decompose=True,
        num_detectors=problem.num_detectors,
    )
    edges = base.merged().sorted()
    avg_weight = BaseGraph.from_problem(problem).avg_weight
    tables["base"] = edge_table(
        [(0, dem_items(edges, edges.weights(), edges.p))],
        {"weight": np.float64, "p": np.float64},
        avg_weight=avg_weight,
    )
    marginal = marginal_edges(problem, map_fn=run.map)
    groups = []
    for m, items in enumerate(marginal):
        probs = np.asarray([q for _, _, q in items], dtype=np.float64)
        weights = logit_weights(probs).tolist()
        groups.append((m, [(d, o, (q, w)) for (d, o, q), w in zip(items, weights, strict=True)]))
    tables["marginal"] = edge_table(groups, {"q": np.float64, "weight": np.float64})
    envelope = envelope_edges(problem, EventRows.build(problem, Envelope.PAULI))
    table = envelope.table
    mult, time_like = envelope.mult.tolist(), envelope.time_like.tolist()
    groups = []
    for m in range(table.num_measurements):
        lo = int(table.meas_ptr[m])
        groups.append(
            (
                m,
                [
                    (d, o, (mult[lo + i], time_like[lo + i]))
                    for i, (d, o) in enumerate(table.measurement_edges(m))
                ],
            )
        )
    tables["envelope_pauli"] = edge_table(groups, {"mult": np.int64, "time_like": np.uint8})
    stats.update(
        {
            "base_edges": edges.num_errors,
            "avg_weight": avg_weight,
            "marginal_edges": sum(len(items) for items in marginal),
            "envelope_edges": table.num_contributions,
        }
    )
    return tables, stats


# --------------------------------------------------------------------------------------------
# decoders: outputs
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class MilpState:
    """MILP decoders and shots, inherited by forked workers (each opens its own sessions)."""

    prepared: dict[str, Any]  # label -> PreparedEnvelopeMLE | PreparedAverageMLE
    batch: ShotBatch
    sessions: dict[str, MilpSession] = field(default_factory=dict)


_MILP: MilpState | None = None


def flipped(milp: ParityMilp, prediction: bool) -> ParityMilp:
    """The same parity MILP with the observable as one more parity row whose target is the
    opposite of ``prediction``: its optimum is the best explanation with the other prediction."""
    from atomloss.decoders.gurobi import ParityMilp

    def stack(a: Any, o: np.ndarray) -> sp.csc_array:
        row = sp.csr_array(o.astype(np.int8)[None, :])
        return sp.csc_array(sp.vstack([sp.csr_array(a, dtype=np.int8), row], format="csc"))

    syndrome = np.append(milp.syndrome, not prediction).astype(np.bool_)
    if milp.a_y is None or milp.o_y is None:
        return ParityMilp(syndrome, stack(milp.a_x, milp.o_x), milp.c, milp.o_x)
    return ParityMilp(
        syndrome,
        stack(milp.a_x, milp.o_x),
        milp.c,
        milp.o_x,
        stack(milp.a_y, milp.o_y),
        milp.w,
        milp.o_y,
        milp.group_ptr,
    )


def milp_task(job: tuple[str, int, int]) -> list[dict[str, Any]]:
    """Solve shots [start, stop) with one MILP decoder (in a forked worker), and again with the
    prediction flipped. A flipped MILP without a solution (MilpInfeasibleError) stops the tool."""
    from atomloss.decoders.gurobi import solve_parity_milp

    label, start, stop = job
    state = _MILP
    assert state is not None
    prepared = state.prepared[label]
    session = state.sessions.get(label)
    if session is None:
        session = state.sessions[label] = prepared.open()
    inputs = shot_inputs(prepared.view, state.batch, np.arange(start, stop, dtype=np.int64))
    out = []
    for k in range(len(inputs)):
        milp = session.build(inputs, k)
        sol = solve_parity_milp(milp, session.params, env=session.env)
        if sol.prediction is None:
            raise RuntimeError(
                f"{label} shot {start + k}: no solution (Gurobi {sol.gurobi_status})"
            )
        if inputs.trivial[k] and (sol.prediction or sol.objective != 0.0):
            raise AssertionError(f"{label} shot {start + k}: a trivial shot must predict 0")
        flip = solve_parity_milp(flipped(milp, sol.prediction), session.params, env=session.env)
        out.append(
            {
                "pred": sol.prediction,
                "obj": sol.objective,
                "bound": sol.bound,
                "grb_status": sol.gurobi_status,
                "solcount": sol.solcount,
                "obj_flip": flip.objective if flip.gurobi_status == GRB_OPTIMAL else math.nan,
                "flip_grb_status": flip.gurobi_status,
            }
        )
    return out


def decode_milp(
    case: DecoderCase, prepared: dict[str, Any], batch: ShotBatch, n: int, run: Runner
) -> dict[str, dict[str, np.ndarray]]:
    global _MILP
    step = 2 if case.d >= 5 else 6
    jobs = [(label, i, min(i + step, n)) for label in prepared for i in range(0, n, step)]
    records: dict[str, list[dict[str, Any]]] = {label: [] for label in prepared}
    _MILP = MilpState(prepared, batch)
    try:
        for (label, _, _), recs in zip(jobs, run.map(milp_task, jobs), strict=True):
            records[label].extend(recs)
    finally:
        _MILP = None
    dtypes = {
        "pred": np.uint8,
        "obj": np.float64,
        "bound": np.float64,
        "grb_status": np.int8,
        "solcount": np.int32,
        "obj_flip": np.float64,
        "flip_grb_status": np.int8,
    }
    return {
        label: {key: np.asarray([r[key] for r in recs], dtype=dt) for key, dt in dtypes.items()}
        for label, recs in records.items()
    }


def output_stats(
    meta: dict[str, Any], obs: np.ndarray, heralds: np.ndarray, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "shots": len(obs),
        "no_candidate_shots": int(arrays["no_candidate"].sum()),
        "heralds_per_shot": hist(np.diff(heralds).tolist()),
        "decoders": {},
    }
    for label, cfg in meta["decoders"].items():
        truth = obs[:, meta["problems"][cfg["problem"]]["obs_index"]]
        pred = arrays[f"pred__{label}"].astype(np.bool_)
        entry: dict[str, Any] = {"errors": int(np.sum(pred != truth))}
        if label in MILP_LABELS:
            obj, flip = arrays[f"obj__{label}"], arrays[f"obj_flip__{label}"]
            margin = flip - obj
            entry.update(
                {
                    "grb_status": hist(arrays[f"grb_status__{label}"].tolist()),
                    "flip_grb_status": hist(arrays[f"flip_grb_status__{label}"].tolist()),
                    "ties": int(np.sum(margin <= TIE_TOLERANCE)),
                    "min_margin": float(np.min(margin)),
                    "max_obj": float(np.max(obj)),
                }
            )
        stats["decoders"][label] = entry
    pairs = [
        ("envelope_mle_pauli", "envelope_mle_remove_gates"),
        ("envelope_matching_default", "envelope_matching_alt"),
        ("naive_matching", "marginal_matching"),
    ]
    stats["pred_differences"] = {
        f"{a}/{b}": int(np.sum(arrays[f"pred__{a}"] != arrays[f"pred__{b}"])) for a, b in pairs
    }
    return stats


def decoder_case(case: DecoderCase, out: Path, run: Runner) -> tuple[set[str], dict[str, float]]:
    """Write ``decoders/<case>/``; returns the files written and the timings."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    bundle = CASES[case.circuit].bundle()
    batch = load_batch(out / "shots" / f"{case.circuit}.npz")
    if batch.num_detectors != bundle.num_detectors or batch.num_shots < DECODER_SHOTS:
        raise AssertionError(f"{case.circuit}: the stored shots do not match the circuit")
    n = DECODER_SHOTS
    shots = np.arange(n, dtype=np.int64)
    configs = decoder_configs(case)
    meta: dict[str, Any] = {
        "circuit": case.circuit,
        "d": case.d,
        "shots": {"file": f"shots/{case.circuit}.npz", "first": n},
        "problems": {},
        "decoders": {
            label: {"problem": problem, "config": cfg.to_dict()}
            for label, (problem, cfg) in configs.items()
        },
        "tables": {},
        "stats": {},
    }
    files: dict[str, Any] = {}
    problems: dict[str, LossProblem] = {}
    for name in PROBLEMS:
        t1 = time.perf_counter()
        spec = case.problem(name)
        problem = problems[name] = LossProblem.build(bundle, spec.detectors, spec.observable)
        meta["problems"][name] = problem_meta(problem)
        build = mle_tables if name == "mle" else matching_tables
        tables, stats = build(problem, run)
        files.update({f"{name}/{k}.npz": v for k, v in tables.items()})
        meta["tables"].update(table_meta(case, name, tables))
        meta["stats"][name] = stats
        timings[f"{name}_tables"] = time.perf_counter() - t1
    inputs = shot_inputs(problems["mle"].view, batch, shots)
    obs = take_shot_bits(batch.obs, shots)
    arrays: dict[str, np.ndarray] = {
        "obs": obs.astype(np.uint8),
        "herald_indptr": inputs.herald_ptr,
        "herald_indices": inputs.herald_ids,
        "no_candidate": inputs.no_candidate.astype(np.uint8),
    }
    milp: dict[str, Any] = {}
    for label, (name, cfg) in configs.items():
        t1 = time.perf_counter()
        prepared = prepare_decoder(problems[name], cfg, map_fn=run.map)
        if label in MILP_LABELS:  # solved below, in worker processes
            milp[label] = prepared
            continue
        session = prepared.open()
        arrays[f"pred__{label}"] = session.decode(batch, shots).pred.astype(np.uint8)
        session.close()
        timings[label] = time.perf_counter() - t1
    t1 = time.perf_counter()
    for label, columns in decode_milp(case, milp, batch, n, run).items():
        arrays.update({f"{key}__{label}": value for key, value in columns.items()})
    timings["milp"] = time.perf_counter() - t1
    meta["stats"]["outputs"] = output_stats(meta, obs, inputs.herald_ptr, arrays)
    files["outputs.npz"] = arrays
    files["meta.json"] = meta
    case_dir = out / "decoders" / case.circuit
    written = set()
    for rel, content in files.items():
        data = json_bytes(content) if rel.endswith(".json") else npz_bytes(content)
        write_atomic(case_dir / rel, data)
        written.add(f"{case.circuit}/{rel}")
    timings["total"] = time.perf_counter() - t0
    return written, timings


def make_decoders(out: Path, run: Runner) -> None:
    keep: set[str] = set()
    for case in DECODER_CASES:
        written, timings = decoder_case(case, out, run)
        keep |= written
        print(
            f"  decoders {case.circuit}: "
            + json.dumps({k: round(v, 1) for k, v in timings.items()})
        )
    prune(out / "decoders", keep)


MAKE: dict[str, Callable[[Path, Runner], None]] = {
    "circuits": make_circuits,
    "loss": make_loss,
    "regen": make_regen,
    "shots": make_shots,
    "decoders": make_decoders,
}


# --------------------------------------------------------------------------------------------
# Manifest and README
# --------------------------------------------------------------------------------------------


def check_prod_config() -> None:
    """The "prod" setting must match PROD_CONFIG (multipliers, middle p, seed)."""
    cfg = tomllib.loads((ROOT / PROD_CONFIG).read_text())
    p = cfg["sweep"]["p"]
    if (
        cfg["noise"] != noise_json(NOISE["prod"].multipliers)
        or p[len(p) // 2] != PROD_P
        or cfg["sampling"]["seed"] != PROD_SEED
    ):
        raise SystemExit(f"{PROD_CONFIG} no longer matches the 'prod' noise setting")


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return out


def file_digests(directory: Path) -> dict[str, str]:
    """Relative path -> sha256 of the file bytes, for every file below ``directory``."""
    return {
        p.relative_to(directory).as_posix(): sha256_hex(p.read_bytes())
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def write_manifest(out: Path) -> None:
    files = file_digests(out)
    files.pop("manifest.json", None)
    manifest = {
        "format": FORMAT,
        "generator": GENERATOR,
        "atomloss": atomloss.__version__,
        "versions": versions(),
        "sections": [s for s in SECTIONS if (out / s).is_dir() and any((out / s).iterdir())],
        "parameters": {
            "prod_config": PROD_CONFIG,
            "prod_p": PROD_P,
            "prod_seed": PROD_SEED,
            "regen_seed": REGEN_SEED,
            "regen_random_patterns": REGEN_RANDOM_PATTERNS,
            "regen_dense_stride": REGEN_DENSE_STRIDE,
            "shot_cases": [dataclasses.asdict(s) for s in SHOTS_CASES],
            "decoder_shots": DECODER_SHOTS,
            "mip_gap": MIP_GAP,
            "time_limit": TIME_LIMIT,
            "threads": THREADS,
            "tie_tolerance": TIE_TOLERANCE,
            "envelope_weights": {k: list(v) for k, v in ENVELOPE_WEIGHTS.items()},
        },
        "sha256": files,
    }
    write_atomic(out / "manifest.json", json_bytes(manifest))


def noise_table() -> str:
    keys = [f.name for f in dataclasses.fields(NoiseRates)]
    lines = ["| setting | p | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
    for name, s in NOISE.items():
        vals = noise_json(s.multipliers)
        lines.append(f"| `{name}` | {s.p!r} | " + " | ".join(f"{vals[k]:g}" for k in keys) + " |")
    return "\n".join(lines)


def problem_text(problem: Problem) -> str:
    return f"dets {list(problem.detectors)}, obs {problem.observable!r}".replace("'", '"')


def write_readme(out: Path) -> None:
    shots = "\n".join(f"| `{s.circuit}` | {s.n_patterns} | {s.m} | {s.seed} |" for s in SHOTS_CASES)
    cases = "\n".join(
        f"| `{c.circuit}` | {c.d} | {problem_text(c.mle)} | {problem_text(c.matching)} |"
        for c in DECODER_CASES
    )
    text = README_TEMPLATE.format(
        format=FORMAT,
        n_circuits=len(CIRCUIT_CASES),
        n_loss=len(LOSS_CASES),
        n_regen=len(REGEN_CASES),
        noise_table=noise_table(),
        shots_table=shots,
        cases_table=cases,
        prod_config=PROD_CONFIG,
        regen_seed=REGEN_SEED,
        regen_n=REGEN_RANDOM_PATTERNS,
        stride=REGEN_DENSE_STRIDE,
        decoder_shots=DECODER_SHOTS,
        time_limit=TIME_LIMIT,
        tie=TIE_TOLERANCE,
        default=ENVELOPE_WEIGHTS["default"],
        alt=ENVELOPE_WEIGHTS["alt"],
    )
    write_atomic(out / "README.md", text.encode())


README_TEMPLATE = """\
# Regression fixtures

Snapshots of what atomloss computes, written by `tools/make_fixtures.py` and compared by the
`golden` tests in `tests/golden/`. A change of circuit generation, of the loss analysis, of the
reference sampler or of a decoder makes those tests fail. After an intended change, regenerate the
affected sections and review the diff:

```bash
uv run python tools/make_fixtures.py --out tests/fixtures/golden [--sections loss,regen] [--jobs 32]
uv run python tools/make_fixtures.py --out tests/fixtures/golden --check   # exit 1 on any difference
```

The decoders section reads the shots section and needs gurobipy with a license. Output is
deterministic (gzip mtime 0, fixed zip metadata, sorted JSON keys, seeded sampling, Gurobi with
Threads 1): a rerun with the same library versions on the same machine gives identical bytes. A
rerun of a section deletes the files of that section it no longer produces.

Conventions used throughout:

- sha256 values are lowercase hex digests of the UTF-8 text `str(obj)` of a circuit or DEM
  (manifest.json alone hashes file bytes).
- CSR pairs are `<name>_indptr` (int64, `[n_rows + 1]`) and `<name>_indices` (int32); row `i` is
  `indices[indptr[i]:indptr[i + 1]]` (ascending in every table here).
- Packed bit arrays are uint8 `[rows, ceil(S / 8)]` as in `atomloss.loss.ShotBatch`: shot `s` is
  bit `s % 8` of byte `s // 8` (`np.packbits(bits.T, axis=1, bitorder="little")`); padding bits
  are 0.
- `.npz` files load with `np.load(path)` (no pickle); scalars are 0-d arrays.

## manifest.json

`format` (`{format}`), `generator`, `atomloss` (package version), `versions` (python
and the libraries), `sections` (present sections), `parameters` (every constant of the tool that
shapes the files: the production config, regen seed and pattern counts, shot cases, decoder
shots, Gurobi settings, tie tolerance, Envelope-Matching weights) and `sha256` (relative path ->
sha256 of the file bytes for every other file below this directory, this README included).

## Noise settings

Absolute rate = multiplier x p (`NoiseRates.scaled(multipliers, p)`). `prod` is the middle sweep
point, the noise multipliers and the seed of the production config (checked by the tool)
`{prod_config}`.

{noise_table}

## circuits/ ({n_circuits} cases)

`circuits/index.json` is a list of:

```json
{{"name": "midswap_mem_alt_d3_mix",
 "spec": {{"variant": "MIDSWAP", "experiment": "MEMORY", "bases": ["Z"],
          "rounds_per_distance": 3, "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"],
          "cnot_pairs": [[0, 1]], "loss_on_data": true, "loss_on_ancilla": true,
          "exclude_boundary_loss": [], "x_error_instead_of_depolarize": false,
          "noiseless_init": false, "noiseless_final_round": false}},
 "d": 3,
 "noise": {{"reset": 0.006999999999999999, "gate1": 0.003, ...}},
 "noise_multipliers": {{"reset": 0.7, ...}}, "p": 0.01,
 "file": "circuits/midswap_mem_alt_d3_mix.stim.gz",
 "sha256": "<sha256 of the circuit text>", "dem_sha256": "<sha256 of its DEM text>",
 "num_detectors": 76, "num_observables": 1, "num_qubits": 17}}
```

- `spec` holds exactly the `atomloss.circuits.CircuitSpec` fields: enums by member name,
  `cnot_pairs` as a list of pairs (the default `[[0, 1]]` also for experiments that ignore it),
  `exclude_boundary_loss` as a list in `Side` declaration order (UP, DOWN, LEFT, RIGHT). `noise`
  holds exactly the `NoiseRates` fields as absolute probabilities; `noise_multipliers` and `p`
  are the setting they come from.
- `circuits/<name>.stim.gz` is gzip of `str(circuit)` for `build_circuit(spec, d, noise).circuit`
  (all detectors and observables); `sha256` hashes that text.
- Precision: `str(stim.Circuit)` prints instruction arguments with 6 significant digits, so the
  `.stim.gz` text has ROUNDED probabilities. `dem_sha256` is sha256 of
  `str(circuit.detector_error_model())` (stim defaults; DEM text prints full precision). Every
  other section is computed from the full-precision circuit: rebuild circuits from `spec` +
  `noise` when numbers matter.
- Names are `<variant>_<mem|cnot|tele>_<fixed|alt>_d<d>_<noise>[_rm<r>][_<ablation>]`: `fixed`
  is x_order [N0] / z_order [Z0], `alt` is [N0, N3] / [Z0, Z3]; `rm1` means one round per distance
  (default 3); ablations are `no_data_loss`, `no_ancilla_loss`, `excl_<side>`, `x_error`,
  `noiseless_init`, `noiseless_final` and `combo` (exclude UP and LEFT, no ancilla loss, noiseless
  init and final round). TRANSVERSAL_CNOT uses bases [Z, Z] with pairs [(0, 1)], TELEPORTATION
  bases [Z, X, Z] (d cycles).

## loss/ ({n_loss} cases: every circuit case with d <= 5 plus `midswap_mem_alt_d7_prod`)

`LossModel.from_circuit(circuit)` tables.

- `loss/<name>.npz`: `loss_prob` (float64 `[L]`, the `I_ERROR[loss]` argument of each loss id in
  flat target order), `num_gates`, `num_measurements`, and CSR pairs `loss_to_gate` (`[L]`
  rows), `gate_to_loss` (`[num_gates]`), `loss_to_measurement` (`[L]`, at most one entry per row),
  `measurement_to_loss` (`[num_measurements]`).
- `loss/<name>.json`: `circuit_without_loss_sha256` (`model.circuit_without_loss`) and
  `pauli_free_sha256` (`model.pauli_free_circuit`).

## regen/ ({n_regen} cases)

`regen/<name>.json` is a list of `{{"label", "events", "circuit_sha256", "dem_sha256"}}`:

- `events`: sorted loss ids. Hand-picked labels: `empty`; `first` ([0]); `last` ([L-1]);
  `shuttle_first` / `shuttle_mid` / `shuttle_last` (the first / middle / last loss id carried by a
  `SWAP[SHUTTLING_SWAP]` before its atom is measured or refilled; absent without shuttling);
  `same_atom` (the first two loss ids live on one atom at once); `dense` (every {stride}th loss
  id). A hand-picked set equal to an earlier one is omitted (e.g. `shuttle_first` when loss id 0
  is shuttled). Then `random_00..`: the {regen_n} patterns of `draw_patterns(model, {regen_n},
  np.random.default_rng({regen_seed}), PatternSpec(type=BERNOULLI))` (duplicates kept).
- `circuit_sha256`: `str(circuit_from_loss_events(model, events))`.
- `dem_sha256`: `str(gauge_tolerant_dem(regen))` of that circuit.

## shots/

`ReferenceSampler(circuit, noise.herald_flip).sample(n_patterns, m, seed, return_patterns=True)`
on the full-precision circuit of the case of the same name:

| circuit | n_patterns | m | seed |
|---|---|---|---|
{shots_table}

- `shots/<name>.npz`: the `ShotBatch` fields `det` (`[D, ceil(S/8)]`, S = n_patterns x m), `obs`
  (`[O, ...]`), `herald` (`[M, ...]`, heralded measurements after herald flips),
  `loss_patterns` (`[L, ceil(n_patterns/8)]`, the true loss events of every pattern),
  `n_patterns` and `m`. Shots are replica-major: shot `s = j * n_patterns + i` is replica `j` of
  loss pattern `i`.
- `shots/<name>.json`: `circuit`, `n_patterns`, `m`, `seed`, `sampler`, `p`,
  `noise_multipliers`.

## decoders/

Decoder precomputations and outputs on the first {decoder_shots} shots of `shots/<case>.npz` (in
the stored order, i.e. replica 0 of the first patterns).

A *problem* is a decoder's view of the unfiltered circuit: `LossProblem.build(bundle, detectors,
observable)`. The `mle` problem holds the filters of Envelope-MLE and Average-MLE, the `matching`
problem those of Naive, Marginal- and Envelope-Matching. Detector ids in every table are ids of
the problem's circuit (stim order of the kept DETECTORs); `meta.json` gives `det_columns`, the
unfiltered ids they come from, and `obs_index`, the row of the unfiltered observables the
decoders predict.

| case | d | `mle` problem | `matching` problem |
|---|---|---|---|
{cases_table}

### Hyperedge tables (`<case>/<problem>/<table>.npz`)

All tables share one grouped layout:

- `group` int64 `[G]`: group ids (loss ids or measurement ids), ascending; `group_ptr` int64
  `[G + 1]`: the items of group `g` are `group_ptr[g]:group_ptr[g + 1]`;
- `item_ptr` int64 `[I + 1]`, `dets` int32: the detectors of item `i` are
  `dets[item_ptr[i]:item_ptr[i + 1]]`, ascending and distinct; `obs` uint8 `[I]`: the item flips
  the problem's observable;
- one or more value columns of length `I` (below) and possibly 0-d scalars.

Items keep the order of the producing atomloss function. `meta.json["tables"][path]
["test_subset"]` is a seeded subset of groups for slow per-group tests (null = all groups).

`mle/`:

- `pauli_dem.npz` (one group 0): `LossProblem.loss_free_dem()` in DEM order: `p`, `weight`
  (`ln((1 - p) / p)`, the Pauli weights of both MILP decoders).
- `rows_pauli.npz`, `rows_remove_gates.npz` (groups = reachable loss ids):
  `EventRows.build(problem, envelope)` rows of each event in DEM order; `p`. The remove-gates
  rows are also the per-event DEMs of Average-MLE.
- `patterns_pauli.npz`, `patterns_remove_gates.npz` (groups = measurements):
  `MeasurementPatterns.build(problem, envelope)`: `prob`, `weight`.
- `average_mle_dem.npz` (groups = measurements): `AveragedDems.build(...).measurement_dem(m)`;
  `p`.

`matching/`:

- `base.npz` (one group 0): the decomposed loss-free DEM
  (`SparseDEM.from_stim(problem.matching_dem(), obs_index, decompose=True).merged().sorted()`):
  `weight`, `p`; scalar `avg_weight` = `BaseGraph.from_problem(problem).avg_weight`.
- `rows_pauli.npz`, `rows_remove_gates.npz`: as above, for the matching problem.
- `marginal.npz` (groups = measurements): `marginal_edges(problem)`: `q` and `weight` =
  `ln((1 - q) / q)`.
- `envelope_pauli.npz` (groups = measurements): `envelope_edges(problem, pauli rows)`: `mult`
  (multiplicity) and `time_like` (1 = exactly two detectors with the same integer (x, y)). An
  edge of value `v = w_time` (time-like) or `w_space` adds the weight `v * scale *
  avg_weight`.

### `<case>/outputs.npz`

`obs` uint8 `[N, O]` (unfiltered observables of the N shots), `herald_indptr` / `herald_indices`
(CSR of the heralded measurement ids per shot), `no_candidate` uint8 `[N]` (some heralded
measurement has no candidate loss event). Per decoder label `L` (configs in
`meta.json["decoders"]`):

- `pred__L` uint8: predicted flip of the problem's observable.
- MILP labels only (`envelope_mle_pauli`, `envelope_mle_remove_gates`, `average_mle`; MIPGap 0,
  TimeLimit {time_limit} s, Threads 1): every shot's parity MILP (`session.build`) solved with
  `solve_parity_milp`: `obj__L` (exact objective of the rounded incumbent), `bound__L`,
  `grb_status__L` (Gurobi status code, 2 = OPTIMAL), `solcount__L`; and the same MILP with the
  observable appended as one more parity row whose target is the opposite prediction:
  `obj_flip__L` (its optimum; nan without an optimum) and `flip_grb_status__L` (a flipped MILP
  without any solution stops the tool). `obj_flip - obj <= {tie}` marks a tie: both predictions
  are optimal and either may be returned. Trivial shots (no herald, zero syndrome) are solved too
  (objective 0, prediction 0, as the decoders return without a solve).

Labels: `naive_matching`, `marginal_matching`, `envelope_matching_default` (weights {default}),
`envelope_matching_alt` ({alt}), `envelope_mle_pauli`, `envelope_mle_remove_gates`,
`average_mle`.

### `<case>/meta.json`

`circuit`, `d`, `shots` (file, first), `problems` (per problem: `detectors`, `observable`,
`num_detectors`, `num_unfiltered_detectors`, `det_columns`, `obs_index`, `num_loss`,
`num_measurements`, `circuit_sha256` (problem circuit text), `circuit_without_loss_sha256`,
`dem_sha256` (`gauge_tolerant_dem` of the loss-free problem circuit)), `decoders` (per label: its
`problem` and `config`, the `DecoderConfig.to_dict()` table), `tables` (groups, items,
test_subset per table) and `stats` (row and pattern histograms, base-graph and edge counts,
average weight, and per-decoder output statistics: errors, Gurobi status histograms, ties,
`min_margin`).
"""


# --------------------------------------------------------------------------------------------


def generate(out: Path, sections: Sequence[str], run: Runner) -> None:
    for section in sections:
        t0 = time.perf_counter()
        MAKE[section](out, run)
        print(f"{section}: {time.perf_counter() - t0:.1f} s", flush=True)
    write_readme(out)
    write_manifest(out)


def check(out: Path, sections: Sequence[str], run: Runner) -> int:
    """Regenerate ``sections`` in a copy of ``out``; 1 if any file differs, else 0."""
    with tempfile.TemporaryDirectory(prefix="atomloss-fixtures-") as tmp:
        fresh = Path(tmp) / "fixtures"
        if out.is_dir():
            shutil.copytree(out, fresh)
        generate(fresh, sections, run)
        want, got = file_digests(out) if out.is_dir() else {}, file_digests(fresh)
    differ = sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))
    for rel in differ:
        state = "new" if rel not in want else "gone" if rel not in got else "differs"
        print(f"{state}: {rel}")
    print(f"{len(differ)} of {len(want.keys() | got.keys())} files differ")
    return 1 if differ else 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="fixture directory to (re)write")
    ap.add_argument("--sections", default=",".join(SECTIONS), help="comma-separated subset")
    ap.add_argument(
        "--jobs", type=int, default=min(32, os.cpu_count() or 1), help="worker processes"
    )
    ap.add_argument(
        "--check", action="store_true", help="regenerate in a temporary copy and compare"
    )
    args = ap.parse_args(argv)
    requested = [s for s in args.sections.split(",") if s]
    if not requested or any(s not in SECTIONS for s in requested):
        ap.error(f"--sections must be a non-empty subset of {','.join(SECTIONS)}")
    args.sections = [s for s in SECTIONS if s in requested]
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if "decoders" in args.sections and importlib.util.find_spec("gurobipy") is None:
        others = ",".join(s for s in args.sections if s != "decoders")
        hint = f"; to leave it out: --sections {others}" if others and not args.check else ""
        print(
            "error: the decoders section needs gurobipy (install the gurobi extra: uv sync "
            f"--extra gurobi){hint}",
            file=sys.stderr,
        )
        return 2
    check_prod_config()
    out = args.out.resolve()
    run = Runner(args.jobs)
    if args.check:
        return check(out, args.sections, run)
    generate(out, args.sections, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
