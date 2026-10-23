"""Readers of the regression fixtures in ``tests/fixtures/golden``, shared by the golden tests.

The file formats are documented in ``tests/fixtures/golden/README.md`` (written by
``tools/make_fixtures.py``). Circuits are always rebuilt from the stored spec and full-precision
noise, so every comparison against the fixtures can be exact.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import DECODER_CONFIGS, DecoderConfig
from atomloss.config.enums import DecoderType, Side
from atomloss.config.loader import build_section
from atomloss.decoders.problem import LossProblem
from atomloss.loss import ShotBatch

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "golden"
DECODERS = GOLDEN / "decoders"
SECTIONS = ("circuits", "loss", "regen", "shots", "decoders")
CASES = (  # decoders/ cases
    "midswap_mem_alt_d3_prod",
    "swap_mem_alt_d3_prod",
    "meteor_mem_fixed_d3_prod",
    "midswap_mem_alt_d5_prod",
    "toric_midswap_mem_alt_d4_prod",
    "midswap_cnot_alt_d3_prod",
)
PROBLEMS = ("mle", "matching")
MILP_LABELS = ("envelope_mle_pauli", "envelope_mle_remove_gates", "average_mle")
GRB_OPTIMAL = 2  # Gurobi status code of a proven optimum
TIE_TOLERANCE = 1e-6  # obj_flip - obj <= this: both predictions are optimal

Key = tuple[tuple[int, ...], bool]


def sha256_text(obj: object) -> str:
    """sha256 of ``str(obj)`` (circuits, DEMs)."""
    return hashlib.sha256(str(obj).encode()).hexdigest()


def spec_from_json(raw: Mapping[str, Any]) -> CircuitSpec:
    """CircuitSpec from the fixture JSON (strict conversion of the config loader)."""
    return build_section(CircuitSpec, raw, ("spec",))


def spec_to_json(spec: CircuitSpec) -> dict[str, Any]:
    """Inverse of ``spec_from_json`` (``exclude_boundary_loss`` in Side declaration order)."""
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


@cache
def manifest() -> dict[str, Any]:
    return json.loads((GOLDEN / "manifest.json").read_text())


@cache
def index() -> dict[str, dict[str, Any]]:
    """Circuit index entries by case name."""
    entries = json.loads((GOLDEN / "circuits" / "index.json").read_text())
    return {e["name"]: e for e in entries}


def build_entry(entry: Mapping[str, Any]) -> CircuitBundle:
    return build_circuit(
        spec_from_json(entry["spec"]), int(entry["d"]), NoiseRates(**entry["noise"])
    )


@cache
def bundle(name: str) -> CircuitBundle:
    """The full-precision circuit of fixture case ``name``."""
    return build_entry(index()[name])


def section_names(section: str, suffix: str = ".json") -> list[str]:
    """Stems of the ``suffix`` files of a fixture section (empty when the section is absent)."""
    folder = GOLDEN / section
    if not folder.is_dir():
        return []
    return sorted(p.name.removesuffix(suffix) for p in folder.glob(f"*{suffix}"))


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


@cache
def stored_batch(name: str) -> ShotBatch:
    return load_batch(GOLDEN / "shots" / f"{name}.npz")


def unpack(packed: np.ndarray, count: int) -> np.ndarray:
    """bool [count, rows] from shot-packed uint8 [rows, ceil(count / 8)]."""
    return np.unpackbits(packed, axis=1, count=count, bitorder="little").T.astype(np.bool_)


# --------------------------------------------------------------------------------------------
# decoders/
# --------------------------------------------------------------------------------------------


@cache
def meta(case: str) -> dict[str, Any]:
    return json.loads((DECODERS / case / "meta.json").read_text())


@cache
def problem(case: str, name: str) -> LossProblem:
    info = meta(case)["problems"][name]
    return LossProblem.build(bundle(meta(case)["circuit"]), info["detectors"], info["observable"])


def decoder_config(case: str, label: str) -> DecoderConfig:
    """The stored ``DecoderConfig.to_dict()`` table of decoder ``label``, parsed."""
    raw = meta(case)["decoders"][label]["config"]
    cls = DECODER_CONFIGS[DecoderType(raw["type"])]
    return build_section(cls, raw, ("decoders", label))


def decoder_shots(case: str) -> np.ndarray:
    """Batch indices of the shots the stored outputs cover."""
    return np.arange(meta(case)["shots"]["first"], dtype=np.int64)


def case_batch(case: str) -> ShotBatch:
    return stored_batch(meta(case)["circuit"])


@cache
def outputs(case: str) -> dict[str, np.ndarray]:
    with np.load(DECODERS / case / "outputs.npz") as data:
        return {k: data[k] for k in data.files}


@dataclass(frozen=True, slots=True)
class Table:
    """A grouped hyperedge table (README: decoders/, hyperedge tables)."""

    arrays: dict[str, np.ndarray]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.arrays[name]

    @property
    def num_items(self) -> int:
        return int(self.arrays["obs"].shape[0])

    def item_dets(self, i: int) -> tuple[int, ...]:
        ptr = self.arrays["item_ptr"]
        return tuple(self.arrays["dets"][ptr[i] : ptr[i + 1]].tolist())

    def groups(self) -> Iterator[tuple[int, range]]:
        ptr = self.arrays["group_ptr"]
        for g, gid in enumerate(self.arrays["group"].tolist()):
            yield gid, range(int(ptr[g]), int(ptr[g + 1]))

    def keys(self, items: range) -> list[Key]:
        return [(self.item_dets(i), bool(self.arrays["obs"][i])) for i in items]

    def by_group(self, *columns: str) -> dict[int, list[tuple[Key, tuple[Any, ...]]]]:
        """group id -> [((detectors, observable), (column values...))] in stored order."""
        values = [self.arrays[c].tolist() for c in columns]
        return {
            gid: [
                (key, tuple(v[i] for v in values))
                for key, i in zip(self.keys(items), items, strict=True)
            ]
            for gid, items in self.groups()
        }


@cache
def table(case: str, problem_name: str, name: str) -> Table:
    with np.load(DECODERS / case / problem_name / f"{name}.npz") as data:
        return Table({k: data[k] for k in data.files})


def table_subset(case: str, path: str) -> list[int] | None:
    """The recommended subset of groups of table ``path`` (None: all groups)."""
    return meta(case)["tables"][path]["test_subset"]
