"""Normalization, TOML round trips, hashing, points expansion and the circuit spec."""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from atomloss.circuits.spec import CircuitSpec, NoiseRates
from atomloss.config import (
    AblationSpec,
    CodeSpec,
    Config,
    EnvelopeMLEConfig,
    NaiveMatchingConfig,
    Point,
    RuntimeSpec,
    SamplingSpec,
    StoppingSpec,
    SweepSpec,
    canonical_json,
    config_hash,
    decoder_hash,
    dump_toml,
    load_config,
    physics_hash,
    save_config,
)
from atomloss.config.enums import Basis, Experiment, Order, Side, Variant

# base() is MIDSWAP with the default fixed CNOT order, on which Envelope-MLE exceeds its pattern
# limit: loading it warns (tested in test_config_decoder_checks.py).
pytestmark = pytest.mark.filterwarnings(
    r"ignore:decoders\.\w+. Envelope-MLE on:atomloss.config.schema.ConfigWarning"
)

NOISE = {
    "reset": 0.5,
    "gate1": 0.4,
    "gate2": 0.6,
    "measure": 0.3,
    "idle_pauli": 0.2,
    "loss": 0.25,
    "idle_loss": 0.1,
    "herald_flip": 0.05,
}


def base() -> dict[str, Any]:
    return {
        "schema": "atomloss/1",
        "code": {"variant": "MIDSWAP"},
        "noise": dict(NOISE),
        "sweep": {"distances": [3, 5], "p": [0.01, 0.02]},
        "sampling": {"seed": 7},
        "decoders": {"mle": {"type": "envelope_mle"}},
    }


def full() -> dict[str, Any]:
    """A config that sets (almost) every field to a non-default value."""
    return {
        "schema": "atomloss/1",
        "meta": {
            "name": "full",
            "description": 'quotes " and \\ backslashes, unicode: λ',
            "tags": {"campaign": "test", "share": 0.5, "n": 3, "flag": True, "odd key": "x"},
        },
        "code": {
            "variant": "METEORSWAP",
            "experiment": "TRANSVERSAL_CNOT",
            "bases": ["Z", "X", "Z"],
            "rounds_per_distance": 2,
            "x_order": ["N0", "N3"],
            "z_order": ["Z0", "Z3"],
            "cnot_pairs": [[0, 1], [2, 1]],
            "refill": "UPON_MEASUREMENT",
        },
        "noise": dict(NOISE),
        "sweep": {"distances": [7, 3, 5], "p": [0.003, 1e-05, 0.0123456789]},
        "sampling": {
            "seed": 2**62 + 12345,
            "shots_per_pattern": 4,
            "block_patterns": 64,
            "patterns": {"type": "FIXED_POSITION", "positions": [17, 3]},
        },
        "stopping": {
            "min_errors": 100,
            "min_loops": 2,
            "first_loop_shots": 1000,
            "growth": 2.0,
            "max_loop_shots": 8000,
            "max_shots": 50000,
            "max_seconds": 3600.0,
        },
        "ablation": {
            "loss_on_data": False,
            "loss_on_ancilla": True,
            "exclude_boundary_loss": ["RIGHT", "UP"],
            "x_error_instead_of_depolarize": True,
            "noiseless_init": True,
            "noiseless_final_round": True,
            "pauli_free_sampling": True,
        },
        "decoders": {  # patch 1 is measured in X: its observable is X_1
            "mle": {
                "type": "envelope_mle",
                "envelope": "remove_gates",
                "detectors": ["X_1"],
                "observable": "X_1",
                "time_limit": 30.0,
                "mip_gap": 0.0,
                "work_limit": 5.0,
                "hard_timeout": 300.0,
                "gurobi_params": {"MIPFocus": 1, "Heuristics": 0.1, "LogFile": "g.log"},
            },
            "avg": {"type": "average_mle", "observable": "Z_0"},
            "em": {
                "type": "envelope_matching",
                "envelope": "pauli",
                "detectors": ["X_1"],
                "observable": "X_1",
                "scale": 1.25,
                "weights": {"d3": [0.2, 0.7], "d5": [0.15, 0.55]},
            },
            "marg": {"type": "marginal_matching", "detectors": ["X_1"], "observable": "X_1"},
            "naive": {"type": "naive_matching", "detectors": ["Z_2", "X_1"], "observable": "X_1"},
        },
        "runtime": {
            "workers": 16,
            "chunk_seconds": 5.0,
            "save_shots": True,
            "save_syndromes": True,
            "log_level": "DEBUG",
        },
    }


def reorder(obj: Any) -> Any:
    """The same document with every table's keys in reverse order."""
    if isinstance(obj, dict):
        return {k: reorder(obj[k]) for k in reversed(list(obj))}
    return obj


def variant(raw: dict[str, Any], key: str, value: Any) -> Config:
    raw = copy.deepcopy(raw)
    *parents, last = key.split(".")
    table = raw
    for name in parents:
        table = table.setdefault(name, {})
    table[last] = value
    return load_config(raw)


@pytest.fixture(params=["base", "full", "teleportation", "fixed_count"])
def cfg(request: pytest.FixtureRequest) -> Config:
    raw = full() if request.param == "full" else base()
    if request.param == "teleportation":
        raw["code"] = {"variant": "ROTATED", "experiment": "TELEPORTATION"}
    if request.param == "fixed_count":
        raw["sampling"]["patterns"] = {"type": "FIXED_COUNT", "count": 2}
    return load_config(raw)


# ---------------------------------------------------------------------------------------------
# to_dict / dump_toml round trips


def test_to_dict_round_trip(cfg: Config) -> None:
    data = cfg.to_dict()
    assert load_config(data) == cfg
    assert load_config(data).to_dict() == data


def test_to_dict_is_json_safe(cfg: Config) -> None:
    data = cfg.to_dict()
    assert json.loads(json.dumps(data, allow_nan=False)) == data  # no tuples, no NaN
    assert list(data) == [
        "schema",
        "meta",
        "code",
        "noise",
        "sweep",
        "sampling",
        "stopping",
        "ablation",
        "decoders",
        "runtime",
    ]


def test_dump_toml_round_trip(cfg: Config) -> None:
    text = dump_toml(cfg)
    assert load_config(tomllib.loads(text)) == cfg
    assert dump_toml(load_config(tomllib.loads(text))) == text


def test_dump_toml_layout() -> None:
    text = dump_toml(load_config(full()))
    assert text.startswith('schema = "atomloss/1"\n\n[meta]\n')
    assert "distances = [7, 3, 5]\n" in text
    assert "cnot_pairs = [[0, 1], [2, 1]]\n" in text
    assert "weights = { d3 = [0.2, 0.7], d5 = [0.15, 0.55] }\n" in text
    assert '"odd key" = "x"' in text
    assert "[decoders.mle]\n" in text and "[decoders]\n" not in text
    assert "p = [0.003, 1e-05, 0.0123456789]\n" in text


def test_save_config(tmp_path: Path) -> None:
    cfg = load_config(full())
    path = tmp_path / "sub" / "out.toml"
    save_config(cfg, path)
    assert load_config(path) == cfg
    assert path.read_text() == dump_toml(cfg)


def test_defaults_are_filled() -> None:
    data = load_config(base()).to_dict()
    assert data["stopping"] == {
        "min_errors": 300,
        "min_loops": 1,
        "first_loop_shots": 20000,
        "growth": 1.5,
        "max_loop_shots": 40000,
        "max_shots": 100_000_000,
        "max_seconds": 0.0,
    }
    assert data["sampling"] == {
        "seed": 7,
        "shots_per_pattern": 1,
        "block_patterns": 4096,
        "patterns": {"type": "BERNOULLI"},
    }
    assert data["code"] == {
        "variant": "MIDSWAP",
        "experiment": "MEMORY",
        "bases": ["Z"],
        "rounds_per_distance": 3,
        "x_order": ["N0"],
        "z_order": ["Z0"],
        "refill": "UPON_MEASUREMENT",
    }
    assert data["decoders"]["mle"] == {
        "type": "envelope_mle",
        "detectors": [],
        "observable": "",
        "envelope": "pauli",
        "time_limit": 60.0,
        "mip_gap": 0.0,
        "work_limit": 0.0,
        "hard_timeout": 0.0,
        "gurobi_params": {},
    }
    assert data["meta"] == {"name": "", "description": "", "tags": {}}
    assert data["runtime"]["log_level"] == "INFO"


def test_to_dict_omits_inapplicable_keys() -> None:
    teleport = variant(base(), "code", {"variant": "ROTATED", "experiment": "TELEPORTATION"})
    assert "bases" not in teleport.to_dict()["code"]
    assert "rounds_per_distance" not in teleport.to_dict()["code"]
    assert "cnot_pairs" not in teleport.to_dict()["code"]
    assert load_config(full()).to_dict()["code"]["cnot_pairs"] == [[0, 1], [2, 1]]
    patterns = load_config(full()).to_dict()["sampling"]["patterns"]
    assert patterns == {"type": "FIXED_POSITION", "positions": [3, 17]}


def test_enum_and_set_normalization() -> None:
    data = load_config(full()).to_dict()
    assert data["ablation"]["exclude_boundary_loss"] == ["UP", "RIGHT"]  # Side declaration order
    assert data["decoders"]["em"]["envelope"] == "pauli"
    assert data["code"]["bases"] == ["Z", "X", "Z"]


# ---------------------------------------------------------------------------------------------
# Hashing


def test_hash_format(cfg: Config) -> None:
    for value in (config_hash(cfg), physics_hash(cfg), decoder_hash(cfg, next(iter(cfg.decoders)))):
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", value)


def test_hash_is_pinned() -> None:
    """Guards accidental changes of the normalized form (bump the schema if this is intended)."""
    cfg = load_config(base())
    assert config_hash(cfg) == PINNED_CONFIG_HASH
    assert physics_hash(cfg) == PINNED_PHYSICS_HASH


def test_hash_stable_under_key_reordering() -> None:
    a, b = load_config(full()), load_config(reorder(full()))
    assert a == b
    assert config_hash(a) == config_hash(b) and physics_hash(a) == physics_hash(b)
    assert decoder_hash(a, "em") == decoder_hash(b, "em")


def test_hash_stable_under_equivalent_spellings() -> None:
    a = load_config(base())
    ints = base()
    ints["noise"] = {k: (1 if k == "gate2" else v) for k, v in NOISE.items()}
    floats = base()
    floats["noise"] = {k: (1.0 if k == "gate2" else v) for k, v in NOISE.items()}
    assert config_hash(load_config(ints)) == config_hash(load_config(floats))
    explicit = base()
    explicit["code"] = {"variant": "MIDSWAP", "bases": ["Z"], "x_order": ["N0"]}
    explicit["sampling"] = {"seed": 7, "patterns": {"type": "BERNOULLI"}, "block_patterns": 4096}
    assert config_hash(load_config(explicit)) == config_hash(a)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("meta.name", "renamed"),
        ("meta.description", "other"),
        ("meta.tags", {"campaign": "x"}),
        ("runtime.workers", 3),
        ("runtime.save_shots", True),
        ("runtime.log_level", "DEBUG"),
    ],
)
def test_hashes_ignore_meta_and_runtime(key: str, value: Any) -> None:
    a, b = load_config(base()), variant(base(), key, value)
    assert a != b
    assert config_hash(a) == config_hash(b)
    assert physics_hash(a) == physics_hash(b)
    assert decoder_hash(a, "mle") == decoder_hash(b, "mle")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("code.variant", "SWAP"),
        ("code.x_order", ["N0", "N3"]),
        ("code.rounds_per_distance", 2),
        ("code.bases", ["X"]),
        ("noise.loss", 0.3),
        ("noise.herald_flip", 0.0),
        ("ablation.noiseless_init", True),
        ("ablation.exclude_boundary_loss", ["UP"]),
        ("ablation.pauli_free_sampling", True),
        ("sampling.seed", 8),
        ("sampling.block_patterns", 512),
        ("sampling.shots_per_pattern", 2),
        ("sampling.patterns", {"type": "FIXED_COUNT", "count": 1}),
    ],
)
def test_physics_changes_change_all_hashes(key: str, value: Any) -> None:
    a, b = load_config(base()), variant(base(), key, value)
    assert physics_hash(a) != physics_hash(b)
    assert config_hash(a) != config_hash(b)
    assert decoder_hash(a, "mle") != decoder_hash(b, "mle")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sweep.p", [0.02, 0.01]),
        ("sweep.distances", [3]),
        ("stopping.min_errors", 10),
        ("stopping.max_seconds", 10.0),
        ("decoders.naive", {"type": "naive_matching"}),
    ],
)
def test_non_physics_changes_keep_physics_hash(key: str, value: Any) -> None:
    a, b = load_config(base()), variant(base(), key, value)
    assert physics_hash(a) == physics_hash(b)
    assert config_hash(a) != config_hash(b)
    assert decoder_hash(a, "mle") == decoder_hash(b, "mle")


def test_decoder_hash() -> None:
    raw = base()
    raw["decoders"]["naive"] = {"type": "naive_matching"}
    a = load_config(raw)
    b = variant(raw, "decoders.mle.mip_gap", 0.01)
    assert decoder_hash(a, "naive") == decoder_hash(b, "naive")
    assert decoder_hash(a, "mle") != decoder_hash(b, "mle")
    assert decoder_hash(a, "mle") != decoder_hash(a, "naive")
    with pytest.raises(KeyError, match="no decoder 'nope'"):
        decoder_hash(a, "nope")


def test_canonical_json() -> None:
    assert canonical_json({"b": [1, 0.1, 1e-05], "a": {"y": True, "x": None}}) == (
        '{"a":{"x":null,"y":true},"b":[1,0.1,1e-05]}'
    )
    assert canonical_json({"λ": Variant.MIDSWAP, "t": (1, 2)}) == '{"t":[1,2],"λ":"MIDSWAP"}'
    assert canonical_json(load_config(base()).decoders["mle"].gurobi_params) == "{}"  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


# ---------------------------------------------------------------------------------------------
# Points and circuit spec


def test_points_expansion() -> None:
    cfg = load_config(full())
    points = cfg.points()
    assert [(pt.d, pt.p_index) for pt in points] == [(d, i) for d in (7, 3, 5) for i in range(3)]
    assert [pt.p for pt in points[:3]] == [0.003, 1e-05, 0.0123456789]
    for pt in points:
        assert isinstance(pt, Point)
        assert pt.noise == NoiseRates.scaled(cfg.noise, pt.p)
        assert pt.noise.gate2 == pytest.approx(NOISE["gate2"] * pt.p)
        assert pt.noise.herald_flip == pytest.approx(NOISE["herald_flip"] * pt.p)
    assert points[0] == Point(7, 0.003, 0, NoiseRates.scaled(cfg.noise, 0.003))


def test_circuit_spec_defaults_match() -> None:
    cfg = variant(base(), "code.variant", "ROTATED")
    assert cfg.circuit_spec() == CircuitSpec(variant=Variant.ROTATED)


def test_circuit_spec_merges_code_and_ablation() -> None:
    spec = load_config(full()).circuit_spec()
    assert spec.variant is Variant.METEORSWAP
    assert spec.experiment is Experiment.TRANSVERSAL_CNOT
    assert spec.bases == (Basis.Z, Basis.X, Basis.Z)
    assert spec.rounds_per_distance == 2
    assert spec.x_order == (Order.N0, Order.N3) and spec.z_order == (Order.Z0, Order.Z3)
    assert spec.cnot_pairs == ((0, 1), (2, 1))
    assert spec.loss_on_data is False and spec.loss_on_ancilla is True
    assert spec.exclude_boundary_loss == frozenset({Side.UP, Side.RIGHT})
    assert spec.x_error_instead_of_depolarize and spec.noiseless_init
    assert spec.noiseless_final_round


def test_circuit_spec_teleportation() -> None:
    cfg = variant(base(), "code", {"variant": "ROTATED", "experiment": "TELEPORTATION"})
    spec = cfg.circuit_spec()
    assert spec.experiment is Experiment.TELEPORTATION
    assert spec.bases == (Basis.Z, Basis.X, Basis.Z)


# ---------------------------------------------------------------------------------------------
# Value-object behaviour


def test_frozen_hashable_picklable(cfg: Config) -> None:
    assert hash(cfg) == hash(load_config(cfg.to_dict()))
    assert pickle.loads(pickle.dumps(cfg)) == cfg
    assert copy.deepcopy(cfg) == cfg
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.sampling = SamplingSpec(seed=1)  # type: ignore[misc]
    with pytest.raises(TypeError):
        cfg.decoders["x"] = NaiveMatchingConfig()  # type: ignore[index]


def test_replace_runtime_keeps_hashes() -> None:
    cfg = load_config(base())
    other = dataclasses.replace(cfg, runtime=RuntimeSpec(workers=8))
    assert other.runtime.workers == 8
    assert config_hash(other) == config_hash(cfg)


def test_python_built_config_equals_loaded() -> None:
    built = Config(
        code=CodeSpec(variant=Variant.MIDSWAP),
        noise=NoiseRates(**NOISE),
        sweep=SweepSpec(distances=[3, 5], p=[0.01, 0.02]),  # type: ignore[arg-type]
        sampling=SamplingSpec(seed=7),
        ablation=AblationSpec(exclude_boundary_loss={Side.UP}),  # type: ignore[arg-type]
        decoders={"mle": EnvelopeMLEConfig()},
    )
    assert built == variant(base(), "ablation.exclude_boundary_loss", ["UP"])
    assert isinstance(built.sweep.distances, tuple)
    assert isinstance(built.ablation.exclude_boundary_loss, frozenset)


PINNED_CONFIG_HASH = "sha256:3904309a23fc9c401207e3298d355fbe11a61bcd0badf81ad4e0c2b89af8a10e"
PINNED_PHYSICS_HASH = "sha256:531298ff829db4c66d9e05178d46ff84711b2ea6fa07b8a84165ff3c4e6744d1"


# ---------------------------------------------------------------------------------------------
# Equal configs hash equally, however they were spelled or built


def test_python_built_ints_hash_like_loaded_floats() -> None:
    built = Config(
        code=CodeSpec(variant=Variant.MIDSWAP),
        noise=NoiseRates(**dict.fromkeys(NOISE, 1)),  # type: ignore[arg-type]
        sweep=SweepSpec(distances=(3, 5), p=(0.01, 0.02)),
        sampling=SamplingSpec(seed=7),
        stopping=StoppingSpec(growth=2, max_seconds=0),  # type: ignore[arg-type]
        decoders={"mle": EnvelopeMLEConfig(time_limit=60, mip_gap=0, work_limit=0)},  # type: ignore[arg-type]
    )
    raw = base()
    raw["noise"] = dict.fromkeys(NOISE, 1.0)
    raw["stopping"] = {"growth": 2.0, "max_seconds": 0.0}
    raw["decoders"]["mle"].update(time_limit=60.0, mip_gap=0.0)
    loaded = load_config(raw)
    assert built == loaded
    assert config_hash(built) == config_hash(loaded)
    assert physics_hash(built) == physics_hash(loaded)
    assert type(built.noise.loss) is float and type(built.stopping.growth) is float
    assert type(built.decoders["mle"].time_limit) is float  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("key", "value"),
    [("noise.idle_loss", -0.0), ("stopping.max_seconds", -0.0), ("decoders.mle.work_limit", -0.0)],
)
def test_negative_zero_hashes_like_zero(key: str, value: float) -> None:
    zero = variant(base(), key, 0.0)
    neg = variant(base(), key, value)
    assert config_hash(neg) == config_hash(zero)
    assert "-0.0" not in canonical_json(neg.to_dict())


def test_detector_order_does_not_change_hashes() -> None:
    a = variant(base(), "decoders.mle.detectors", ["Z_0", "X_0"])
    b = variant(base(), "decoders.mle.detectors", ["X_0", "Z_0"])
    assert a == b and config_hash(a) == config_hash(b)
    assert decoder_hash(a, "mle") == decoder_hash(b, "mle")
