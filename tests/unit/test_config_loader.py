"""Strict loading of atomloss/1 configs: unknown keys, types, required keys, cross-field rules."""

from __future__ import annotations

import copy
import pickle
import warnings
from pathlib import Path
from typing import Any

import pytest

from atomloss.config import (
    CodeSpec,
    ConfigError,
    ConfigWarning,
    EnvelopeMatchingConfig,
    EnvelopeMLEConfig,
    PatternSpec,
    load_config,
)
from atomloss.config.enums import (
    Basis,
    DecoderType,
    Envelope,
    Experiment,
    Order,
    PatternType,
    Side,
    Variant,
)

# base() is MIDSWAP with the default fixed CNOT order, on which Envelope-MLE exceeds its pattern
# limit: loading it warns (tested in test_config_decoder_checks.py).
pytestmark = pytest.mark.filterwarnings(
    r"ignore:decoders\.mle. Envelope-MLE on:atomloss.config.schema.ConfigWarning"
)

NOISE_FIELDS = (
    "reset",
    "gate1",
    "gate2",
    "measure",
    "idle_pauli",
    "loss",
    "idle_loss",
    "herald_flip",
)


def base() -> dict[str, Any]:
    """A minimal valid config dict."""
    return {
        "schema": "atomloss/1",
        "code": {"variant": "MIDSWAP"},
        "noise": dict.fromkeys(NOISE_FIELDS, 0.5),
        "sweep": {"distances": [3, 5], "p": [0.01, 0.02]},
        "sampling": {"seed": 7},
        "decoders": {"mle": {"type": "envelope_mle"}},
    }


def put(raw: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    """Set dotted ``key`` in ``raw`` (creating tables) and return ``raw``."""
    *parents, last = key.split(".")
    table = raw
    for name in parents:
        table = table.setdefault(name, {})
    table[last] = value
    return raw


def drop(raw: dict[str, Any], key: str) -> dict[str, Any]:
    *parents, last = key.split(".")
    table = raw
    for name in parents:
        table = table[name]
    del table[last]
    return raw


def error(raw: dict[str, Any]) -> ConfigError:
    with pytest.raises(ConfigError) as info:
        load_config(raw)
    return info.value


def assert_error(raw: dict[str, Any], key: str, fragment: str = "") -> None:
    err = error(raw)
    assert err.key == key, str(err)
    assert fragment in str(err), str(err)
    assert str(err).startswith(f"{key}: ")


def cnot() -> dict[str, Any]:
    raw = put(base(), "code.experiment", "TRANSVERSAL_CNOT")
    raw["decoders"]["mle"]["observable"] = "Z_1"
    return raw


def teleportation() -> dict[str, Any]:
    raw = base()
    raw["code"] = {"variant": "ROTATED", "experiment": "TELEPORTATION"}
    return raw


# ---------------------------------------------------------------------------------------------
# Basics


def test_minimal_config_defaults() -> None:
    cfg = load_config(base())
    assert cfg.code.variant is Variant.MIDSWAP
    assert cfg.code.experiment is Experiment.MEMORY
    assert cfg.code.bases == (Basis.Z,)
    assert cfg.code.x_order == (Order.N0,) and cfg.code.z_order == (Order.Z0,)
    assert cfg.sampling.shots_per_pattern == 1 and cfg.sampling.block_patterns == 4096
    assert cfg.sampling.patterns == PatternSpec()
    assert cfg.stopping.first_loop_shots == 20000 and cfg.stopping.max_shots == 100_000_000
    assert cfg.ablation.exclude_boundary_loss == frozenset()
    assert cfg.runtime.workers == 0 and cfg.runtime.log_level == "INFO"
    assert cfg.meta.name == ""
    mle = cfg.decoders["mle"]
    assert isinstance(mle, EnvelopeMLEConfig)
    assert mle.envelope is Envelope.PAULI and mle.time_limit == 60.0 and mle.mip_gap == 0.01


def test_lists_become_tuples() -> None:
    raw = put(base(), "code.x_order", ["N0", "N3"])
    put(raw, "decoders.mle.detectors", ["Z_0"])
    cfg = load_config(raw)
    assert cfg.sweep.distances == (3, 5) and isinstance(cfg.sweep.distances, tuple)
    assert cfg.sweep.p == (0.01, 0.02) and isinstance(cfg.sweep.p, tuple)
    assert cfg.code.x_order == (Order.N0, Order.N3)
    assert cfg.decoders["mle"].detectors == ("Z_0",)


def test_decoder_order_is_kept() -> None:
    raw = base()
    raw["decoders"] = {
        "zeta": {"type": "naive_matching"},
        "alpha": {"type": "marginal_matching"},
        "mid": {"type": "average_mle"},
    }
    assert list(load_config(raw).decoders) == ["zeta", "alpha", "mid"]


def test_config_error_attributes() -> None:
    err = error(put(base(), "decoders.mle.timelimit", 5.0))
    assert isinstance(err, ValueError)
    assert err.path == ("decoders", "mle", "timelimit")
    assert err.key == "decoders.mle.timelimit"
    assert err.reason.startswith("unknown key")
    clone = pickle.loads(pickle.dumps(err))
    assert str(clone) == str(err) and clone.path == err.path
    assert str(ConfigError("whole file")) == "whole file"
    assert ConfigError("x", "a.b").path == ("a", "b")


# ---------------------------------------------------------------------------------------------
# Unknown keys at every level, with suggestions


@pytest.mark.parametrize(
    ("key", "expected", "suggestion"),
    [
        ("codee", "codee", "code"),
        ("code.varient", "code.varient", "variant"),
        ("noise.gate_2", "noise.gate_2", "gate2"),
        ("sweep.distance", "sweep.distance", "distances"),
        ("sampling.sed", "sampling.sed", "seed"),
        ("sampling.patterns.typ", "sampling.patterns.typ", "type"),
        ("stopping.min_error", "stopping.min_error", "min_errors"),
        ("ablation.loss_on_dat", "ablation.loss_on_dat", "loss_on_data"),
        ("runtime.worker", "runtime.worker", "workers"),
        ("meta.nme", "meta.nme", "name"),
        ("decoders.mle.timelimit", "decoders.mle.timelimit", "time_limit"),
        ("decoders.mle.Envelope", "decoders.mle.Envelope", "envelope"),
    ],
)
def test_unknown_key_with_suggestion(key: str, expected: str, suggestion: str) -> None:
    err = error(put(base(), key, 1))
    assert err.key == expected
    assert err.reason == f"unknown key; did you mean {suggestion!r}?"


def test_unknown_key_message_format() -> None:
    err = error(put(base(), "decoders.mle.timelimit", 60.0))
    assert str(err) == "decoders.mle.timelimit: unknown key; did you mean 'time_limit'?"


def test_unknown_key_without_suggestion() -> None:
    err = error(put(base(), "stopping.zzz_qqq", 1))
    assert err.key == "stopping.zzz_qqq" and "did you mean" not in str(err)


def test_key_of_another_decoder_type() -> None:
    raw = base()
    raw["decoders"]["avg"] = {"type": "average_mle", "envelope": "pauli"}
    assert_error(raw, "decoders.avg.envelope", "unknown key for type 'average_mle'")


def test_tags_accept_any_key() -> None:
    raw = put(base(), "meta.tags", {"campaign": "x", "pauli_share": 0.5, "n": 3, "ok": True})
    tags = load_config(raw).meta.tags
    assert tags == {"campaign": "x", "pauli_share": 0.5, "n": 3, "ok": True}


# ---------------------------------------------------------------------------------------------
# Scalar types


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sampling.seed", True),
        ("sampling.seed", 7.0),
        ("sampling.seed", "7"),
        ("stopping.min_errors", False),
        ("runtime.workers", True),
        ("code.rounds_per_distance", 3.0),
    ],
)
def test_int_fields_reject_bool_float_and_str(key: str, value: Any) -> None:
    assert_error(put(base(), key, value), key, "expected an integer")


def test_int_list_rejects_bool() -> None:
    assert_error(put(base(), "sweep.distances", [3, True]), "sweep.distances[1]", "integer")


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_float_fields_reject_non_numbers(value: Any) -> None:
    assert_error(put(base(), "noise.gate1", value), "noise.gate1", "expected a number")


def test_float_fields_accept_int() -> None:
    raw = put(base(), "noise.reset", 1)
    put(raw, "stopping.growth", 2)
    cfg = load_config(raw)
    assert cfg.noise.reset == 1.0 and type(cfg.noise.reset) is float
    assert cfg.stopping.growth == 2.0 and type(cfg.stopping.growth) is float


@pytest.mark.parametrize(
    ("key", "value", "where"),
    [
        ("noise.gate1", float("nan"), "noise.gate1"),
        ("noise.loss", float("inf"), "noise.loss"),
        ("sweep.p", [0.01, float("nan")], "sweep.p[1]"),
        ("decoders.mle.time_limit", float("inf"), "decoders.mle.time_limit"),
        ("stopping.max_seconds", float("-inf"), "stopping.max_seconds"),
        ("meta.tags", {"x": float("nan")}, "meta.tags.x"),
    ],
)
def test_nan_and_inf_rejected(key: str, value: Any, where: str) -> None:
    assert_error(put(base(), key, value), where, "finite")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("code.variant", 3),
        ("decoders.mle.observable", 1),
        ("runtime.log_level", 10),
        ("ablation.noiseless_init", 1),
        ("ablation.loss_on_data", "true"),
    ],
)
def test_wrong_scalar_types(key: str, value: Any) -> None:
    assert_error(put(base(), key, value), key, "expected")


@pytest.mark.parametrize(
    ("key", "value", "where"),
    [
        ("code", "MIDSWAP", "code"),
        ("sampling.patterns", "BERNOULLI", "sampling.patterns"),
        ("decoders.mle", "envelope_mle", "decoders.mle"),
        ("decoders.mle.detectors", "Z_0", "decoders.mle.detectors"),
        ("sweep.p", [[0.01]], "sweep.p[0]"),
        ("decoders.mle.gurobi_params", {"Threads": [1]}, "decoders.mle.gurobi_params.Threads"),
        ("meta.tags", {"nested": {"a": 1}}, "meta.tags.nested"),
    ],
)
def test_wrong_container_types(key: str, value: Any, where: str) -> None:
    err = error(put(base(), key, value))
    assert err.key == where, str(err)


# ---------------------------------------------------------------------------------------------
# Enums: exact names (values for DecoderType / Envelope)


@pytest.mark.parametrize(
    ("key", "value", "suggestion"),
    [
        ("code.variant", "midswap", "MIDSWAP"),
        ("code.variant", "MID_SWAP", "MIDSWAP"),
        ("code.experiment", "TELEPORT", "TELEPORTATION"),
        ("code.bases", ["z"], "Z"),
        ("code.x_order", ["n0"], "N0"),
        ("ablation.exclude_boundary_loss", ["up"], "UP"),
        ("sampling.patterns.type", "bernoulli", "BERNOULLI"),
        ("decoders.mle.type", "ENVELOPE_MLE", "envelope_mle"),
        ("decoders.mle.envelope", "PAULI", "pauli"),
        ("decoders.mle.envelope", "remove_gate", "remove_gates"),
    ],
)
def test_enum_values_are_exact(key: str, value: Any, suggestion: str) -> None:
    err = error(put(base(), key, value))
    assert err.key.split("[")[0] == key, str(err)
    assert f"did you mean {suggestion!r}?" in err.reason


def test_unknown_enum_names_rejected() -> None:
    assert_error(put(base(), "decoders.mle.envelope", "erasure"), "decoders.mle.envelope")
    assert_error(put(base(), "decoders.mle.type", "milp"), "decoders.mle.type")
    assert_error(put(base(), "code.variant", "HEXAGONAL"), "code.variant", "unknown Variant")
    assert_error(put(base(), "code.refill", "AFTER_ROUND"), "code.refill", "UPON_MEASUREMENT")


def test_enum_tokens_load() -> None:
    raw = base()
    raw["code"] = {"variant": "TORIC_MIDSWAP", "bases": ["X"], "z_order": ["Z3", "Z0"]}
    raw["sweep"]["distances"] = [4, 6]
    raw["ablation"] = {"exclude_boundary_loss": ["LEFT", "UP"]}
    raw["decoders"] = {
        "em": {"type": "envelope_matching", "envelope": "pauli", "detectors": ["X_0"]},
        "mle": {"type": "envelope_mle", "envelope": "remove_gates"},
    }
    put(raw, "sampling.patterns.type", "BERNOULLI")
    cfg = load_config(raw)
    assert cfg.code.variant is Variant.TORIC_MIDSWAP and cfg.code.bases == (Basis.X,)
    assert cfg.code.z_order == (Order.Z3, Order.Z0)
    assert cfg.ablation.exclude_boundary_loss == frozenset({Side.LEFT, Side.UP})
    assert cfg.decoders["em"].type is DecoderType.ENVELOPE_MATCHING
    assert cfg.decoders["em"].envelope is Envelope.PAULI  # type: ignore[union-attr]
    assert cfg.decoders["mle"].envelope is Envelope.REMOVE_GATES  # type: ignore[union-attr]


# ---------------------------------------------------------------------------------------------
# Required keys, schema, files


@pytest.mark.parametrize(
    "key",
    [
        "code.variant",
        "sweep.distances",
        "sweep.p",
        "sampling.seed",
        "noise.herald_flip",
        "decoders.mle.type",
    ],
)
def test_missing_required_key(key: str) -> None:
    assert_error(drop(base(), key), key, "missing required key")


def test_missing_sections() -> None:
    assert_error(drop(base(), "sampling"), "sampling.seed", "missing required key")
    assert_error(drop(base(), "code"), "code.variant", "missing required key")
    err = error(drop(base(), "noise"))
    assert err.key == "noise" and "missing required keys: reset, gate1" in err.reason
    assert_error(drop(base(), "decoders"), "decoders", "at least one")
    assert_error(put(base(), "decoders", {}), "decoders", "at least one")


def test_schema_key() -> None:
    assert_error(drop(base(), "schema"), "schema", "missing required key")
    assert_error(put(base(), "schema", "atomloss/2"), "schema", "unsupported schema")


def test_load_from_file(tmp_path: Path) -> None:
    path = tmp_path / "my_run.toml"
    path.write_text(
        'schema = "atomloss/1"\n[code]\nvariant = "ROTATED"\n'
        "[noise]\n" + "".join(f"{k} = 0.5\n" for k in NOISE_FIELDS) + "[sweep]\n"
        "distances = [3]\np = [0.01]\n[sampling]\nseed = 1\n"
        '[decoders.naive]\ntype = "naive_matching"\n'
    )
    cfg = load_config(path)
    assert cfg.meta.name == "my_run"
    assert load_config(str(path)) == cfg
    named = path.with_name("other.toml")
    named.write_text(path.read_text().replace("[code]", '[meta]\nname = "kept"\n[code]'))
    assert load_config(named).meta.name == "kept"
    assert load_config(base()).meta.name == ""  # dicts get no file-name default


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("schema = \n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)


# ---------------------------------------------------------------------------------------------
# Field validation (__post_init__ errors carry the key path)


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("code.rounds_per_distance", 0, ">= 1"),
        ("code.x_order", [], "non-empty"),
        ("code.bases", ["Z", "Z"], "exactly one basis"),
        ("code.bases", [], "non-empty"),
        ("sweep.distances", [], "non-empty"),
        ("sweep.distances", [3, 3], "unique"),
        ("sweep.distances", [1], ">= 3"),
        ("sweep.p", [0.01, 0.01], "unique"),
        ("sweep.p", [0.0], "> 0"),
        ("sweep.p", [-0.01], "> 0"),
        ("sweep.p", [0.51], "<= 0.5"),
        ("sampling.seed", -1, ">= 0"),
        ("sampling.seed", 2**63, "< 2**63"),
        ("sampling.shots_per_pattern", 0, ">= 1"),
        ("sampling.block_patterns", 0, ">= 1"),
        ("stopping.min_errors", -1, ">= 0"),
        ("stopping.min_loops", 0, ">= 1"),
        ("stopping.first_loop_shots", 0, ">= 1"),
        ("stopping.growth", 0.9, ">= 1"),
        ("stopping.max_loop_shots", 0, ">= 1"),
        ("stopping.max_shots", 0, ">= 1"),
        ("stopping.max_seconds", -1.0, ">= 0"),
        ("runtime.workers", -1, ">= 0"),
        ("runtime.chunk_seconds", 0.0, "> 0"),
        ("runtime.log_level", "info", "INFO"),
        ("ablation.exclude_boundary_loss", ["UP", "UP"], "unique"),
        ("decoders.mle.time_limit", 0.0, "> 0"),
        ("decoders.mle.mip_gap", 1.0, "mip_gap < 1"),
        ("decoders.mle.mip_gap", -0.01, "0 <= mip_gap"),
        ("decoders.mle.work_limit", -1.0, ">= 0"),
        ("decoders.mle.hard_timeout", -1.0, ">= 0"),
        ("decoders.mle.detectors", ["Z_0", "Z_0"], "unique"),
        ("decoders.mle.gurobi_params", {"MIPFocus": True}, "expected"),
    ],
)
def test_field_rules(key: str, value: Any, fragment: str) -> None:
    err = error(put(base(), key, value))
    assert err.key.split("[")[0].startswith(key), str(err)
    assert fragment in err.reason, str(err)


def test_field_rule_boundaries_pass() -> None:
    raw = base()
    put(raw, "sampling.seed", 2**63 - 1)
    put(raw, "sampling.block_patterns", 1)
    put(raw, "stopping.growth", 1.0)
    put(raw, "stopping.max_loop_shots", 1000)  # a first loop above the cap is fine
    put(raw, "stopping.min_errors", 0)
    put(raw, "decoders.mle.mip_gap", 0.0)
    put(raw, "decoders.mle.gurobi_params", {"MIPFocus": 1, "Heuristics": 0.2, "Method": "x"})
    put(raw, "sweep.p", [0.5])
    put(raw, "noise", dict.fromkeys(NOISE_FIELDS, 1.0))
    cfg = load_config(raw)
    assert cfg.decoders["mle"].gurobi_params == {  # type: ignore[union-attr]
        "MIPFocus": 1,
        "Heuristics": 0.2,
        "Method": "x",
    }


def test_empty_detector_tag_rejected() -> None:
    assert_error(put(base(), "decoders.mle.detectors", ["Z_0", ""]), "decoders.mle.detectors[1]")


@pytest.mark.parametrize("label", ["MLE", "1mle", "m-le", "_mle", "m le"])
def test_decoder_label_rules(label: str) -> None:
    raw = base()
    raw["decoders"] = {label: {"type": "naive_matching"}}
    assert_error(raw, f"decoders.{label}", "invalid label")


def test_decoder_label_ok() -> None:
    raw = base()
    raw["decoders"] = {"m2_x": {"type": "naive_matching"}}
    assert list(load_config(raw).decoders) == ["m2_x"]


# ---------------------------------------------------------------------------------------------
# Cross-field rules


def test_noise_multipliers_non_negative_and_not_all_zero() -> None:
    assert_error(put(base(), "noise.loss", -0.1), "noise.loss", ">= 0")
    assert_error(put(base(), "noise", dict.fromkeys(NOISE_FIELDS, 0.0)), "noise", "at least one")
    only_loss = dict.fromkeys(NOISE_FIELDS, 0.0) | {"loss": 1.0}
    matching = put(base(), "decoders", {"naive": {"type": "naive_matching"}})  # MILP needs Pauli
    assert load_config(put(matching, "noise", only_loss)).noise.loss == 1.0


@pytest.mark.parametrize("name", NOISE_FIELDS)
def test_noise_times_max_p_at_most_half(name: str) -> None:
    raw = put(base(), f"noise.{name}", 26.0)  # 26 * max(p) = 0.52
    if name in ("reset", "measure"):  # 1.5 * 0.52 > 0.75 is reported first
        assert_error(raw, f"noise.{name}", f"1.5 * max(p) * {name} = 0.78 exceeds 0.75")
    else:
        assert_error(raw, f"noise.{name}", f"max(p) * {name} = 0.52 exceeds 0.5")
    load_config(put(base(), f"noise.{name}", 25.0))  # exactly 0.5 is fine


def test_noise_check_uses_max_p_not_first_p() -> None:
    raw = put(base(), "sweep.p", [0.01, 0.3])
    put(raw, "noise.reset", 2.0)
    assert_error(raw, "noise.reset", "1.5 * max(p) * reset = 0.9 exceeds 0.75")


@pytest.mark.parametrize(
    ("variant", "distances", "ok"),
    [
        ("ROTATED", [3, 5, 7, 9, 11], True),
        ("METEOR", [4], False),
        ("SWAP", [3, 6], False),
        ("TORIC_MIDSWAP", [4, 6, 8], True),
        ("TORIC_MIDSWAP", [5], False),
        ("TORIC_MIDSWAP", [2], False),
    ],
)
def test_distance_parity(variant: str, distances: list[int], ok: bool) -> None:
    raw = put(base(), "code.variant", variant)
    put(raw, "sweep.distances", distances)
    if ok:
        assert load_config(raw).sweep.distances == tuple(distances)
    else:
        err = error(raw)
        assert err.key.startswith("sweep.distances"), str(err)


def test_transversal_cnot_defaults_and_observable_rule() -> None:
    cfg = load_config(cnot())
    assert cfg.code.bases == (Basis.Z, Basis.Z) and cfg.code.cnot_pairs == ((0, 1),)
    assert cfg.code.num_patches == 2
    raw = cnot()
    raw["decoders"]["naive"] = {"type": "naive_matching", "detectors": ["Z_1"]}
    assert_error(raw, "decoders.naive.observable", "TRANSVERSAL_CNOT")


@pytest.mark.parametrize(
    ("key", "value", "fragment"),
    [
        ("code.bases", ["Z"], "at least 2"),
        ("code.cnot_pairs", [], "at least one"),
        ("code.cnot_pairs", [[0, 2]], "[0, 2)"),
        ("code.cnot_pairs", [[-1, 0]], "[0, 2)"),
        ("code.cnot_pairs", [[1, 1]], "single patch"),
        ("code.cnot_pairs[0]", [[0, 1, 1]], "2 items"),
        ("code.cnot_pairs[0][1]", [[0, True]], "integer"),
    ],
)
def test_transversal_cnot_rules(key: str, value: Any, fragment: str) -> None:
    assert_error(put(cnot(), "code.cnot_pairs" if "[" in key else key, value), key, fragment)


def test_transversal_cnot_three_patches() -> None:
    raw = put(cnot(), "code.bases", ["Z", "X", "Z"])
    put(raw, "code.cnot_pairs", [[0, 1], [2, 1]])
    put(raw, "decoders.mle.observable", "X_1")  # patch 1 is measured in X
    cfg = load_config(raw)
    assert cfg.code.num_patches == 3 and cfg.code.cnot_pairs == ((0, 1), (2, 1))


@pytest.mark.parametrize("experiment", ["MEMORY", "TELEPORTATION"])
def test_cnot_pairs_only_for_transversal_cnot(experiment: str) -> None:
    raw = teleportation() if experiment == "TELEPORTATION" else base()
    put(raw, "code.cnot_pairs", [[0, 1]])  # even the default value
    assert_error(raw, "code.cnot_pairs", "only allowed for experiment TRANSVERSAL_CNOT")


def test_teleportation_fixes_bases_and_rounds() -> None:
    cfg = load_config(teleportation())
    assert cfg.code.bases == (Basis.Z, Basis.X, Basis.Z) and cfg.code.num_patches == 3
    assert cfg.code.rounds(5) == 5
    assert_error(put(teleportation(), "code.bases", ["Z", "X", "Z"]), "code.bases", "fixes")
    assert_error(put(teleportation(), "code.bases", ["Z"]), "code.bases", "fixes")
    err = error(put(teleportation(), "code.rounds_per_distance", 3))
    assert err.key == "code.rounds_per_distance" and "d cycles" in err.reason


def test_memory_rounds() -> None:
    cfg = load_config(put(base(), "code.rounds_per_distance", 2))
    assert cfg.code.rounds(5) == 10


def test_herald_flip_without_loss_warns() -> None:
    noise = dict.fromkeys(NOISE_FIELDS, 0.5) | {"loss": 0.0, "idle_loss": 0.0}
    with pytest.warns(ConfigWarning, match="herald_flip"):
        load_config(put(base(), "noise", noise))
    alternating = put(put(base(), "code.x_order", ["N0", "N3"]), "code.z_order", ["Z0", "Z3"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_config(alternating)  # (base() itself warns: Envelope-MLE with a fixed order)
        load_config(put(base(), "noise", noise | {"herald_flip": 0.0}))
        load_config(put(alternating, "noise", noise | {"idle_loss": 0.1}))


# ---------------------------------------------------------------------------------------------
# Loss patterns


def test_pattern_types() -> None:
    cfg = load_config(put(base(), "sampling.patterns", {"type": "FIXED_COUNT", "count": 3}))
    assert cfg.sampling.patterns == PatternSpec(type=PatternType.FIXED_COUNT, count=3)
    raw = put(base(), "sampling.patterns", {"type": "FIXED_POSITION", "positions": [9, 2, 4]})
    assert load_config(raw).sampling.patterns.positions == (2, 4, 9)


@pytest.mark.parametrize(
    ("patterns", "key", "fragment"),
    [
        ({"type": "FIXED_COUNT"}, "count", "required for FIXED_COUNT"),
        ({"type": "FIXED_COUNT", "count": 0}, "count", "required for FIXED_COUNT"),
        ({"type": "FIXED_POSITION"}, "positions", "required for FIXED_POSITION"),
        ({"type": "FIXED_POSITION", "positions": []}, "positions", "required"),
        ({"type": "FIXED_POSITION", "positions": [1, 1]}, "positions", "unique"),
        ({"type": "FIXED_POSITION", "positions": [-1]}, "positions[0]", ">= 0"),
        ({"type": "BERNOULLI", "count": 2}, "count", "only allowed for type FIXED_COUNT"),
        ({"count": 0}, "count", "only allowed for type FIXED_COUNT"),
        ({"type": "FIXED_COUNT", "count": 1, "positions": [1]}, "positions", "FIXED_POSITION"),
    ],
)
def test_pattern_rules(patterns: dict[str, Any], key: str, fragment: str) -> None:
    assert_error(put(base(), "sampling.patterns", patterns), f"sampling.patterns.{key}", fragment)


# ---------------------------------------------------------------------------------------------
# Envelope-Matching weights


def test_weights_table() -> None:
    raw = base()
    raw["decoders"] = {
        "em": {
            "type": "envelope_matching",
            "detectors": ["Z_0"],
            "weights": {"d7": [0.2, 0.6], "d5": [0, 10]},
        }
    }
    em = load_config(raw).decoders["em"]
    assert isinstance(em, EnvelopeMatchingConfig)
    assert em.weights == {5: (0.0, 10.0), 7: (0.2, 0.6)} and list(em.weights) == [5, 7]
    assert em.weights_for(7) == (0.2, 0.6) and em.weights_for(9) == (0.1, 0.5)
    assert em.envelope is Envelope.PAULI and em.scale == 1.0


@pytest.mark.parametrize(
    ("weights", "key", "fragment"),
    [
        ({"5": [0.1, 0.5]}, "weights.5", "like 'd5'"),
        ({"d5x": [0.1, 0.5]}, "weights.d5x", "like 'd5'"),
        ({"d5": [0.1, 0.5, 0.1]}, "weights.d5", "2 items"),
        ({"d5": [0.1, 10.5]}, "weights.d5", "[0, 10]"),
        ({"d5": [-0.1, 0.5]}, "weights.d5", "[0, 10]"),
        ({"d5": [0.1, "x"]}, "weights.d5[1]", "number"),
        ({"d5": [0.1, 0.5], "d05": [0.1, 0.5]}, "weights.d05", "duplicate"),
    ],
)
def test_weights_rules(weights: dict[str, Any], key: str, fragment: str) -> None:
    raw = base()
    raw["decoders"] = {
        "em": {"type": "envelope_matching", "detectors": ["Z_0"], "weights": weights}
    }
    assert_error(raw, f"decoders.em.{key}", fragment)


def test_scale_rule() -> None:
    raw = base()
    raw["decoders"] = {"em": {"type": "envelope_matching", "detectors": ["Z_0"], "scale": 0.0}}
    assert_error(raw, "decoders.em.scale", "> 0")


# ---------------------------------------------------------------------------------------------
# Python construction is validated too


def test_python_construction_is_validated() -> None:
    with pytest.raises(ConfigError) as info:
        CodeSpec(
            variant=Variant.ROTATED, experiment=Experiment.TELEPORTATION, rounds_per_distance=5
        )
    assert info.value.path == ("rounds_per_distance",)
    with pytest.raises(ConfigError, match="type"):
        EnvelopeMLEConfig(type=DecoderType.AVERAGE_MLE)
    with pytest.raises(ConfigError) as info:
        EnvelopeMatchingConfig(weights={5: (0.1, 11.0)})
    assert info.value.path == ("weights", "d5")
    em = EnvelopeMatchingConfig(weights={7: [0.3, 0.4], 5: (1, 2)}, detectors=["Z_0"])  # type: ignore[dict-item, arg-type]
    assert em.weights == {5: (1.0, 2.0), 7: (0.3, 0.4)} and em.detectors == ("Z_0",)
    assert hash(em) == hash(copy.deepcopy(em))


def test_milp_params() -> None:
    assert EnvelopeMLEConfig().effective_hard_timeout == 120.0
    assert EnvelopeMLEConfig(time_limit=100.5).effective_hard_timeout == 161.0
    assert EnvelopeMLEConfig(hard_timeout=30.0).effective_hard_timeout == 30.0


# ---------------------------------------------------------------------------------------------
# Detector / observable tags ("{basis}_{patch}", as emitted by atomloss.circuits)


@pytest.mark.parametrize(
    ("key", "value", "where", "fragment"),
    [
        ("decoders.mle.detectors", ["Z0"], "decoders.mle.detectors[0]", "like 'Z_0'"),
        ("decoders.mle.detectors", ["Z_0", "z_0"], "decoders.mle.detectors[1]", "like 'Z_0'"),
        ("decoders.mle.detectors", ["Y_0"], "decoders.mle.detectors[0]", "like 'Z_0'"),
        ("decoders.mle.detectors", ["Z_01"], "decoders.mle.detectors[0]", "like 'Z_0'"),
        ("decoders.mle.detectors", ["Z_1"], "decoders.mle.detectors[0]", "no patch 1"),
        ("decoders.mle.observable", "Z_3", "decoders.mle.observable", "no patch 3"),
        ("decoders.mle.observable", "Z", "decoders.mle.observable", "like 'Z_0'"),
        ("decoders.mle.observable", "X_0", "decoders.mle.observable", "use 'Z_0'"),
        ("decoders.mle.detectors", ["X_0"], "decoders.mle.detectors", "no Z detectors"),
    ],
)
def test_tag_rules(key: str, value: Any, where: str, fragment: str) -> None:
    assert_error(put(base(), key, value), where, fragment)


def test_tags_that_exist_load() -> None:
    raw = put(base(), "decoders.mle.detectors", ["X_0", "Z_0"])
    put(raw, "decoders.mle.observable", "Z_0")
    assert load_config(raw).decoders["mle"].detectors == ("X_0", "Z_0")
    xmem = put(put(base(), "code.bases", ["X"]), "decoders.mle.detectors", ["X_0"])
    assert load_config(put(xmem, "decoders.mle.observable", "X_0")).code.bases == (Basis.X,)
    assert_error(put(xmem, "decoders.mle.observable", "Z_0"), "decoders.mle.observable", "'X_0'")


def test_tag_rules_transversal_cnot() -> None:
    raw = put(cnot(), "code.bases", ["Z", "X"])
    assert_error(raw, "decoders.mle.observable", "patch 1 is measured in X: use 'X_1'")
    put(raw, "decoders.mle.observable", "X_1")
    put(raw, "decoders.mle.detectors", ["Z_0", "Z_1"])
    assert_error(raw, "decoders.mle.detectors", "no X detectors")
    put(raw, "decoders.mle.detectors", ["X_1"])
    assert load_config(raw).decoders["mle"].observable == "X_1"
    assert_error(put(cnot(), "decoders.mle.detectors", ["Z_2"]), "decoders.mle.detectors[0]")


def test_tag_rules_teleportation() -> None:
    raw = put(teleportation(), "decoders.mle.detectors", ["Z_0", "X_1", "Z_2"])
    assert load_config(raw).code.num_patches == 3
    assert_error(
        put(teleportation(), "decoders.mle.detectors", ["Z_3"]), "decoders.mle.detectors[0]"
    )
    assert_error(put(teleportation(), "decoders.mle.observable", "Z_1"), "decoders.mle.observable")


def test_detectors_are_sorted() -> None:
    cfg = load_config(put(base(), "decoders.mle.detectors", ["Z_0", "X_0"]))
    assert cfg.decoders["mle"].detectors == ("X_0", "Z_0")


@pytest.mark.parametrize(
    ("detectors", "fragment"),
    [
        (None, "got all detectors"),
        ([], "got all detectors"),
        (["Z_0", "X_0"], "single basis"),
    ],
)
def test_envelope_matching_needs_single_basis_filter(detectors: Any, fragment: str) -> None:
    raw = base()
    raw["decoders"] = {"em": {"type": "envelope_matching"}}
    if detectors is not None:
        raw["decoders"]["em"]["detectors"] = detectors
    assert_error(raw, "decoders.em.detectors", fragment)
    EnvelopeMatchingConfig(detectors=tuple(detectors or ()))  # standalone configs stay buildable


# ---------------------------------------------------------------------------------------------
# More field rules


@pytest.mark.parametrize("name", ["TimeLimit", "timelimit", "MIPGap", "WorkLimit"])
def test_gurobi_params_cannot_shadow_dedicated_fields(name: str) -> None:
    raw = put(base(), "decoders.mle.gurobi_params", {name: 1.0})
    assert_error(raw, f"decoders.mle.gurobi_params.{name}", "field instead")


@pytest.mark.parametrize(
    ("variant", "weights", "key", "fragment"),
    [
        ("MIDSWAP", {"d1": [0.1, 0.5]}, "weights", ">= 3"),
        ("MIDSWAP", {"d4": [0.1, 0.5]}, "weights.d4", "odd d >= 3"),
        ("TORIC_MIDSWAP", {"d5": [0.1, 0.5]}, "weights.d5", "even d >= 4"),
    ],
)
def test_weights_keys_are_valid_distances(
    variant: str, weights: dict[str, Any], key: str, fragment: str
) -> None:
    raw = put(base(), "code.variant", variant)
    if variant == "TORIC_MIDSWAP":
        put(raw, "sweep.distances", [4])
    raw["decoders"] = {
        "em": {"type": "envelope_matching", "detectors": ["Z_0"], "weights": weights}
    }
    assert_error(raw, f"decoders.em.{key}", fragment)


def test_duplicate_cnot_pairs_rejected() -> None:
    assert_error(put(cnot(), "code.cnot_pairs", [[0, 1], [0, 1]]), "code.cnot_pairs", "unique")
    assert load_config(put(cnot(), "code.cnot_pairs", [[0, 1], [1, 0]])).code.cnot_pairs == (
        (0, 1),
        (1, 0),
    )


@pytest.mark.parametrize("key", ["noise.loss", "stopping.growth", "decoders.mle.time_limit"])
def test_huge_ints_for_floats_are_config_errors(key: str) -> None:
    assert_error(put(base(), key, 10**400), key, "finite")


def test_non_string_top_level_key() -> None:
    raw: dict[Any, Any] = base()
    raw[1] = 2
    assert "keys must be strings" in str(error(raw))


def test_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_bytes(b'schema = "atomloss/1"\n# \xff\xfe\n')
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)


def test_python_construction_checks_types() -> None:
    from atomloss.circuits.spec import NoiseRates
    from atomloss.config import (
        AblationSpec,
        Config,
        Meta,
        NaiveMatchingConfig,
        SamplingSpec,
        SweepSpec,
    )

    cases: list[tuple[Any, str]] = [
        (lambda: CodeSpec(variant="MIDSWAP"), "variant"),  # type: ignore[arg-type]
        (lambda: CodeSpec(variant=Variant.ROTATED, experiment="MEMORY"), "experiment"),  # type: ignore[arg-type]
        (lambda: PatternSpec(type="BERNOULLI"), "type"),  # type: ignore[arg-type]
        (lambda: SamplingSpec(seed=1, patterns={"type": "BERNOULLI"}), "patterns"),  # type: ignore[arg-type]
        (lambda: AblationSpec(exclude_boundary_loss=["UP"]), "exclude_boundary_loss"),  # type: ignore[arg-type]
        # A string must not be split into the tags ("Z", "_", "0").
        (lambda: NaiveMatchingConfig(detectors="Z_0"), "detectors"),  # type: ignore[arg-type]
        (lambda: SweepSpec(distances=3, p=(0.01,)), "distances"),  # type: ignore[arg-type]
        (lambda: Meta(tags=[("a", 1)]), "tags"),  # type: ignore[arg-type]
        (lambda: EnvelopeMatchingConfig(weights={5: 0.1}), "weights.d5"),  # type: ignore[arg-type]
        (
            lambda: Config(
                code=CodeSpec(variant=Variant.MIDSWAP),
                noise=NoiseRates(**dict.fromkeys(NOISE_FIELDS, 0.1)),
                sweep=None,  # type: ignore[arg-type]
                sampling=SamplingSpec(seed=1),
                decoders={"n": NaiveMatchingConfig()},
            ),
            "sweep",
        ),
    ]
    for build, key in cases:
        with pytest.raises(ConfigError) as info:
            build()
        assert info.value.key == key, str(info.value)
