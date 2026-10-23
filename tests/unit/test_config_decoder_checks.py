"""Decoder/physics cross-checks: MILP decoders need Pauli noise (error); Envelope-MLE on circuits
known to exceed its pattern limit (warning)."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import pytest

from atomloss.config import (
    AverageMLEConfig,
    ConfigError,
    ConfigWarning,
    EnvelopeMLEConfig,
    NaiveMatchingConfig,
    load_config,
)
from atomloss.config.schema import CIRCUIT_PAULI_FIELDS, PAULI_NOISE_FIELDS

PAULI: dict[str, Any] = dict.fromkeys(PAULI_NOISE_FIELDS, 0.5)
LOSS: dict[str, Any] = {"loss": 0.25, "idle_loss": 0.25, "herald_flip": 0.25}
ALT = {"x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]}


def raw(
    code: dict[str, Any] | None = None,
    noise: dict[str, Any] | None = None,
    decoder: str = "envelope_mle",
) -> dict[str, Any]:
    return {
        "schema": "atomloss/1",
        "code": code if code is not None else {"variant": "MIDSWAP", **ALT},
        "noise": noise if noise is not None else PAULI | LOSS,
        "sweep": {"distances": [3], "p": [0.01]},
        "sampling": {"seed": 1},
        "decoders": {"dec": {"type": decoder}},
    }


def load_quietly(data: dict[str, Any] | str) -> list[str]:
    """Load ``data`` (a dict or a file path) and return the ConfigWarning messages."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_config(data)
    return [str(w.message) for w in caught if issubclass(w.category, ConfigWarning)]


# ---------------------------------------------------------------------------------------------
# MILP decoders without Pauli noise


@pytest.mark.parametrize("decoder", ["envelope_mle", "average_mle"])
def test_milp_decoders_need_pauli_noise(decoder: str) -> None:
    pure_loss = dict.fromkeys(PAULI_NOISE_FIELDS, 0.0) | LOSS
    with pytest.raises(ConfigError) as info:
        load_config(raw(noise=pure_loss, decoder=decoder))
    err = info.value
    assert err.key == "decoders.dec"
    assert f"{decoder} needs Pauli noise" in err.reason and "1e-8" in err.reason
    for name in CIRCUIT_PAULI_FIELDS:  # any one Pauli channel of the circuits is enough
        load_quietly(raw(noise=pure_loss | {name: 1e-8}, decoder=decoder))
    # gate1 alone is not: the CSS circuits have no one-qubit gates, so it adds no noise
    assert set(PAULI_NOISE_FIELDS) - set(CIRCUIT_PAULI_FIELDS) == {"gate1"}
    with pytest.raises(ConfigError, match="needs Pauli noise"):
        load_config(raw(noise=pure_loss | {"gate1": 0.5}, decoder=decoder))


def test_matching_decoders_accept_pure_loss() -> None:
    pure_loss = dict.fromkeys(PAULI_NOISE_FIELDS, 0.0) | LOSS
    for decoder in ("naive_matching", "marginal_matching"):
        load_quietly(raw(noise=pure_loss, decoder=decoder))


def test_milp_check_applies_to_configs_built_in_python() -> None:
    cfg = load_config(raw(decoder="naive_matching"))
    zero = dataclasses.replace(cfg.noise, **dict.fromkeys(PAULI_NOISE_FIELDS, 0.0))
    for milp in (EnvelopeMLEConfig(), AverageMLEConfig()):
        with pytest.raises(ConfigError, match="needs Pauli noise"):
            dataclasses.replace(cfg, noise=zero, decoders={"dec": milp})
    dataclasses.replace(cfg, noise=zero, decoders={"dec": NaiveMatchingConfig()})


# ---------------------------------------------------------------------------------------------
# Envelope-MLE pattern limit


@pytest.mark.parametrize(
    "code",
    [
        {"variant": "SWAP"},
        {"variant": "MIDSWAP", "x_order": ["N3"], "z_order": ["Z3"]},
        {"variant": "MIDSWAP", "x_order": ["N0", "N0"], "z_order": ["Z0"]},
        {"variant": "SWAP", "experiment": "TRANSVERSAL_CNOT", "bases": ["Z", "Z"]},
        {"variant": "ROTATED"},
        {"variant": "ROTATED", **ALT},
        {"variant": "ROTATED", "experiment": "TRANSVERSAL_CNOT", "bases": ["Z", "Z"], **ALT},
    ],
)
def test_pattern_limit_warns(code: dict[str, Any]) -> None:
    data = raw(code=code)
    if code.get("experiment") == "TRANSVERSAL_CNOT":
        data["decoders"]["dec"]["observable"] = "Z_1"
    (message,) = load_quietly(data)
    assert message.startswith("decoders.dec: Envelope-MLE on ")
    assert "pattern limit" in message and "PatternLimitError" in message


@pytest.mark.parametrize(
    "code",
    [
        {"variant": "SWAP", **ALT},
        {"variant": "MIDSWAP", **ALT},
        {"variant": "METEOR"},
        {"variant": "METEORSWAP"},
        {"variant": "ROTATED", "experiment": "TELEPORTATION"},
    ],
)
def test_pattern_limit_quiet(code: dict[str, Any]) -> None:
    assert load_quietly(raw(code=code)) == []


def test_pattern_limit_needs_loss_and_envelope_mle() -> None:
    fixed = {"variant": "SWAP"}
    no_loss = PAULI | dict.fromkeys(("loss", "idle_loss", "herald_flip"), 0.0)
    assert (
        load_quietly(raw(code=fixed, noise=no_loss)) == []
    )  # no loss events: nothing to enumerate
    assert len(load_quietly(raw(code=fixed, noise=no_loss | {"idle_loss": 0.1}))) == 1
    for decoder in ("average_mle", "naive_matching", "marginal_matching"):
        assert load_quietly(raw(code=fixed, decoder=decoder)) == []


def test_pattern_limit_agrees_with_the_decoder() -> None:
    """The warned combination is the one Envelope-MLE refuses (cheap: Pauli envelope, d = 3)."""
    pytest.importorskip("stim")
    from atomloss.circuits import build_circuit
    from atomloss.decoders.patterns import MAX_SUBSETS, subset_counts
    from atomloss.decoders.problem import LossProblem
    from atomloss.decoders.rows import EventRows

    for code, warned in (({"variant": "SWAP"}, True), ({"variant": "SWAP", **ALT}, False)):
        cfg = load_config(raw(code=code)) if not warned else None
        if cfg is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConfigWarning)
                cfg = load_config(raw(code=code))
        (point,) = cfg.points()
        bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
        problem = LossProblem.build(bundle, (), "")
        rows = EventRows.build(problem, EnvelopeMLEConfig().envelope)
        exceeds = subset_counts(rows, problem.model.measurement_to_loss).max() > MAX_SUBSETS
        assert exceeds == warned
