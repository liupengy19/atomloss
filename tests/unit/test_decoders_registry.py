"""atomloss.decoders registry and package: lazy imports and dispatch by decoder type."""

from __future__ import annotations

import subprocess
import sys

import pytest

import atomloss.decoders as decoders
from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import NaiveMatchingConfig
from atomloss.config.enums import DecoderType, Variant
from atomloss.decoders.naive_matching import PreparedNaiveMatching
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import DECODER_MODULES, prepare_decoder

NOISE = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.0025,
    idle_loss=0.0015,
    herald_flip=0.002,
)
HEAVY = ("gurobipy", "pymatching", "scipy")


def _imported_after(statement: str) -> set[str]:
    code = f"import sys; {statement}; print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(filter(None, out.stdout.strip().split(",")))


def test_package_and_registry_are_light() -> None:
    assert _imported_after("import atomloss.decoders") == set()
    assert _imported_after("import atomloss.decoders.registry") == set()
    assert _imported_after("from atomloss.decoders import Status") == set()
    assert "gurobipy" not in _imported_after("import atomloss.decoders.naive_matching")


def test_lazy_exports() -> None:
    from atomloss.decoders.base import DecodeResult, Status
    from atomloss.decoders.cache import PrepCache

    assert decoders.Status is Status and decoders.DecodeResult is DecodeResult
    assert decoders.PrepCache is PrepCache and decoders.LossProblem is LossProblem
    assert decoders.prepare_decoder is prepare_decoder
    for name in decoders.__all__:
        assert getattr(decoders, name) is not None
    with pytest.raises(AttributeError):
        _ = decoders.not_a_decoder  # type: ignore[attr-defined]


def test_module_names_follow_decoder_types() -> None:
    assert set(DECODER_MODULES) == set(DecoderType)
    assert DECODER_MODULES[DecoderType.NAIVE_MATCHING] == "atomloss.decoders.naive_matching"
    assert DECODER_MODULES[DecoderType.ENVELOPE_MLE] == "atomloss.decoders.envelope_mle"
    assert DECODER_MODULES[DecoderType.ENVELOPE_BP] == "atomloss.decoders.envelope_bp"


def test_prepare_dispatches_and_checks_filters() -> None:
    bundle = build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, NOISE)
    problem = LossProblem.build(bundle, ("Z_0",), "")
    prepared = prepare_decoder(problem, NaiveMatchingConfig(detectors=("Z_0",)))
    assert isinstance(prepared, PreparedNaiveMatching) and prepared.kind == "matching"
    with pytest.raises(ValueError, match="differ from the problem"):
        prepare_decoder(problem, NaiveMatchingConfig())
    with pytest.raises(ValueError, match="differ from the problem"):
        prepare_decoder(problem, NaiveMatchingConfig(detectors=("Z_0",), observable="Z_0"))
