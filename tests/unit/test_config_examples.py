"""The example configs in configs/examples load cleanly; importing atomloss.config stays light."""

from __future__ import annotations

import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

from atomloss.config import Config, dump_toml, load_config
from atomloss.config.enums import Basis, DecoderType, Envelope, Experiment, Order, Variant

EXAMPLES = Path(__file__).resolve().parents[2] / "configs" / "examples"
EXAMPLE_NAMES = ("memory_midswap", "quick", "teleportation", "transversal_cnot")


def load(name: str) -> Config:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return load_config(EXAMPLES / f"{name}.toml")


def test_example_set() -> None:
    assert tuple(sorted(p.stem for p in EXAMPLES.glob("*.toml"))) == EXAMPLE_NAMES


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_loads_and_round_trips(name: str) -> None:
    cfg = load(name)
    assert cfg.meta.name == name
    assert load_config(cfg.to_dict()) == cfg
    assert load_config(tomllib.loads(dump_toml(cfg))) == cfg
    assert len(cfg.points()) == len(cfg.sweep.distances) * len(cfg.sweep.p)


def test_memory_midswap() -> None:
    cfg = load("memory_midswap")
    assert cfg.code.variant is Variant.MIDSWAP and cfg.code.experiment is Experiment.MEMORY
    assert cfg.code.x_order == (Order.N0, Order.N3) and cfg.code.z_order == (Order.Z0, Order.Z3)
    assert {dec.type for dec in cfg.decoders.values()} == set(DecoderType)
    for dec in cfg.decoders.values():
        matching = dec.type.value.endswith("_matching")
        assert dec.detectors == (("Z_0",) if matching else ())
        assert dec.observable == ""


def test_transversal_cnot() -> None:
    cfg = load("transversal_cnot")
    assert cfg.code.experiment is Experiment.TRANSVERSAL_CNOT
    assert cfg.code.bases == (Basis.Z, Basis.Z) and cfg.code.cnot_pairs == ((0, 1),)
    for dec in cfg.decoders.values():
        assert dec.detectors == ("Z_1",) and dec.observable == "Z_1"


def test_teleportation() -> None:
    cfg = load("teleportation")
    assert cfg.code.variant is Variant.ROTATED
    assert cfg.code.experiment is Experiment.TELEPORTATION
    assert cfg.code.bases == (Basis.Z, Basis.X, Basis.Z) and cfg.code.rounds(7) == 7


def test_quick() -> None:
    cfg = load("quick")
    assert cfg.sweep.distances == (3,)
    assert cfg.stopping.first_loop_shots == 2000
    assert [dec.type for dec in cfg.decoders.values()] == [
        DecoderType.NAIVE_MATCHING,
        DecoderType.ENVELOPE_MLE,
    ]
    assert cfg.decoders["mle"].envelope is Envelope.PAULI  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "first",
    [
        "import atomloss.config",
        "import atomloss.circuits.spec",
        "import atomloss.config.enums",
        "import atomloss.config.schema",
        "import atomloss.config.decoders",
        "import atomloss.config.loader",
    ],
)
def test_import_is_light(first: str) -> None:
    """Any import order works (no cycles) and never pulls in numpy, stim, solvers or tomli_w."""
    code = (
        "import sys\n"
        f"{first}\n"
        "import atomloss.config as c\n"
        f"cfg = c.load_config({str(EXAMPLES / 'memory_midswap.toml')!r})\n"
        "c.config_hash(cfg); c.physics_hash(cfg); cfg.points(); cfg.circuit_spec()\n"
        "heavy = ['numpy', 'scipy', 'stim', 'pymatching', 'gurobipy', 'matplotlib', 'tomli_w']\n"
        "print(','.join(m for m in heavy if m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == ""
