"""Reference shots against ``shots/`` (regression fixtures).

``ReferenceSampler`` on the full-precision circuit of each case, with its herald-flip rate and the
stored pattern count, replica count and seed, reproduces the stored detectors, observables,
heralds and loss patterns bit for bit. Every decoder test decodes these shots, so this is what
pins the reference sampler itself. One case runs by default; the others (several seconds each)
are slow.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from golden_data import GOLDEN, bundle, section_names, stored_batch

from atomloss.loss import ReferenceSampler

pytestmark = pytest.mark.golden

DEFAULT_CASE = "midswap_mem_alt_d5_prod"  # the fastest to sample


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


@pytest.mark.parametrize(
    "name",
    [
        n if n == DEFAULT_CASE else pytest.param(n, marks=pytest.mark.slow)
        for n in section_names("shots")
    ],
)
def test_reference_shots(name: str) -> None:
    meta = json.loads((GOLDEN / "shots" / f"{name}.json").read_text())
    case = bundle(meta["circuit"])
    got = ReferenceSampler(case.circuit, case.noise.herald_flip).sample(
        meta["n_patterns"], meta["m"], meta["seed"], return_patterns=True
    )
    want = stored_batch(name)
    assert (got.n_patterns, got.m) == (want.n_patterns, want.m)
    for key in ("det", "obs", "herald", "loss_patterns"):
        np.testing.assert_array_equal(getattr(got, key), getattr(want, key), err_msg=key)
