"""Synthetic result files for the analysis tests (helpers, plus checks of the helpers themselves).

``simulate`` draws per-shot failures for every decoder of a config on the same shots (so the
files carry exact paired statistics), from a per-decoder whole-circuit rate ``P(label, d, p)``.
With ``m > 1`` the shots of a loss pattern share a pattern-level rate ``P · w`` (``w`` Gamma
distributed with mean 1, common to all decoders), which makes the data clustered.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atomloss.config import load_config
from atomloss.config.hashing import config_hash, physics_hash
from atomloss.results import DecoderStats, PairStats, PointResult, ResultFile, pair_key

RateFn = Callable[[str, int, float], float]


def config_dict(
    *,
    variant: str = "MIDSWAP",
    distances: Sequence[int] = (5, 7, 9),
    p: Sequence[float] = (0.01, 0.012, 0.014),
    decoders: Sequence[str] = ("mle",),
    tags: Mapping[str, Any] | None = None,
    idle: float = 0.5,
    rounds_per_distance: int = 3,
) -> dict[str, Any]:
    types = {"mle": "envelope_mle", "avg": "average_mle", "naive": "naive_matching"}
    return {
        "schema": "atomloss/1",
        "meta": {
            "name": "synthetic",
            "tags": dict(tags or {"campaign": "synthetic", "composition": "p0.5_l0.5"}),
        },
        "code": {
            "variant": variant,
            "experiment": "MEMORY",
            "rounds_per_distance": rounds_per_distance,
            "x_order": ["N0", "N3"],
            "z_order": ["Z0", "Z3"],
        },
        "noise": {
            "reset": 0.5,
            "gate1": 0.5,
            "gate2": 0.5,
            "measure": 0.5,
            "idle_pauli": idle,
            "loss": 0.25,
            "idle_loss": 0.25,
            "herald_flip": 0.25,
        },
        "sweep": {"distances": list(distances), "p": list(p)},
        "sampling": {"seed": 1},
        "decoders": {label: {"type": types.get(label, label)} for label in decoders},
    }


def make_result(cfg_dict: Mapping[str, Any], points: Sequence[PointResult]) -> ResultFile:
    cfg = load_config(cfg_dict)
    result = ResultFile(
        config=cfg.to_dict(),
        config_hash=config_hash(cfg),
        physics_hash=physics_hash(cfg),
        rng_layout=1,
        provenance={"atomloss": "test", "config_path": "configs/synthetic.toml"},
        status="done",
        points=list(points),
    )
    result.validate()
    return result


def simulate(
    cfg_dict: Mapping[str, Any],
    rate: RateFn,
    shots: int,
    seed: int,
    *,
    m: int = 1,
    concentration: float = 20.0,
    correlation: float = 0.8,
) -> ResultFile:
    """Result file of ``cfg_dict`` with every decoder decoding the same simulated shots.

    Shot failures of two decoders are coupled through a shared uniform with probability
    ``correlation`` (positively correlated, like real decoders on the same syndromes).
    """
    cfg = load_config(cfg_dict)
    labels = list(cfg.decoders)
    rng = np.random.default_rng(seed)
    n = shots // m
    points = []
    for d in cfg.sweep.distances:
        for j, p in enumerate(cfg.sweep.p):
            shared = rng.random(n * m)
            # Pattern difficulty shared by all decoders (mean 1); replica-major s = j*n + i.
            weight = np.tile(rng.gamma(concentration, 1.0 / concentration, size=n), m)
            fails: dict[str, np.ndarray] = {}
            for label in labels:
                target = rate(label, d, p)
                q_shot = np.clip(target * weight, 0.0, 1.0) if m > 1 else np.full(n, target)
                own = rng.random(n * m)
                u = np.where(rng.random(n * m) < correlation, shared, own)
                fails[label] = u < q_shot
            stats = {}
            for label in labels:
                s = DecoderStats(m=m)
                k = fails[label].reshape(m, n).sum(axis=0)
                s.add_chunk(k, np.zeros(n * m, dtype=np.uint8), 0.0)
                stats[label] = s
            paired = {}
            for a, b in itertools.combinations(labels, 2):
                pair = PairStats()
                pair.add_chunk(fails[a], fails[b], m)
                paired[pair_key(a, b)] = pair
            points.append(
                PointResult(
                    d=d,
                    p=p,
                    p_index=j,
                    rounds=cfg.code.rounds(d),
                    status="done",
                    loops=1,
                    loop_shots=[n * m],
                    decoders=stats,
                    paired=paired,
                )
            )
    return make_result(cfg_dict, points)


def write(result: ResultFile, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)
    return path


# ------------------------------------------------------------------------------------------------
# Checks of the helpers
# ------------------------------------------------------------------------------------------------


def test_simulate_is_valid_and_paired(tmp_path: Path) -> None:
    cfg = config_dict(decoders=("mle", "avg"), distances=(3,), p=(0.01,))
    result = simulate(cfg, lambda label, d, p: 0.1 if label == "mle" else 0.2, 20_000, 1, m=2)
    path = write(result, tmp_path / "r.json")
    loaded = ResultFile.load(path)
    pt = loaded.points[0]
    assert set(pt.decoders) == {"mle", "avg"} and set(pt.paired) == {"mle|avg"}
    assert pt.decoders["mle"].shots == 20_000 and pt.decoders["mle"].m == 2
    assert abs(pt.decoders["mle"].ler - 0.1) < 0.01 and abs(pt.decoders["avg"].ler - 0.2) < 0.015
