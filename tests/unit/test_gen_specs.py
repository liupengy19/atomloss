"""The committed campaign trees configs/<campaign>/ are exactly what specs/*.toml generate, and
the campaigns' Envelope-Matching weights lookups find what 'atomloss tune --table' writes."""

from __future__ import annotations

import dataclasses
import shutil
import tomllib
import warnings
from pathlib import Path

import pytest

from atomloss.config import Config, ConfigWarning
from atomloss.config.decoders import EnvelopeMatchingConfig
from atomloss.config.spec import expand, load_spec, write
from atomloss.decoders.tune import (
    NO_LOSS_NOTE,
    WEIGHTS_SCHEMA,
    PointTuning,
    TuneResult,
    values_document,
    weights_table,
)

ROOT = Path(__file__).resolve().parents[2]
SPECS = sorted((ROOT / "specs").glob("*.toml"))
WEIGHTS_TABLE = Path("tables", "envelope_matching_weights.toml")
SEARCH = {  # campaign spec -> the envelope_matching_tuning search it reads
    "near_threshold": "near_threshold",
    "large_distance": "large_distance",
    "medium_error_rate": "large_distance",
    "small_error_rate": "large_distance",
    "envelope_bp": "large_distance",
}
FIXED_WEIGHTS = {"envelope_matching_default"}  # Envelope-Matching labels with weights in the spec


def test_one_spec_per_campaign() -> None:
    assert [p.stem for p in SPECS] == [
        "belief_matching",
        "configuration_cube",
        "distance_scaling",
        "envelope_ablation",
        "envelope_bp",
        "envelope_matching_tuning",
        "large_distance",
        "medium_error_rate",
        "near_threshold",
        "order_ablation",
        "reset_measurement",
        "small_error_rate",
        "solver_sensitivity",
    ]


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_committed_tree_is_up_to_date(path: Path) -> None:
    spec = load_spec(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConfigWarning)  # no campaign config is known to fail
        report = write(spec, ROOT, check=True)
    assert report.ok, (
        f"run 'uv run --offline atomloss gen {path.relative_to(ROOT)}': missing {report.missing}, "
        f"differs {report.differs}, stale {report.extra}, manifest {report.manifest_status}"
    )
    assert spec.manifest == f"configs/{path.stem}/manifest.txt"
    assert all(rel.startswith(f"configs/{path.stem}/") for rel in report.planned)


def lossless(cfg: Config) -> bool:
    return cfg.noise.loss == 0 and cfg.noise.idle_loss == 0


def test_campaigns_read_the_tuned_weights(tmp_path: Path) -> None:
    """Fill the weights table from one complete values document per envelope_matching_tuning
    config (distinct weights per config and distance) and expand the campaigns that read it:
    every Envelope-Matching decoder with loss gets, at each of its distances, the weights of a
    tuning config of its search with the same code, noise, ablation and decoder; without loss
    it gets none, as before tuning."""
    specs = tmp_path / "specs"
    shutil.copytree(ROOT / "specs", specs)
    shipped = tomllib.loads((specs / WEIGHTS_TABLE).read_text())
    assert shipped["schema"] == WEIGHTS_SCHEMA
    docs = []
    origin: dict[tuple[float, float], tuple[Config, int]] = {}
    for i, (rel, cfg) in enumerate(expand(load_spec(specs / "envelope_matching_tuning.toml"))):
        points = []
        for pt in cfg.points():
            weights = (i / 1000, pt.d / 100)
            origin[weights] = (cfg, pt.d)
            note = NO_LOSS_NOTE if lossless(cfg) else ""
            points.append(PointTuning(pt.d, pt.p, pt.p_index, 1, weights, 0, 0, (), 0.0, note))
        result = TuneResult("envelope_matching", cfg.sampling.seed, tuple(points))
        docs.append(values_document(result, cfg, config=rel))
    (specs / WEIGHTS_TABLE).write_text(weights_table(docs, shipped["keys"]))
    for name, search in SEARCH.items():
        decoders = 0
        for rel, cfg in expand(load_spec(specs / f"{name}.toml")):
            for label, dec in cfg.decoders.items():
                if not isinstance(dec, EnvelopeMatchingConfig) or label in FIXED_WEIGHTS:
                    continue
                decoders += 1
                where = f"{rel} [decoders.{label}]"
                if lossless(cfg):
                    assert dict(dec.weights) == {}, where
                    continue
                assert set(dec.weights) == set(cfg.sweep.distances), where
                for d, weights in dec.weights.items():
                    tuned, tuned_d = origin[weights]
                    assert tuned_d == d and tuned.meta.tags["search"] == search, where
                    assert (tuned.code, tuned.noise, tuned.ablation) == (
                        cfg.code,
                        cfg.noise,
                        cfg.ablation,
                    ), where
                    (tuned_dec,) = tuned.decoders.values()
                    assert dataclasses.replace(tuned_dec, weights=dec.weights) == dec, where
        assert decoders, name
