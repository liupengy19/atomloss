"""atomloss.results.io: atomic save/load and config -> result path mapping."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from atomloss.results import (
    DecoderStats,
    PointResult,
    ResultFile,
    ResultFormatError,
    ResultPathWarning,
    load_result,
    result_path,
    save_result,
    shots_dir,
)


def small_result() -> ResultFile:
    s = DecoderStats(m=1)
    s.add_chunk(np.array([0, 1, 1, 0]), np.zeros(4, np.uint8), 0.5)
    return ResultFile(
        config={"meta": {"name": "x"}},
        config_hash="sha256:aa",
        physics_hash="sha256:bb",
        rng_layout=1,
        points=[PointResult(d=3, p=0.01, p_index=0, rounds=9, decoders={"naive": s})],
    )


def test_save_load_round_trip(tmp_path: Path) -> None:
    rf = small_result()
    path = tmp_path / "nested" / "out.json"
    rf.save(path)
    assert ResultFile.load(path) == rf == load_result(path)
    data = json.loads(path.read_text())
    assert data["format"] == "atomloss.result/1"
    assert path.read_text().endswith("\n")
    assert os.listdir(path.parent) == ["out.json"]  # no temp files left behind


def test_numpy_scalars_are_serialized(tmp_path: Path) -> None:
    rf = small_result()
    rf.points[0].circuit = {"num_detectors": np.int64(24), "coords": np.arange(3)}
    rf.points[0].rounds = np.int64(9)  # type: ignore[assignment]
    rf.points[0].loop_shots = [np.int64(4)]  # type: ignore[list-item]
    rf.points[0].seconds = {"wall": np.float32(1.5)}  # type: ignore[dict-item]
    save_result(rf, tmp_path / "r.json")
    back = load_result(tmp_path / "r.json").points[0]
    assert back.circuit == {"num_detectors": 24, "coords": [0, 1, 2]}
    assert back.rounds == 9 and back.loop_shots == [4] and back.seconds == {"wall": 1.5}


def test_failed_save_leaves_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    rf = small_result()
    rf.save(path)
    before = path.read_bytes()
    rf.config["bad"] = object()  # fails mid-serialization
    with pytest.raises(TypeError):
        rf.save(path)
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["r.json"]
    fresh = tmp_path / "new.json"
    with pytest.raises(TypeError):
        save_result(rf, fresh)
    assert not fresh.exists() and os.listdir(tmp_path) == ["r.json"]


def test_save_rejects_non_finite_floats(tmp_path: Path) -> None:
    rf = small_result()
    rf.points[0].seconds["wall"] = math.nan
    with pytest.raises(ValueError, match=r"seconds\.wall must be a finite number"):
        rf.save(tmp_path / "r.json")
    rf = small_result()
    rf.points[0].circuit["x"] = math.inf  # free-form dicts are caught by the strict encoder
    with pytest.raises(ValueError, match="JSON"):
        rf.save(tmp_path / "r.json")
    assert not (tmp_path / "r.json").exists()


def test_result_path_mirrors_configs_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configs, results = tmp_path / "configs", tmp_path / "results"
    cfg = configs / "near_threshold" / "mle" / "p0.5_l0.5.toml"
    expected = results / "near_threshold" / "mle" / "p0.5_l0.5.json"
    assert result_path(cfg, configs, results) == expected
    monkeypatch.chdir(tmp_path)
    rel_cfg = Path("configs/near_threshold/mle/p0.5_l0.5.toml")
    assert result_path(rel_cfg, configs, "results") == Path(
        "results/near_threshold/mle/p0.5_l0.5.json"
    )
    assert result_path(cfg, "configs", "results") == Path(
        "results/near_threshold/mle/p0.5_l0.5.json"
    )
    assert result_path("configs/./a/../b.toml", "configs", "out") == Path("out/b.json")


def test_result_path_outside_root(tmp_path: Path) -> None:
    configs, results = tmp_path / "configs", tmp_path / "results"
    outside = tmp_path / "elsewhere" / "deep" / "exp.toml"
    with pytest.warns(ResultPathWarning, match="outside the configs root"):
        target = result_path(outside, configs, results)
    assert target == results / "exp.json"
    assert not target.is_relative_to(outside.parent)
    with pytest.warns(ResultPathWarning):  # a sibling with a common name prefix is outside too
        assert result_path(tmp_path / "configs2" / "x.toml", configs, results) == results / "x.json"


def test_result_path_through_symlinked_root(tmp_path: Path) -> None:
    real = tmp_path / "real_configs"
    (real / "a").mkdir(parents=True)
    (real / "a" / "c.toml").touch()
    link = tmp_path / "configs"
    link.symlink_to(real)
    results = tmp_path / "results"
    assert result_path(real / "a" / "c.toml", link, results) == results / "a" / "c.json"
    assert result_path(link / "a" / "c.toml", link, results) == results / "a" / "c.json"


def test_shots_dir() -> None:
    assert shots_dir("results/a/b.json") == Path("results/a/b.shots")


def test_load_rejects_non_standard_json(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    small_result().save(path)
    text = path.read_text().replace('"p": 0.01', '"p": NaN')
    assert "NaN" in text
    path.write_text(text)
    with pytest.raises(ResultFormatError, match="NaN"):
        load_result(path)
    path.write_text("{")
    with pytest.raises(ResultFormatError, match="invalid JSON"):
        load_result(path)
