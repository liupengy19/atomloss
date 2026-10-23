"""``atomloss merge``: exact merges of disjoint sample streams, refusal of overlapping ones and of
results of another sample layout (``rng_layout``)."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any

import pytest
from fakes import DEFAULT_FAKES, FakePreparer, make_config

from atomloss.cli import main
from atomloss.config import Config, config_hash
from atomloss.results import MergeError, ResultFile, merge_results
from atomloss.sim.engine import EngineOptions, run_config

FAST = EngineOptions(min_task_seconds=0.0, progress_seconds=3600.0, poll_seconds=0.05)


def run(cfg: Config, out: Path, **kw: Any) -> Path:
    preparer = FakePreparer(cfg, DEFAULT_FAKES)
    run_config(cfg, config_path=None, out=out, workers=2, preparer=preparer, options=FAST, **kw)
    return out


def test_different_seeds_merge_exactly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = run(make_config(), tmp_path / "a.json")
    b = run(make_config(sampling={"seed": 12}, stopping={"max_shots": 1300}), tmp_path / "b.json")
    out = tmp_path / "ab.json"
    assert main(["merge", str(a), str(b), "-o", str(out)]) == 0
    assert "merged 2 files" in capsys.readouterr().out
    ra, rb, merged = (ResultFile.load(p) for p in (a, b, out))
    assert len(merged.points) == 2
    for pa, pb, pm in zip(ra.points, rb.points, merged.points, strict=True):
        for label in pa.decoders:
            assert pm.decoders[label] == pa.decoders[label].merge(pb.decoders[label])
        for key in pa.paired:
            assert pm.paired[key] == pa.paired[key].merge(pb.paired[key])
        assert pm.loop_shots == pa.loop_shots + pb.loop_shots and pm.loops == pa.loops + pb.loops
        assert pm.seconds["wall"] == pytest.approx(pa.seconds["wall"] + pb.seconds["wall"])
        assert pm.extra["decoder_status"] == {
            label: ("max_shots" if "max_shots" in (s, pb.extra["decoder_status"][label]) else s)
            for label, s in pa.extra["decoder_status"].items()
        }
        assert len(pm.extra["merged_from"]) == 2
    assert merged.config == ra.config  # the first input's config ...
    assert merged.config_hash not in (ra.config_hash, rb.config_hash)  # ... but not its hash
    assert [m["seed"] for m in merged.provenance["merged_from"]] == [11, 12]
    assert main(["merge", str(a), str(b), "-o", str(out)]) == 3  # exists
    assert main(["merge", str(a), str(b), "-o", str(out), "--force"]) == 0


def test_identical_streams_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = make_config()
    a = run(cfg, tmp_path / "a.json")
    again = run(cfg, tmp_path / "again.json")
    out = tmp_path / "x.json"
    assert main(["merge", str(a), str(again), "-o", str(out)]) == 3
    assert "identical samples" in capsys.readouterr().err and not out.exists()
    assert main(["merge", str(a), str(a), "-o", str(out)]) == 3  # a file with itself
    other = run(make_config(decoders={"naive": {"type": "naive_matching"}}), tmp_path / "o.json")
    assert main(["merge", str(a), str(other), "-o", str(out)]) == 3
    assert "different configs" in capsys.readouterr().err


def test_point_subsets_of_one_config(tmp_path: Path) -> None:
    """``--points`` runs of one config have the same seed but disjoint points: their merge is the
    full result (and keeps the config's hash)."""
    cfg = make_config()
    full = ResultFile.load(run(cfg, tmp_path / "full.json"))
    first = run(cfg, tmp_path / "p0.json", points=cfg.points()[:1])
    second = run(cfg, tmp_path / "p1.json", points=cfg.points()[1:])
    merged = merge_results([(str(p), ResultFile.load(p)) for p in (second, first)])
    assert merged.config_hash == full.config_hash == config_hash(cfg)
    assert [pt.key for pt in merged.points] == [pt.key for pt in full.points]
    for got, want in zip(merged.points, full.points, strict=True):
        assert {k: dataclasses.replace(s, decode_seconds=0.0) for k, s in got.decoders.items()} == {
            k: dataclasses.replace(s, decode_seconds=0.0) for k, s in want.decoders.items()
        }
        assert got.paired == want.paired and got.status == want.status


def test_other_sample_layouts_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only results of the current sample layout (``rng_layout`` 1) merge: a result of another
    layout is refused, also together with a file of the same layout and different seeds."""
    a = ResultFile.load(run(make_config(), tmp_path / "a.json"))
    b = ResultFile.load(run(make_config(sampling={"seed": 12}), tmp_path / "b.json"))
    other_a, other_b = copy.deepcopy(a), copy.deepcopy(b)
    other_a.rng_layout = other_b.rng_layout = 2
    for inputs in ((other_a, other_b), (a, other_b), (other_a, b)):
        with pytest.raises(MergeError, match="rng_layout 2"):
            merge_results([(f"r{i}", r) for i, r in enumerate(inputs)])
    assert merge_results([("a", a), ("b", b)]).rng_layout == 1
    other = tmp_path / "other.json"
    other_b.save(other)
    out = tmp_path / "x.json"
    assert main(["merge", str(tmp_path / "a.json"), str(other), "-o", str(out)]) == 3
    assert "rng_layout 2" in capsys.readouterr().err and not out.exists()
