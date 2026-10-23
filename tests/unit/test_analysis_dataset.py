from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, make_result, simulate, write

from atomloss.analysis import Dataset, load_results
from atomloss.analysis.dataset import COLUMNS, expand_paths
from atomloss.results import DecoderStats, PointResult, ResultFormatError


def rate(label: str, d: int, p: float) -> float:
    return min(0.4, 0.2 * (p / 0.016) ** ((d + 1) / 2)) * (1.0 if label == "mle" else 1.2)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    base = config_dict(decoders=("mle", "avg"), distances=(5, 7))
    write(simulate(base, rate, 4000, 1), tmp_path / "res" / "a" / "base.json")
    d9 = config_dict(decoders=("mle", "avg"), distances=(9,))
    write(simulate(d9, rate, 4000, 2), tmp_path / "res" / "a" / "base_d9.json")
    other = config_dict(decoders=("mle",), distances=(5,), idle=0.0)  # different physics
    write(simulate(other, rate, 4000, 3, m=2), tmp_path / "res" / "b" / "other.json")
    (tmp_path / "res" / "b" / "report.json").write_text(json.dumps({"summary": 1}))
    return tmp_path / "res"


def test_records_and_columns(tree: Path) -> None:
    ds = load_results(tree)
    assert len(ds) == 3 * 2 * 2 + 3 * 2 + 3  # (d, p) x decoders per file
    assert [s.reason for s in ds.skipped] == ["not_a_result"]
    rec = ds.select(decoder="mle", d=5, p_index=0, dir=str(tree / "a"))[0]
    assert rec.rng_layout == 1 and rec.decoder_type == "envelope_mle" and rec.envelope == "pauli"
    assert rec.variant == "MIDSWAP" and rec.experiment == "MEMORY" and rec.bases == "Z"
    assert rec.x_order == "N0,N3" and rec.rounds == 15 and rec.m == 1
    assert rec.ler == rec.E / rec.N and math.isclose(rec.se, math.sqrt(rec.var))
    assert rec.ci_lo < rec.ler < rec.ci_hi
    assert rec["campaign"] == "synthetic" and rec.get("missing", 7) == 7
    assert rec.config_path == "configs/synthetic.toml" and rec.unmatched == 0
    assert rec.stats is not None and rec.stats.errors == rec.E
    assert set(ds.columns) >= set(COLUMNS) | {"campaign", "composition"}
    with pytest.raises(KeyError):
        rec["missing"]


def test_series_merges_files_of_one_family(tree: Path) -> None:
    ds = load_results(tree)
    mle = ds.select(decoder="mle", dir=str(tree / "a"))
    assert len(mle.unique("series")) == 1 and mle.unique("d") == [5, 7, 9]
    assert len(mle.unique("file")) == 2
    # Decoders of one setup share 'setup' but not 'series'; other physics differs in both.
    a = ds.select(dir=str(tree / "a"))
    assert len(a.unique("setup")) == 1 and len(a.unique("series")) == 2
    other = ds.select(dir=str(tree / "b"))[0]
    assert other.setup != a[0].setup and other.series not in a.unique("series")
    groups = ds.groups(("series",))
    assert len(groups) == 3
    g = next(g for g in groups if g.data[0].decoder == "avg")
    assert g.info["decoder"] == "avg" and g.info["dir"] == str(tree / "a")


def test_select_semantics(tree: Path) -> None:
    ds = load_results(tree)
    assert len(ds.select(d=[5, 9])) == len(ds.select(d=5)) + len(ds.select(d=9))
    assert len(ds.select(d=range(6, 10))) == len(ds.select(d=[7, 9]))
    assert len(ds.select(p=0.012 * (1 + 1e-12))) == len(ds.select(p_index=1))  # float tolerance
    assert len(ds.select(E=lambda e: e > 10**9)) == 0
    assert len(ds.select(composition="p0.5_l0.5")) == len(ds)  # tag column
    assert len(ds.where(lambda r: r.decoder == "avg")) == len(ds.select(decoder="avg"))
    with pytest.raises(KeyError, match="did you mean 'decoder'"):
        ds.select(decodr="mle")
    with pytest.raises(KeyError):
        ds.group_by("nope")


def test_group_by_arrays_and_csv(tree: Path, tmp_path: Path) -> None:
    ds = load_results(tree)
    groups = ds.group_by("decoder", "d")
    assert list(groups) == [("avg", 5), ("avg", 7), ("avg", 9), ("mle", 5), ("mle", 7), ("mle", 9)]
    assert sum(len(g) for g in groups.values()) == len(ds)
    p, d, decoder, unmatched = ds.arrays("p", "d", "decoder", "unmatched")
    assert p.dtype == np.float64 and d.dtype == np.int64 and decoder.dtype == object
    assert unmatched.dtype == np.int64 and unmatched.shape == (len(ds),)
    assert ds.sorted("p", "d")[0].p == min(r.p for r in ds)
    out = tmp_path / "ds.csv"
    ds.to_csv(out)
    rows = list(csv.DictReader(out.read_text().splitlines()))
    assert len(rows) == len(ds) and float(rows[0]["ler"]) == ds[0].ler
    assert rows[0]["noise"].count(";") == 7
    assert isinstance(ds[1:3], Dataset) and len(ds[1:3]) == 2
    assert len(ds + ds) == 2 * len(ds)


def test_expand_paths(tree: Path) -> None:
    files = expand_paths([tree / "a", str(tree / "**" / "*.json"), tree / "a" / "base.json"])
    assert len(files) == len(set(files)) == 4  # deduplicated, report.json included (skipped later)
    assert expand_paths(str(tree / "nothing*.json")) == []
    with pytest.raises(FileNotFoundError):
        expand_paths(tree / "missing.json")


def test_points_without_statistics_are_skipped(tmp_path: Path) -> None:
    cfg = config_dict(distances=(3,), p=(0.01, 0.02))
    stats = DecoderStats(patterns=10, m=1, shots=10, errors=2, sum_sq=2)
    points = [
        PointResult(d=3, p=0.01, p_index=0, rounds=9, status="done", decoders={"mle": stats}),
        PointResult(d=3, p=0.02, p_index=1, rounds=9, status="done"),
    ]
    write(make_result(cfg, points), tmp_path / "r.json")
    ds = load_results(tmp_path)
    assert len(ds) == 1
    assert [(s.reason, s.detail) for s in ds.skipped] == [("no_statistics", "d=3 p_index=1")]


def test_invalid_result_file_raises(tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text(json.dumps({"format": "atomloss.result/1", "points": []}))
    with pytest.raises(ResultFormatError):
        load_results(tmp_path)


def test_tuple_columns_match_by_element(tree: Path) -> None:
    ds = load_results(tree)
    assert len(ds.select(noise=0.5)) == len(ds)  # the Pauli multipliers
    assert len(ds.select(noise=[0.0, 0.7])) == len(ds.select(dir=str(tree / "b")))  # idle = 0
    assert len(ds.select(noise=lambda t: 0.0 in t)) == len(ds.select(noise=0.0))


def test_empty_selections_chain(tree: Path) -> None:
    empty = load_results(tree).select(variant="SWAP")
    assert len(empty) == 0 and len(empty.select(campaign="x")) == 0
    assert empty.group_by("composition") == {} and empty.unique("campaign") == []
    assert empty.column("ler").shape == (0,)


def test_per_round_of_records(tree: Path) -> None:
    from atomloss.analysis import per_round, per_round_rate

    ds = load_results(tree)
    pr = per_round(ds)
    assert pr.eps.shape == (len(ds),)
    np.testing.assert_allclose(pr.eps, per_round_rate(ds.column("ler"), ds.column("rounds")))
    one = per_round(ds[0])
    assert one.eps[0] == pr.eps[0] and one.se[0] == pr.se[0]


def test_results_of_two_sample_layouts_are_separate_series(tmp_path: Path) -> None:
    """Results of the same config under another sample layout (``rng_layout`` 2) must not merge
    into the series of the current layout: fits would silently pool two sample layouts."""
    from atomloss.analysis import compare, effective_distance

    cfg = config_dict(decoders=("mle",), distances=(5, 7), p=(0.01, 0.012, 0.014))
    write(simulate(cfg, rate, 4000, 1), tmp_path / "this" / "r.json")
    other = simulate(cfg, rate, 4000, 2, m=2)
    other.rng_layout = 2  # a result of another sample layout
    write(other, tmp_path / "other" / "r.json")
    ds = load_results(tmp_path)
    assert ds.unique("rng_layout") == [1, 2]
    assert len(ds.unique("setup")) == 1  # same physics: comparable point by point
    assert len(ds.unique("series")) == 2  # but two families of results
    assert all(len(g.data.unique("rng_layout")) == 1 for g in ds.groups(("series",)))
    fits = effective_distance(ds, min_errors=1)
    assert len(fits) == 4 and all(f.points == 3 for f in fits)
    cmps = compare(ds, {"rng_layout": 1}, {"rng_layout": 2})
    assert len(cmps) == 6 and not any(c.paired for c in cmps)


def test_tag_columns_survive_narrowing_selections(tmp_path: Path) -> None:
    """Tag columns are known from the loaded files, so a sub-selection without the tag still
    accepts it (no KeyError), while typos keep raising."""
    tagged = config_dict(tags={"campaign": "x", "composition": "p0.5_l0.5", "extra": "y"})
    write(simulate(tagged, rate, 1000, 1), tmp_path / "a.json")
    write(simulate(config_dict(), rate, 1000, 2), tmp_path / "b.json")
    ds = load_results(tmp_path)
    plain = ds.select(campaign="synthetic")
    assert len(plain) and "extra" in plain.columns
    assert len(plain.select(extra="y")) == 0 and plain.unique("extra") == [None]
    assert list(plain.group_by("extra")) == [(None,)]
    assert len(plain[:2].select(extra=None)) == 2 and len((plain + ds).select(extra="y")) == 3 * 3
    with pytest.raises(KeyError, match="did you mean 'extra'"):
        plain.select(extar="y")
    assert len(Dataset().select(anything=1)) == 0  # no records, no columns: nothing to check


def test_globs_matching_directories_load_their_files(tree: Path) -> None:
    """``--results 'res/*'`` names directories: their result files are loaded, not dropped."""
    files = expand_paths(str(tree / "*"))
    assert {f.name for f in files} == {"base.json", "base_d9.json", "other.json", "report.json"}
    assert len(load_results(str(tree / "*"))) == len(load_results(tree))


def test_select_accepts_arrays(tree: Path) -> None:
    ds = load_results(tree)
    assert len(ds.select(d=np.array([5, 9]))) == len(ds.select(d=[5, 9]))
    assert len(ds.select(d=np.int64(5))) == len(ds.select(d=5))
