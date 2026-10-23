"""Smoke tests of 'atomloss analyze' on synthetic result files."""

from __future__ import annotations

import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss.analysis import collapse_model, ler_from_per_round
from atomloss.analysis.table import format_table, format_value
from atomloss.cli import main
from atomloss.cli.analyze import parse_criteria, parse_value

THETA = np.array([0.02, 1.2, 0.02, 0.6, 3.0])


def rate(label: str, d: int, p: float) -> float:
    theta = THETA + np.array([0.0 if label == "mle" else -0.001, 0, 0, 0, 0])
    return float(ler_from_per_round(collapse_model(theta, p, d), 3 * d)[()])


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cli")
    cfg = config_dict(
        decoders=("mle", "avg"), distances=(5, 7, 9), p=tuple(np.linspace(0.016, 0.024, 5))
    )
    write(simulate(cfg, rate, 20_000, 5), root / "near" / "r.json")
    return root


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["analyze", *argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize(
    ("analysis", "extra", "header"),
    [
        ("per-round", [], "eps"),
        ("effective-distance", [], "slope"),
        ("effective-distance", ["--method", "glm", "--mean-over-d"], "relative"),
        ("threshold", ["--bootstrap", "20"], "pc"),
        ("crossing", ["--bootstrap", "20", "--pairs", "5,9"], "pc_lo"),
        ("distance-scaling", ["--select", "p_index=4"], "lam"),
        ("compare", ["--a", "mle", "--b", "decoder=avg"], "ratio"),
        ("timeouts", ["--all"], "ler_hi"),
    ],
)
def test_every_analysis_prints_a_table(
    capsys: pytest.CaptureFixture[str], results: Path, analysis: str, extra: list[str], header: str
) -> None:
    code, out, _ = run(capsys, analysis, "--results", str(results / "**" / "*.json"), *extra)
    assert code == 0, out
    lines = out.splitlines()
    assert any(header in line.split() for line in lines[:3]), out
    assert len(lines) >= 3


def test_threshold_output_files(
    capsys: pytest.CaptureFixture[str], results: Path, tmp_path: Path
) -> None:
    rows = {}
    for suffix in (".csv", ".toml", ".json"):
        out_file = tmp_path / f"thr{suffix}"
        code, _, err = run(
            capsys,
            "threshold",
            "--results",
            str(results),
            "--bootstrap",
            "0",
            "--out",
            str(out_file),
        )
        assert code == 0 and "wrote 2 rows" in err
        if suffix == ".csv":
            rows[suffix] = list(csv.DictReader(out_file.read_text().splitlines()))
        elif suffix == ".toml":
            rows[suffix] = tomllib.loads(out_file.read_text())["rows"]
        else:
            rows[suffix] = json.loads(out_file.read_text())
    pcs = [sorted(float(r["pc"]) for r in rows[s]) for s in (".csv", ".toml", ".json")]
    assert pcs[0] == pcs[1] == pcs[2]
    assert abs(pcs[0][1] - THETA[0]) < 0.002
    assert rows[".toml"][0]["distances"] == [5, 7, 9] and rows[".json"][0]["pc_boot_se"] is None


def test_select_and_by(capsys: pytest.CaptureFixture[str], results: Path) -> None:
    code, out, _ = run(
        capsys,
        "effective-distance",
        "--results",
        str(results),
        "--select",
        "decoder=mle",
        "--select",
        "d=5,9",
        "--by",
        "decoder",
        "--by",
        "d",
    )
    assert code == 0
    body = out.splitlines()
    assert body[0].startswith("campaign=synthetic") and "decoder=mle" in body[0]
    assert len(body) == 1 + 2 + 2  # constants, header, rule, two rows


def test_errors_exit_3(capsys: pytest.CaptureFixture[str], results: Path, tmp_path: Path) -> None:
    code, _, err = run(capsys, "per-round", "--results", str(tmp_path / "nothing"))
    assert code == 3 and "no such file" in err
    code, _, err = run(capsys, "per-round", "--results", str(tmp_path / "*.json"))
    assert code == 3 and "no result records" in err
    code, _, err = run(capsys, "per-round", "--results", str(results), "--select", "decodr=mle")
    assert code == 3 and "did you mean 'decoder'" in err
    code, _, err = run(capsys, "per-round", "--results", str(results), "--select", "d=11")
    assert code == 3 and "no records match" in err
    code, _, err = run(capsys, "per-round", "--results", str(results), "--select", "d")
    assert code == 3 and "KEY=VALUE" in err
    code, _, err = run(
        capsys, "threshold", "--results", str(results), "--out", str(tmp_path / "x.txt")
    )
    assert code == 3 and "unsupported output format" in err


def test_parse_helpers() -> None:
    assert parse_value("5") == 5 and parse_value("0.5") == 0.5 and parse_value("True") is True
    assert parse_value("p0.5_l0.5") == "p0.5_l0.5"
    assert parse_criteria(["d=5,7", "variant=MIDSWAP"]) == {"d": [5, 7], "variant": "MIDSWAP"}
    assert parse_criteria(["mle"], bare="decoder") == {"decoder": "mle"}


def test_format_table() -> None:
    rows = [
        {"series": "s1", "decoder": "a", "x": 0.0123456, "x_se": 0.00031, "n": 3},
        {"series": "s2", "decoder": "b", "x": 1.5, "x_se": float("nan"), "n": 3},
    ]
    text = format_table(rows, ["series", "decoder", "x±", "n"])
    lines = text.splitlines()
    assert lines[0] == "n=3"  # constant column moved to the header
    assert "series" not in lines[1]  # dropped: 'decoder' already tells the rows apart
    assert "0.01235 ± 0.00031" in text and "1.5" in text
    assert format_value(None) == "-" and format_value(True) == "yes"
    assert format_table([]) == "(no rows)"


def test_threshold_jobs_do_not_change_results(
    capsys: pytest.CaptureFixture[str], results: Path
) -> None:
    outputs = []
    for jobs in ("1", "2"):
        code, out, _ = run(
            capsys, "threshold", "--results", str(results), "--bootstrap", "30", "--jobs", jobs
        )
        assert code == 0
        outputs.append(out)
    assert outputs[0] == outputs[1]
