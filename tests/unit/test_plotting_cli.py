"""Smoke tests of 'atomloss plot' on synthetic result files."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from test_plotting_figures import write_campaign

from atomloss.cli import main

PNG = b"\x89PNG"


@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_campaign(tmp_path_factory.mktemp("plot_cli"))


def plot(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = main(["plot", *argv])
    _, err = capsys.readouterr()
    return code, err


@pytest.mark.parametrize(
    ("kind", "where", "extra"),
    [
        ("ler", "near", ["--select", "composition=p0.5_l0.5", "--select", "variant=SWAP"]),
        ("per-round", "near", ["--select", "composition=p0.5_l0.5", "--by", "variant"]),
        ("threshold-vs-composition", "near", ["--bootstrap", "5", "--style", "paper"]),
        (
            "collapse",
            "near",
            [
                "--select",
                "composition=p0.0_l1.0",
                "--select",
                "variant=SWAP",
                "--select",
                "decoder=mle",
                "--bootstrap",
                "5",
                "--distances",
                "5,7,9",
            ],
        ),
        ("effective-distance", "sweep", ["--d", "5,7"]),
        ("effective-distance", "sweep", ["--x", "relative", "--distances", "3,5,7"]),
        (
            "effective-distance",
            "sweep",
            ["--x", "distance", "--composition", "p0.0_l1.0", "--method", "glm"],
        ),
        (
            "distance-scaling",
            "scaling",
            [
                "--ratio-a",
                "decoder=avg",
                "variant=SWAP",
                "--ratio-b",
                "decoder=mle",
                "variant=MIDSWAP",
            ],
        ),
        ("compare", "sweep", ["--a", "mle", "--b", "decoder=avg", "--select", "variant=SWAP"]),
        ("compare", "sweep", ["--a", "mle", "--b", "avg", "--x", "composition", "--per-round"]),
        ("cube", "sweep", ["--d", "7", "--p-index", "2", "--select", "composition=p0.0_l1.0"]),
        (
            "square",
            "sweep",
            [
                "--d",
                "5",
                "--p",
                "0.01",
                "--select",
                "composition=p0.5_l0.5",
                "--protocol",
                "0",
                "--title",
                "square",
            ],
        ),
        ("panels", "sweep", ["--kind", "relative", "--distances", "3,5,7"]),
        ("panels", "sweep", ["--composition", "p1.0_l0.0", "--dpi", "50"]),
    ],
)
def test_every_kind_writes_a_png(
    capsys: pytest.CaptureFixture[str],
    campaign: Path,
    tmp_path: Path,
    kind: str,
    where: str,
    extra: list[str],
) -> None:
    out = tmp_path / "fig.png"
    dpi = [] if "--dpi" in extra else ["--dpi", "30"]
    code, err = plot(capsys, kind, "--results", str(campaign / where), "-o", str(out), *dpi, *extra)
    assert code == 0, err
    assert out.read_bytes().startswith(PNG)
    assert list(tmp_path.iterdir()) == [out]  # atomic write: no temp files left


def test_threshold_table(
    capsys: pytest.CaptureFixture[str], campaign: Path, tmp_path: Path
) -> None:
    table = tmp_path / "thr.toml"
    code, err = plot(
        capsys,
        "threshold-vs-composition",
        "--results",
        str(campaign / "near" / "**" / "*.json"),
        "--bootstrap",
        "0",
        "--jobs",
        "2",
        "--table",
        str(table),
        "-o",
        str(tmp_path / "thr.pdf"),
    )
    assert code == 0, err
    data = tomllib.loads(table.read_text())
    assert data["schema"] == "atomloss.thresholds/1"
    assert set(data["envelope_mle"]) == {"swap", "mid_swap"}
    assert (tmp_path / "thr.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["ler", "--select", "variant=NOPE"], "no records match"),
        (["ler", "--select", "varaint=SWAP"], "did you mean"),
        (["cube", "--d", "5", "--select", "variant=SWAP"], "vertex"),
        (["effective-distance", "--x", "distance"], "expected one composition"),
        (["distance-scaling", "--ratio-a", "decoder=avg"], "go together"),
        (["effective-distance", "--d", "5,x"], "comma-separated integers"),
    ],
)
def test_input_errors_exit_3(
    capsys: pytest.CaptureFixture[str],
    campaign: Path,
    tmp_path: Path,
    argv: list[str],
    message: str,
) -> None:
    out = tmp_path / "fig.png"
    code, err = plot(
        capsys, argv[0], "--results", str(campaign / "sweep"), "-o", str(out), *argv[1:]
    )
    assert code == 3 and message in err, err
    assert not out.exists()


def test_bad_inputs(capsys: pytest.CaptureFixture[str], campaign: Path, tmp_path: Path) -> None:
    code, err = plot(capsys, "ler", "--results", str(tmp_path / "missing.json"), "-o", "x.png")
    assert code == 3 and "no such file" in err
    code, err = plot(
        capsys, "ler", "--results", str(campaign / "near"), "-o", str(tmp_path / "f.txt")
    )
    assert code == 3 and "unsupported figure format" in err
    empty = tmp_path / "empty"
    empty.mkdir()
    code, err = plot(capsys, "ler", "--results", str(empty), "-o", str(tmp_path / "f.png"))
    assert code == 3 and "no result records" in err
