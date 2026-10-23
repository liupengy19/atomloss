"""atomloss gen: --list, writing, --check, --force, manifests and exit codes."""

from __future__ import annotations

from pathlib import Path

import pytest

from atomloss.cli import main
from atomloss.config import load_config

SPEC = """\
schema = "atomloss.spec/1"
out = "configs/{name}/{{variant}}/{{composition}}.toml"
manifest = "configs/{name}/manifest.txt"
combine_axes_into_decoders = ["decoder"]

[base]
sampling.seed = 5
sweep = {{ distances = [3], p = [0.01, 0.02] }}

[axes.variant]
swap = {{ code = {{ variant = "SWAP", x_order = ["N0", "N3"], z_order = ["Z0", "Z3"] }} }}
meteor = {{ code = {{ variant = "METEOR" }} }}

[axes.composition]
type = "pauli_loss_mix"
pauli = [0.0, 1.0]

[axes.decoder]
naive = {{ decoders.naive_matching = {{ type = "naive_matching" }} }}
mle = {{ decoders.envelope_mle = {{ type = "envelope_mle" }} }}
"""


def write_spec(tmp_path: Path, name: str = "demo", text: str = SPEC) -> Path:
    path = tmp_path / "specs" / f"{name}.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text.format(name=name))
    return path


def gen(tmp_path: Path, *args: str) -> int:
    return main(["gen", *args, "--out-dir", str(tmp_path)])


def test_list_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = write_spec(tmp_path)
    assert gen(tmp_path, str(spec), "--list") == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == [
        "configs/demo/swap/p0.0_l1.0.toml",
        "configs/demo/swap/p1.0_l0.0.toml",
        "configs/demo/meteor/p0.0_l1.0.toml",
        "configs/demo/meteor/p1.0_l0.0.toml",
    ]
    assert "4 configs" in err and not (tmp_path / "configs").exists()


def test_write_check_and_force(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = write_spec(tmp_path)
    assert gen(tmp_path, str(spec)) == 0
    assert "4 configs (4 written, 0 unchanged), manifest configs/demo/manifest.txt written" in (
        capsys.readouterr().out
    )
    cfg = load_config(tmp_path / "configs/demo/swap/p0.0_l1.0.toml")
    assert list(cfg.decoders) == ["naive_matching", "envelope_mle"]
    assert (tmp_path / "configs/demo/manifest.txt").read_text().splitlines()[2:] == [
        "swap/p0.0_l1.0.toml",
        "swap/p1.0_l0.0.toml",
        "meteor/p0.0_l1.0.toml",
        "meteor/p1.0_l0.0.toml",
    ]
    assert gen(tmp_path, str(spec), "--check") == 0
    assert "up to date" in capsys.readouterr().out

    # The spec changes: --check sees the difference, writing refuses to overwrite.
    spec.write_text(SPEC.format(name="demo").replace("sampling.seed = 5", "sampling.seed = 6"))
    assert gen(tmp_path, str(spec), "--check") == 1
    out = capsys.readouterr().out
    assert "4 difference(s)" in out and "differs: configs/demo/meteor/p1.0_l0.0.toml" in out
    assert gen(tmp_path, str(spec)) == 1
    assert "use --force" in capsys.readouterr().out
    assert load_config(tmp_path / "configs/demo/swap/p0.0_l1.0.toml").sampling.seed == 5
    assert gen(tmp_path, str(spec), "--force") == 0
    assert load_config(tmp_path / "configs/demo/swap/p0.0_l1.0.toml").sampling.seed == 6
    capsys.readouterr()

    (tmp_path / "configs/demo/manifest.txt").write_text("swap/p0.0_l1.0.toml\n")
    (tmp_path / "configs/demo/old.toml").write_text("")
    assert gen(tmp_path, str(spec), "--check") == 1
    out = capsys.readouterr().out
    assert "manifest differs: configs/demo/manifest.txt" in out
    assert "stale (not planned by the spec): configs/demo/old.toml" in out
    assert gen(tmp_path, str(spec)) == 0  # rewrites the manifest, only warns about old.toml
    assert "warning: stale" in capsys.readouterr().out


def test_several_specs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = write_spec(tmp_path, "a"), write_spec(tmp_path, "b")
    assert gen(tmp_path, str(a), str(b)) == 0
    assert gen(tmp_path, str(a), str(b), "--check") == 0
    capsys.readouterr()
    clash = write_spec(tmp_path, "c", SPEC.replace("configs/{name}/", "configs/a/"))
    assert gen(tmp_path, str(a), str(clash), "--list") == 3
    assert "is planned by both" in capsys.readouterr().err


def test_config_warnings_are_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = SPEC.replace('x_order = ["N0", "N3"], z_order = ["Z0", "Z3"]', 'x_order = ["N0"]')
    spec = write_spec(tmp_path, text=text)
    assert gen(tmp_path, str(spec), "--list") == 0
    err = capsys.readouterr().err
    assert err.count("warning:") == 1  # SWAP with a fixed order; p1.0_l0.0 has no loss
    assert "configs/demo/swap/p0.0_l1.0.toml: decoders.envelope_mle: Envelope-MLE" in err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("schema = 1\n", "schema: unsupported schema"),
        (SPEC.replace("pauli = [0.0, 1.0]", "pauli = [0.0, 0.0]"), "two shares give"),
        (SPEC.replace('variant = "METEOR"', 'variant = "METEORR"'), "unknown Variant"),
        (SPEC.replace("[axes.decoder]", "[axes.decoders]"), "combine_axes_into_decoders: no axis"),
    ],
)
def test_invalid_specs_exit_3(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, message: str
) -> None:
    spec = write_spec(tmp_path, text=text)
    assert gen(tmp_path, str(spec)) == 3
    assert message in capsys.readouterr().err
    assert gen(tmp_path, str(tmp_path / "missing.toml")) == 3


def test_invalid_toml_names_the_file_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = write_spec(tmp_path, text="schema = [")
    assert gen(tmp_path, str(spec)) == 3
    err = capsys.readouterr().err
    assert "invalid TOML" in err and err.count("demo.toml") == 1, err
