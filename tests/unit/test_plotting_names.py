"""Paper names, the fixed colour / marker identity, compositions, the opt-in style, and that the
light modules never import matplotlib."""

from __future__ import annotations

import subprocess
import sys

import pytest

from atomloss.config.enums import DecoderType, Envelope, Variant
from atomloss.plotting import names, style


def test_decoder_names_and_colours_are_fixed() -> None:
    assert names.DECODER_NAMES == {
        "envelope_mle": "Envelope-MLE",
        "average_mle": "Average-MLE",
        "envelope_matching": "Envelope-Matching",
        "marginal_matching": "Marginal-Matching",
        "naive_matching": "Naive Matching",
        "envelope_bp": "Envelope-BP",
    }
    assert names.DECODER_COLORS == {
        "envelope_mle": "#2a78d6",
        "average_mle": "#e34948",
        "envelope_matching": "#008300",
        "marginal_matching": "#7d286e",
        "naive_matching": "#6f6e69",
        "envelope_bp": "#0aa5a5",
    }
    assert set(names.DECODER_ORDER) == {t.value for t in DecoderType}
    assert set(names.DECODER_LINESTYLES) == set(names.DISTANCE_CMAPS) == set(names.DECODER_ORDER)
    assert names.decoder_color("unknown") == names.decoder_color(None)
    assert names.decoder_linestyle("marginal_matching") == "--"
    assert names.decoder_linestyle("envelope_bp") == "-."


def test_decoder_name() -> None:
    assert names.decoder_name("envelope_mle") == "Envelope-MLE"
    assert names.decoder_name("envelope_mle", "pauli") == "Envelope-MLE"
    assert names.decoder_name("envelope_mle", "remove_gates") == "Envelope-MLE (Remove Gates)"
    assert names.decoder_name("average_mle", None, "average_mle") == "Average-MLE"
    assert names.decoder_name("average_mle", None, "avg2") == "Average-MLE [avg2]"
    assert names.decoder_name(None, None, "x") == "x"
    assert {
        e.value: n
        for e, n in ((Envelope.PAULI, "Pauli Envelope"), (Envelope.REMOVE_GATES, "Remove Gates"))
    } == names.ENVELOPE_NAMES


def test_variants_and_codes() -> None:
    assert names.VARIANT_NAMES == {
        "SWAP": "Swap",
        "MIDSWAP": "Mid-SWAP",
        "METEOR": "Meteor",
        "METEORSWAP": "Meteor-Swap",
        "TORIC_MIDSWAP": "Toric Mid-SWAP",
        "ROTATED": "Rotated",
    }
    assert set(names.VARIANT_NAMES) == {v.value for v in Variant}
    markers = names.CODE_MARKERS
    assert set(markers) == set(names.CODE_NAMES) == set(names.CODE_DIRS)
    assert len(set(markers.values())) == len(markers)  # one marker per code
    assert markers["SWAP"] == "o" and markers["MIDSWAP"] == "x"
    assert names.code_dir("MIDSWAP") == "mid_swap" and names.code_dir("NEW") == "new"
    assert names.code_marker("NEW") == "o" and names.code_name("NEW") == "NEW"
    assert set(names.CODE_COLORS) <= set(markers)
    assert names.code_color("MIDSWAP") == names.DECODER_COLORS["envelope_mle"]
    assert names.code_color("NEW") == names.decoder_color(None)


def test_code_key() -> None:
    noise = [0.5] * 8
    assert names.code_key("MIDSWAP", "MEMORY", noise) == "MIDSWAP"
    assert names.code_key("MIDSWAP", "TRANSVERSAL_CNOT", noise) == "TRANSVERSAL_CNOT"
    assert names.code_key("ROTATED", "TELEPORTATION", noise) == "TELEPORTATION"
    idle_free = [0.5, 0.5, 0.5, 0.5, 0.0, 0.25, 0.0, 0.25]
    assert names.code_key("ROTATED", "TELEPORTATION", idle_free) == "TELEPORTATION_NO_IDLING"
    assert names.code_key("ROTATED", "TELEPORTATION") == "TELEPORTATION"


def test_compositions() -> None:
    assert names.parse_composition("p0.3_l0.7") == (0.3, 0.7)
    assert names.parse_composition("p0.001_l0.999") == (0.001, 0.999)
    assert names.parse_composition("p1_l0") == (1.0, 0.0)
    assert names.parse_composition("fixed") is None and names.parse_composition(None) is None
    assert names.loss_contribution("p0.0_l1.0") == 1.0
    assert names.composition_name(0.3, 0.7) == "p0.3_l0.7"
    assert names.composition_name(1, 0) == "p1.0_l0.0"
    assert names.composition_label("p0.2_l0.8") == r"$\eta=0.8$"
    assert names.composition_label("p0.2_l0.8", math_text=False) == "η = 0.8"
    assert names.composition_label("other") == "other"


@pytest.mark.parametrize(
    ("noise", "expected"),
    [
        ([1e-8] * 5 + [0.5] * 3, "p0.0_l1.0"),
        ([0.3] * 5 + [0.35] * 3, "p0.3_l0.7"),
        ([0.3, 0.3, 0.3, 0.3, 0.0, 0.35, 0.0, 0.35], "p0.3_l0.7"),  # no idling
        ([1.0] * 5 + [0.0] * 3, "p1.0_l0.0"),
        ([0.5] * 5 + [0.5] * 3, None),  # loss != (1 - X) / 2
        ([0.5, 0.4, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25], None),
        ([0.5] * 7, None),
    ],
)
def test_pauli_loss_composition(noise: list[float], expected: str | None) -> None:
    assert names.pauli_loss_composition(noise) == expected


def test_paper_style_is_opt_in_and_scoped() -> None:
    import matplotlib

    before = dict(matplotlib.rcParams)
    with style.paper_style():
        assert matplotlib.rcParams["font.size"] == style.PAPER_RC["font.size"]
        assert matplotlib.rcParams["font.family"] == ["serif"]
        assert matplotlib.rcParams["xtick.direction"] == "in"
        assert not matplotlib.rcParams["text.usetex"]
    assert dict(matplotlib.rcParams) == before


def test_paper_rc_without_scienceplots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(style, "has_scienceplots", lambda: False)
    rc = style.paper_rc()
    assert rc["xtick.direction"] == "in" and rc["legend.frameon"] is False
    assert rc["font.size"] == style.PAPER_RC["font.size"] and "axes.prop_cycle" not in rc


def test_use_paper(monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib

    with matplotlib.rc_context():
        style.use_paper()
        assert matplotlib.rcParams["savefig.dpi"] == 300


def test_light_modules_do_not_import_matplotlib() -> None:
    code = (
        "import sys\n"
        "import atomloss.plotting, atomloss.plotting.names, atomloss.plotting.style\n"
        "import atomloss.analysis, atomloss.cli, atomloss.cli.plot\n"
        "atomloss.cli.build_parser()\n"
        "bad = [m for m in ('matplotlib', 'scienceplots') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "assert callable(atomloss.plotting.threshold_vs_composition)\n"
        "assert 'matplotlib' not in sys.modules  # lazy: the function imports matplotlib on use\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_lazy_exports() -> None:
    import atomloss.plotting as qp

    for name in qp.__all__:
        assert getattr(qp, name) is not None
    assert set(qp.__all__) == {"names", "style", *qp._LAZY}  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(AttributeError):
        _ = qp.does_not_exist  # pyright: ignore[reportAttributeAccessIssue]
