"""Every figure function of atomloss.plotting renders on synthetic result files, and draws the
numbers of the analysis it shows (thresholds, effective distances, ratios)."""

from __future__ import annotations

import io
import os
import tomllib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss import analysis as qa, plotting as qp
from atomloss.analysis import collapse_model, ler_from_per_round
from atomloss.plotting.common import (
    BOUND_RING,
    LinePoint,
    SeriesInfo,
    draw_lines,
    grid_shape,
    new_figure,
)

COMPOSITIONS = {"p0.0_l1.0": 0.024, "p0.5_l0.5": 0.020, "p1.0_l0.0": 0.016}  # -> threshold
VARIANTS = ("SWAP", "MIDSWAP", "METEOR", "METEORSWAP")


def _shift(label: str, variant: str) -> float:
    return (-0.001 if label == "avg" else 0.0) + (
        -0.0005 if variant in ("SWAP", "METEORSWAP") else 0
    )


def near_rate(pc: float, variant: str):
    def rate(label: str, d: int, p: float) -> float:
        theta = np.array([pc + _shift(label, variant), 1.2, 0.02, 0.6, 3.0])
        return float(ler_from_per_round(collapse_model(theta, p, d), 3 * d)[()])

    return rate


def low_rate(gain: float, variant: str):
    def rate(label: str, d: int, p: float) -> float:
        factor = (1.6 if label == "avg" else 1.0) * (1.3 if variant.endswith("SWAP") else 1.0)
        eps = min(0.3, 0.02 * gain * factor * (p / 0.012) ** ((d + 1) / 2))
        return float(ler_from_per_round(eps, 3 * d)[()])

    return rate


def _config(variant: str, composition: str, campaign: str, **kw: object) -> dict:
    cfg = config_dict(
        variant=variant,
        decoders=("mle", "avg"),
        tags={"campaign": campaign, "composition": composition},
        **kw,  # pyright: ignore[reportArgumentType]
    )
    if variant.startswith("METEOR"):
        cfg["code"]["x_order"], cfg["code"]["z_order"] = ["N0"], ["Z0"]
    # pauli_loss_mix multipliers: Pauli fields X (1e-8 for X = 0), loss fields Y / 2.
    x, y = (float(v) for v in composition[1:].split("_l"))
    pauli = {k: max(x, 1e-8) for k in ("reset", "gate1", "gate2", "measure", "idle_pauli")}
    cfg["noise"] = {**pauli, "loss": y / 2, "idle_loss": y / 2, "herald_flip": y / 2}
    return cfg


def write_campaign(root: Path) -> Path:
    """near (thresholds), sweep (effective distances; also the cube at d = 7), scaling (one p)
    and extra (pure loss at d = 11 on its own grid)."""
    seed = 0
    for comp, pc in COMPOSITIONS.items():
        for variant in ("SWAP", "MIDSWAP"):
            seed += 1
            cfg = _config(
                variant,
                comp,
                "near",
                distances=(5, 7, 9),
                p=tuple(np.linspace(pc - 0.004, pc + 0.004, 5)),
            )
            write(
                simulate(cfg, near_rate(pc, variant), 20_000, seed),
                root / f"near/{variant}/{comp}.json",
            )
        gain = {"p0.0_l1.0": 0.5, "p0.5_l0.5": 1.0, "p1.0_l0.0": 2.0}[comp]
        for variant in VARIANTS:
            seed += 1
            cfg = _config(
                variant, comp, "sweep", distances=(3, 5, 7), p=(0.008, 0.009, 0.010, 0.011, 0.012)
            )
            write(
                simulate(cfg, low_rate(gain, variant), 20_000, seed),
                root / f"sweep/{variant}/{comp}.json",
            )
    for variant in ("SWAP", "MIDSWAP"):
        seed += 1
        cfg = _config(variant, "p0.5_l0.5", "scaling", distances=(3, 5, 7, 9), p=(0.012,))
        write(simulate(cfg, low_rate(1.0, variant), 50_000, seed), root / f"scaling/{variant}.json")
        seed += 1
        cfg = _config(variant, "p0.0_l1.0", "extra", distances=(11,), p=(0.008, 0.01, 0.012))
        write(simulate(cfg, low_rate(0.5, variant), 50_000, seed), root / f"extra/{variant}.json")
    return root


@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_campaign(tmp_path_factory.mktemp("plotting"))


@pytest.fixture(scope="module")
def near(campaign: Path) -> qa.Dataset:
    return qa.load_results(campaign / "near")


@pytest.fixture(scope="module")
def sweep(campaign: Path) -> qa.Dataset:
    return qa.load_results(campaign / "sweep")


@pytest.fixture(scope="module")
def near_fits(near: qa.Dataset) -> list[qa.ThresholdFit]:
    return qp.fit_thresholds(near, bootstrap=10)


@pytest.fixture(autouse=True)
def clean_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Figures are rendered in memory: nothing may be written to the working directory."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    yield
    assert os.listdir(work) == []


def render(fig: object) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=40)  # pyright: ignore[reportAttributeAccessIssue]
    data = buf.getvalue()
    assert data.startswith(b"\x89PNG") and len(data) > 2000
    return data


def marker_y(fig: object) -> list[float]:
    """y of every marker-only line (the points of draw_lines; not error-bar caps or the rings
    around fits on a bound)."""
    out = []
    for ax in fig.axes:  # pyright: ignore[reportAttributeAccessIssue]
        for line in ax.get_lines():
            marker = line.get_marker()
            if line.get_gid() == BOUND_RING:
                continue
            if line.get_linestyle() == "None" and marker not in (None, "None", "none", "_", "|"):
                out += [float(v) for v in line.get_ydata()]
    return out


def legend_texts(ax: object) -> list[str]:
    legend = ax.get_legend()  # pyright: ignore[reportAttributeAccessIssue]
    assert legend is not None
    return [t.get_text() for t in legend.get_texts()]


def texts(fig: object) -> list[str]:
    return [t.get_text() for ax in fig.axes for t in ax.texts]  # pyright: ignore[reportAttributeAccessIssue]


# ------------------------------------------------------------------------------------------------


def test_figures_are_not_registered_with_pyplot(near: qa.Dataset) -> None:
    fig = qp.ler_vs_p(near.select(composition="p0.5_l0.5", variant="SWAP"))
    assert fig.canvas.manager is None  # built without pyplot: nothing to close


@pytest.mark.parametrize("per_round", [False, True])
def test_ler_vs_p(near: qa.Dataset, per_round: bool) -> None:
    sub = near.select(composition="p0.5_l0.5")
    fig = qp.ler_vs_p(sub, per_round=per_round)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 4  # 2 variants x 2 decoders
    render(fig)
    labels = legend_texts(fig.axes[0])
    # The fitted slope is the per-round effective distance (not the slope of whole-circuit P).
    assert any(r"d_{\mathrm{eff}}=" in t for t in labels) and any("d=9" in t for t in labels)


def test_ler_vs_p_grouped(near: qa.Dataset) -> None:
    fig = qp.ler_vs_p(near.select(composition="p0.5_l0.5"), by=("variant",), fit=False)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 2
    render(fig)


def test_threshold_vs_composition_draws_the_fits(
    near: qa.Dataset, near_fits: list[qa.ThresholdFit]
) -> None:
    fig = qp.threshold_vs_composition(near, fits=near_fits)
    render(fig)
    plotted = sorted(marker_y(fig))
    expected = sorted(100.0 * f.pc for f in near_fits if f.fit is not None)
    assert len(expected) == 12 and np.allclose(plotted, expected)
    # Mid-SWAP Envelope-MLE at p0.5_l0.5 has the planted threshold 0.020.
    infos = qp.series_info(near)
    for f in near_fits:
        info = infos[f.key["series"]]
        if (info.decoder_type, info.code, info.composition) == (
            "envelope_mle",
            "MIDSWAP",
            "p0.5_l0.5",
        ):
            assert f.fit is not None and abs(f.pc - 0.020) < 6e-4
    legend = legend_texts(fig.axes[0])
    assert legend[:4] == ["Envelope-MLE", "Average-MLE", "Swap", "Mid-SWAP"]


def test_threshold_vs_composition_fits_itself(near: qa.Dataset) -> None:
    fig = qp.threshold_vs_composition(near.select(variant="MIDSWAP", decoder="mle"), bootstrap=0)
    assert len(marker_y(fig)) == 3


def test_collapse(near: qa.Dataset) -> None:
    sub = near.select(composition="p0.0_l1.0", variant="MIDSWAP", decoder="mle")
    fig = qp.collapse(sub, bootstrap=10)
    assert len(fig.axes) == 2
    render(fig)
    assert any("p_c=" in t for t in texts(fig))
    two = qp.collapse(near.select(composition="p0.0_l1.0", variant="MIDSWAP"), bootstrap=0)
    assert len(two.axes) == 4


def test_write_thresholds(
    near: qa.Dataset, near_fits: list[qa.ThresholdFit], tmp_path: Path
) -> None:
    qp.write_thresholds(tmp_path / "t.toml", near, near_fits, source="synthetic")
    table = tomllib.loads((tmp_path / "t.toml").read_text())
    assert table["schema"] == "atomloss.thresholds/1"
    entry = table["envelope_mle"]["mid_swap"]["p0.5_l0.5"]
    assert {"pc", "pc_err", "pc_lo", "pc_hi", "nu"} <= set(entry)
    assert set(table["average_mle"]["swap"]) == set(COMPOSITIONS)
    qp.write_thresholds(tmp_path / "t.csv", near, near_fits)
    header = (tmp_path / "t.csv").read_text().splitlines()[0].split(",")
    assert header[:4] == ["decoder_type", "decoder_name", "code", "code_name"] and "pc" in header
    with pytest.raises(ValueError, match="two threshold fits"):
        qp.threshold_table(near + near, list(near_fits) + list(near_fits))


def test_effective_distance_vs_composition(sweep: qa.Dataset) -> None:
    memory = sweep.select(variant=["SWAP", "MIDSWAP"])
    results = qp.effective_distances(memory)
    fig = qp.effective_distance_vs_composition(memory, d=7, results=results)
    render(fig)
    expected = sorted(r.slope for r in results if r.d == 7)
    assert np.allclose(sorted(marker_y(fig)), expected)
    assert all(abs(v - 4.0) < 0.6 for v in expected)  # planted slope (d + 1) / 2
    grid = qp.effective_distance_vs_composition(memory)
    shown = [ax for ax in grid.axes if ax.get_visible()]
    assert len(shown) == 3
    assert sum(ax.get_legend() is not None for ax in shown) == 1  # one legend, not one per panel
    with pytest.raises(ValueError, match="no effective-distance fit at d"):
        qp.effective_distance_vs_composition(memory, d=11)


def test_relative_distance(sweep: qa.Dataset) -> None:
    rel = qp.relative_distances(sweep, distances=(3, 5, 7))
    assert len(rel) == 24 and all(0.4 < r.value < 0.9 for r in rel)
    fig = qp.relative_distance_vs_composition(sweep, distances=(3, 5, 7))
    render(fig)
    assert np.allclose(sorted(marker_y(fig)), sorted(r.value for r in rel))
    with pytest.raises(ValueError, match="no effective-distance fit at d"):
        qp.relative_distances(sweep, distances=(3, 9))


def test_effective_distance_vs_distance_joins_series(campaign: Path) -> None:
    ds = qa.load_results([campaign / "sweep", campaign / "extra"]).select(composition="p0.0_l1.0")
    fig = qp.effective_distance_vs_distance(ds.select(variant=["SWAP", "MIDSWAP"]))
    render(fig)
    ax = fig.axes[0]
    assert list(ax.get_xticks()) == [3, 5, 7, 11]
    labels = legend_texts(ax)
    assert labels[-1] == r"$d_{\mathrm{eff}}=d$"
    with pytest.raises(ValueError, match="expected one composition"):
        qp.effective_distance_vs_distance(qa.load_results(campaign / "sweep"))


def test_duplicate_points_are_an_error(near: qa.Dataset, sweep: qa.Dataset) -> None:
    both = near.select(variant="SWAP") + sweep.select(variant="SWAP")
    with pytest.raises(ValueError, match="two series of line"):
        qp.effective_distance_vs_composition(both, d=5)


def test_distance_scaling(campaign: Path) -> None:
    ds = qa.load_results(campaign / "scaling")
    ratio = ({"decoder": "avg", "variant": "SWAP"}, {"decoder": "mle", "variant": "MIDSWAP"})
    fig = qp.distance_scaling(ds, ratio=ratio)
    render(fig)
    legend = legend_texts(fig.axes[0])
    assert len(legend) == 4 and all(r"\Lambda=" in t for t in legend)
    # Decoder order of the paper (Envelope-MLE first), then code (Swap, Mid-SWAP).
    assert [t.split(":")[0] for t in legend] == [
        "Envelope-MLE, Swap",
        "Envelope-MLE, Mid-SWAP",
        "Average-MLE, Swap",
        "Average-MLE, Mid-SWAP",
    ]
    cmp = qa.compare_records(
        ds.select(decoder="avg", variant="SWAP", d=9)[0],
        ds.select(decoder="mle", variant="MIDSWAP", d=9)[0],
        per_round=True,
    )
    assert any(t.startswith(f"{cmp.value:.1f}×") for t in texts(fig))
    assert 1.5 < cmp.value < 2.7  # planted 1.6 * 1.3


def test_decoder_ratios(sweep: qa.Dataset) -> None:
    memory = sweep.select(variant=["SWAP", "MIDSWAP"])
    by_p = qp.decoder_ratios(memory.select(composition="p0.5_l0.5"), "mle", "avg")
    render(by_p)
    assert by_p.get_suptitle() == "Envelope-MLE / Average-MLE"
    cmps = qa.compare(memory, "mle", "avg", per_round=True)  # planted: eps ratio 1 / 1.6
    assert cmps and all(c.paired for c in cmps)
    assert sum(ax.get_legend() is not None for ax in by_p.axes if ax.get_visible()) == 1
    fig = qp.decoder_ratios(memory, "mle", "avg", x="composition", comparisons=cmps)
    render(fig)
    assert sum(ax.get_legend() is not None for ax in fig.axes if ax.get_visible()) == 1
    middle = sorted(c.value for c in cmps if c.a.p_index == 2)
    assert np.allclose(sorted(marker_y(fig)), middle)
    assert all(abs(v - 1 / 1.6) < 0.12 for v in middle)
    with pytest.raises(ValueError, match="no matched records"):
        qp.decoder_ratios(memory, "mle", "avg", d=11)


def test_configuration_cube_and_square(sweep: qa.Dataset) -> None:
    ds = sweep.select(composition="p0.0_l1.0")
    records = qp.cube_records(ds, d=7, p_index=2)
    assert len(records) == 8
    edges = qp.cube_edges(records)
    assert len(edges) == 12 and {e.axis for e in edges} == {"decoder", "schedule", "protocol"}
    fig = qp.configuration_cube(ds, d=7, p_index=2)
    render(fig)
    shown = texts(fig)
    for e in edges:
        assert any(t.startswith(f"{e.factor:.2f}×") for t in shown)
    dec = [e.factor for e in edges if e.axis == "decoder"]
    assert all(1.2 < v < 2.2 for v in dec)  # Average-MLE is 1.6x worse
    rows = qp.cube_rows(records, edges)
    assert [r["kind"] for r in rows].count("vertex") == 8
    square = qp.decoder_schedule_ablation(ds, d=7, p_index=2)
    render(square)
    assert sum("×" in t for t in texts(square)) == 5
    with pytest.raises(ValueError, match="vertex"):
        qp.cube_records(ds.select(variant=["SWAP", "MIDSWAP"]), d=7, p_index=2)
    with pytest.raises(ValueError, match="vertex"):
        qp.cube_records(ds, d=7)  # five points per vertex


@pytest.mark.parametrize("kind", ["all-loss", "relative"])
def test_configuration_panels(sweep: qa.Dataset, kind: str) -> None:
    fig = qp.configuration_panels(sweep, kind=kind, distances=(3, 5, 7))  # pyright: ignore[reportArgumentType]
    assert len(fig.axes) == 4
    render(fig)
    with pytest.raises(ValueError, match="unknown kind"):
        qp.configuration_panels(sweep, kind="other")  # pyright: ignore[reportArgumentType]


def test_axes_composition(
    near: qa.Dataset, sweep: qa.Dataset, near_fits: list[qa.ThresholdFit]
) -> None:
    fig, axes = new_figure(1, 3)
    qp.threshold_vs_composition(near, fits=near_fits, ax=axes[0, 0])
    qp.effective_distance_vs_composition(sweep, d=5, ax=axes[0, 1], legend=False)
    qp.relative_distance_vs_composition(sweep, ax=axes[0, 2], legend=False)
    assert axes[0, 1].get_legend() is None
    render(fig)


def test_result_rows(sweep: qa.Dataset) -> None:
    rows = qp.result_rows(sweep, qp.effective_distances(sweep))
    assert rows[0]["decoder_name"] in ("Envelope-MLE", "Average-MLE")
    assert {r["code"] for r in rows} == {"swap", "mid_swap", "meteor", "meteor_swap"}
    assert all(r["loss"] in (0.0, 0.5, 1.0) and r["campaign"] == "sweep" for r in rows)


def test_save_figure(near: qa.Dataset, tmp_path: Path) -> None:
    fig = qp.per_round_vs_p(near.select(composition="p0.5_l0.5", variant="SWAP", decoder="mle"))
    for suffix in ("png", "pdf", "svg"):
        path = tmp_path / "sub" / f"f.{suffix}"
        qp.save_figure(fig, path)
        assert path.stat().st_size > 1000
    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["f.pdf", "f.png", "f.svg"]
    with pytest.raises(ValueError, match="unsupported figure format"):
        qp.save_figure(fig, tmp_path / "f.txt")


def test_grid_and_lines_errors() -> None:
    assert grid_shape(1) == (1, 1) and grid_shape(5, 3) == (2, 3)
    # Balanced: no row with a single panel next to empty slots.
    assert grid_shape(4, 3) == (2, 2) and grid_shape(7, 3) == (3, 3) and grid_shape(4) == (1, 4)
    assert grid_shape(13, 3) == (5, 3)
    with pytest.raises(ValueError, match="too many"):
        grid_shape(100)
    with pytest.raises(ValueError, match="nothing to plot"):
        grid_shape(0)
    fig, axes = new_figure(2, 3)
    assert axes.shape == (2, 3) and len(fig.axes) == 6
    assert draw_lines(axes[0, 0], []) == []


def _info(code: str) -> SeriesInfo:
    return SeriesInfo(
        series=f"s-{code}",
        setup="t",
        decoder="mle",
        decoder_type="envelope_mle",
        envelope="pauli",
        variant=code,
        experiment="MEMORY",
        code=code,
        composition="p0.5_l0.5",
        loss=0.5,
        campaign=None,
        orders="N0,N3/Z0,Z3",
        rng_layout=1,
    )


@pytest.mark.parametrize("code", ["MIDSWAP", "SWAP"])  # markers 'x' (no face) and 'o'
def test_fits_on_a_bound_are_marked_for_every_marker(code: str) -> None:
    """A flagged point gets a ring (and a white face): an 'x' marker has no face to empty."""
    fig, axes = new_figure()
    info = _info(code)
    pts = [LinePoint(info, 0.1, 1.0, 0.9, 1.1), LinePoint(info, 0.2, 2.0, 1.9, 2.1, hollow=True)]
    draw_lines(axes[0, 0], pts)
    rings = [line for line in axes[0, 0].get_lines() if line.get_gid() == BOUND_RING]
    assert len(rings) == 1 and list(rings[0].get_ydata()) == [2.0]
    assert rings[0].get_marker() == "o" and rings[0].get_markerfacecolor() == "none"
    assert sorted(marker_y(fig)) == [1.0, 2.0]
    render(fig)


def test_collapse_y_range_ignores_uninformative_points(tmp_path: Path) -> None:
    """A point at P ~ 1/2 has a per-round interval up to 0.5; it must not set the y range."""
    pc, variant = 0.02, "MIDSWAP"
    grid_p = tuple(np.linspace(pc - 0.004, pc + 0.004, 5))
    base = near_rate(pc, variant)

    def rate(label: str, d: int, p: float) -> float:
        return 0.4955 if (d == 9 and p == grid_p[-1]) else base(label, d, p)

    cfg = _config(variant, "p0.5_l0.5", "near", distances=(5, 7, 9), p=grid_p)
    write(simulate(cfg, rate, 20_000, 77), tmp_path / "r.json")
    ds = qa.load_results(tmp_path).select(decoder="mle")
    worst = max(qa.per_round(ds).hi)
    assert worst > 0.3  # the interval of that point does reach far up
    fig = qp.collapse(ds, bootstrap=0)
    for ax in fig.axes:
        assert ax.get_ylim()[1] < 15.0  # percent: the data, not the 50 % interval end
    render(fig)


def test_results_of_two_sample_layouts_are_told_apart(campaign: Path, tmp_path: Path) -> None:
    """Results of another sample layout (``rng_layout``) are a series of their own: a summary
    line refuses to join them with those of the current layout (with a hint), and panels per
    series name their layout."""
    import json

    src = campaign / "near" / "MIDSWAP" / "p0.5_l0.5.json"
    data = json.loads(src.read_text())
    data["rng_layout"] = 2
    (tmp_path / "other.json").write_text(json.dumps(data))
    both = qa.load_results([src, tmp_path / "other.json"]).select(decoder="mle")
    assert len(both.unique("series")) == 2 and both.unique("rng_layout") == [1, 2]
    with pytest.raises(ValueError, match="select rng_layout="):
        qp.threshold_vs_composition(both, bootstrap=0)
    fig = qp.ler_vs_p(both.select(d=5), fit=False)
    assert sorted(ax.get_title() for ax in fig.axes if ax.get_visible()) == [
        r"Envelope-MLE, Mid-SWAP, $\eta=0.5$ (rng_layout 1)",
        r"Envelope-MLE, Mid-SWAP, $\eta=0.5$ (rng_layout 2)",
    ]
    one = qp.ler_vs_p(both.select(d=5, rng_layout=1), fit=False)
    (title,) = (ax.get_title() for ax in one.axes if ax.get_visible())
    assert title == r"Envelope-MLE, Mid-SWAP, $\eta=0.5$"


def test_narrow_log_axes_get_several_labels() -> None:
    from atomloss.plotting.common import plain_log_axis

    fig, axes = new_figure()
    ax = axes[0, 0]
    ax.set_yscale("log")
    ax.set_ylim(0.085, 0.17)  # 1, 2, 5 x 10^k: only 0.1 inside
    plain_log_axis(ax.yaxis)
    ticks = [t for t in ax.get_yticks() if 0.085 <= t <= 0.17]
    assert len(ticks) >= 3
    render(fig)
