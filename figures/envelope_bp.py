"""Envelope-BP against Envelope-Matching on Mid-SWAP memory (not a paper item).

Paper: none; Envelope-BP is not one of the paper's decoders. The envelope_bp campaign
(specs/envelope_bp.toml, see specs/README.md) runs it at d = 5, 7, 9 at pure loss (p = 0.02),
80 % loss (p = 0.0131) and 50 % loss (p = 0.008) with a fixed budget of 100,000 shots per point,
every config pairing its decoders on the same shots.

Outputs (the reference of ``main/`` is the better of the two Envelope-Matching decoders, tuned and
default weights, at each point on these shots; ratios are ``LER / LER_reference`` with the paired
95 % interval of the delta method and McNemar's exact test on the discordant shots,
``atomloss.analysis.compare``):

- ``envelope_bp_ler``: logical error rate against d, one panel per composition: the reference,
  Envelope-BP, BP with OR envelopes and Envelope-BP with unheralded-loss factors (Wilson 95 %);
- ``envelope_bp_ratio``: the ratios of the same decoders to the reference;
- ``envelope_bp_ratios.csv``: every decoder of every study against its reference (``main``: the
  better Envelope-Matching; ``relay``: Envelope-BP with 30 iterations; ``z_graph``: tuned
  Envelope-Matching; ``mle``: Envelope-MLE);
- ``envelope_bp_ablation.md``: the ``main`` decoders against the reference and against
  Envelope-BP with its defaults (the exactly-one factor is ``envelope_bp`` / ``envelope_bp_or``);
- ``envelope_bp_studies.md``: the ``relay``, ``z_graph`` and ``mle`` studies;
- ``envelope_bp_runtime.md``: decoding time per shot of every decoder (the run's decode seconds
  over its shots: wall time of the busy workers, so only the ratios between decoders carry over).

A study without results is skipped with a note.

    uv run --offline python figures/envelope_bp.py [--results-root DIR] [--out DIR]
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from _common import load, parser, require, run, save, style, table, text

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset, Record

COMPOSITIONS = ("p0.0_l1.0", "p0.2_l0.8", "p0.5_l0.5")
STUDIES = ("main", "relay", "z_graph", "mle")
EM = ("envelope_matching", "envelope_matching_default")
REFERENCE = {"relay": "envelope_bp_it30", "z_graph": "envelope_matching", "mle": "envelope_mle"}
PLOTTED = ("envelope_bp", "envelope_bp_or", "envelope_bp_unflagged_factors")
NAMES = {
    "envelope_matching": "Envelope-Matching (tuned)",
    "envelope_matching_default": "Envelope-Matching (default weights)",
    "envelope_bp": "Envelope-BP",
    "envelope_bp_or": "BP with OR envelopes",
    "envelope_bp_it3": "Envelope-BP, 3 iterations",
    "envelope_bp_it5": "Envelope-BP, 5 iterations",
    "envelope_bp_it15": "Envelope-BP, 15 iterations",
    "envelope_bp_it30": "Envelope-BP, 30 iterations",
    "envelope_bp_unflagged_prior": "+ unheralded-loss prior",
    "envelope_bp_unflagged_factors": "+ unheralded-loss factors",
    "envelope_bp_damping": "damping 0.3",
    "envelope_bp_llr": "LLR edge weights",
    "envelope_bp_relay": "relay legs",
    "envelope_bp_z": "BP on Z detectors",
    "envelope_bp_icm": "class search (BP start)",
    "envelope_bp_prior_icm": "class search (prior start)",
    "envelope_bp_prior_marginal": "prior marginals",
    "envelope_bp_oracle": "true classes (oracle)",
    "envelope_mle": "Envelope-MLE",
}


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss.analysis import compare_records

    ds = load(args.results_root, "envelope_bp", compositions=COMPOSITIONS, experiment="MEMORY")
    if not require(ds, "envelope_bp"):
        return 0
    studies = {s: ds.where(lambda r, s=s: r.get("study") == s) for s in STUDIES}
    rows: list[dict[str, Any]] = []
    for study, sub in studies.items():
        if not len(sub):
            print(f"skipped envelope_bp/{study}: no result files", file=sys.stderr)
            continue
        for (composition, d), point in sub.group_by("composition", "d").items():
            ref = _reference(study, point)
            if ref is None:
                print(
                    f"skipped envelope_bp/{study} {composition} d={d}: no reference",
                    file=sys.stderr,
                )
                continue
            for rec in _ordered(point):
                if rec is ref:
                    continue
                cmp = compare_records(rec, ref)
                rows.append(_row(study, composition, d, rec, ref, cmp))
    if not rows:
        print("skipped envelope_bp: no comparable points", file=sys.stderr)
        return 0
    table(args, "envelope_bp_ratios", rows)
    main_rows = [r for r in rows if r["study"] == "main"]
    if main_rows:
        with style(args):
            save(_ler_figure(main_rows), args, "envelope_bp_ler")
            save(_ratio_figure(main_rows), args, "envelope_bp_ratio")
        text(args, "envelope_bp_ablation.md", _ablation(studies["main"], main_rows))
    other = [r for r in rows if r["study"] != "main"]
    if other:
        text(args, "envelope_bp_studies.md", _studies(other))
    text(args, "envelope_bp_runtime.md", _runtime(ds))
    return 0


# --------------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------------


def _ordered(point: Dataset) -> list[Record]:
    order = list(NAMES)
    return sorted(
        point, key=lambda r: (order.index(r.decoder) if r.decoder in order else 99, r.decoder)
    )


def _reference(study: str, point: Dataset) -> Record | None:
    """The reference record of a point: the better Envelope-Matching of ``main`` (fewer errors on
    the same shots; tuned on ties), else the study's reference decoder."""
    recs = {r.decoder: r for r in point}
    if study == "main":
        have = [recs[label] for label in EM if label in recs]
        return min(have, key=lambda r: (r.E, EM.index(r.decoder))) if have else None
    return recs.get(REFERENCE[study])


def _row(
    study: str, composition: str, d: int, rec: Record, ref: Record, cmp: Any
) -> dict[str, Any]:
    return {
        "study": study,
        "composition": composition,
        "d": d,
        "p": rec.p,
        "decoder": rec.decoder,
        "reference": ref.decoder,
        "shots": rec.N,
        "errors": rec.E,
        "ler": rec.ler,
        "ler_lo": rec.ci_lo,
        "ler_hi": rec.ci_hi,
        "reference_errors": ref.E,
        "reference_ler": ref.ler,
        "reference_lo": ref.ci_lo,
        "reference_hi": ref.ci_hi,
        "ratio": cmp.value,
        "ratio_lo": cmp.ci[0],
        "ratio_hi": cmp.ci[1],
        "paired": cmp.paired,
        "a_only": cmp.test.a_only if cmp.test else None,
        "b_only": cmp.test.b_only if cmp.test else None,
        "mcnemar_p": cmp.test.p_exact if cmp.test else None,
        "ms_per_shot": _ms(rec),
    }


def _ms(rec: Record) -> float:
    return 1e3 * rec.decode_seconds / rec.N if rec.N else math.nan


def _cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return "–"
    p = row["mcnemar_p"]
    test = f", p = {p:.1e}" if p is not None else ""
    return (
        f"{row['ler']:.3%} ({row['ratio']:.2f} [{row['ratio_lo']:.2f}, {row['ratio_hi']:.2f}]"
        f"{test})"
    )


def _markdown(header: Sequence[str], body: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cells) + " |" for cells in body]
    return lines


def _points(rows: Sequence[dict[str, Any]]) -> list[tuple[str, int, float]]:
    keys = {(r["composition"], r["d"], r["p"]) for r in rows}
    return sorted(
        keys, key=lambda k: (COMPOSITIONS.index(k[0]) if k[0] in COMPOSITIONS else 9, k[1])
    )


def _ablation(main_ds: Dataset, rows: Sequence[dict[str, Any]]) -> str:
    from atomloss.analysis import compare_records

    labels = [
        label for label in NAMES if label not in EM and any(r["decoder"] == label for r in rows)
    ]
    by = {(r["composition"], r["d"], r["decoder"]): r for r in rows}
    out = [
        "# Envelope-BP: ablations on the main study",
        "",
        "LER of every decoder (ratio to the better Envelope-Matching at the point [95 % paired",
        "interval], McNemar p). The reference column names the better Envelope-Matching.",
        "",
    ]
    body = []
    for composition, d, p in _points(rows):
        ref = next(r for r in rows if (r["composition"], r["d"]) == (composition, d))
        cells = [composition, f"{p:g}", str(d), f"{ref['reference_ler']:.3%} ({ref['reference']})"]
        cells += [_cell(by.get((composition, d, label))) for label in labels]
        body.append(cells)
    out += _markdown(["composition", "p", "d", "reference", *(NAMES[x] for x in labels)], body)
    out += [
        "",
        "Against Envelope-BP with its defaults (ratio ablation / default on the same shots):",
        "",
    ]
    body = []
    ablations = [label for label in labels if label != "envelope_bp"]
    for (composition, d), point in main_ds.group_by("composition", "d").items():
        recs = {r.decoder: r for r in point}
        base = recs.get("envelope_bp")
        if base is None:
            continue
        cells = [composition, str(d)]
        for label in ablations:
            rec = recs.get(label)
            if rec is None:
                cells.append("–")
                continue
            cmp = compare_records(rec, base)
            cells.append(f"{cmp.value:.3f} [{cmp.ci[0]:.3f}, {cmp.ci[1]:.3f}]")
        body.append(cells)
    body.sort(key=lambda c: (COMPOSITIONS.index(c[0]) if c[0] in COMPOSITIONS else 9, int(c[1])))
    out += _markdown(["composition", "d", *(NAMES[x] for x in ablations)], body)
    return "\n".join(out) + "\n"


def _studies(rows: Sequence[dict[str, Any]]) -> str:
    out = ["# Envelope-BP: relay, Z-graph and Envelope-MLE studies", ""]
    for study in STUDIES[1:]:
        sub = [r for r in rows if r["study"] == study]
        if not sub:
            continue
        labels = [label for label in NAMES if any(r["decoder"] == label for r in sub)]
        labels += sorted({r["decoder"] for r in sub} - set(labels))
        by = {(r["composition"], r["d"], r["decoder"]): r for r in sub}
        out += [f"## {study} (reference: {NAMES.get(REFERENCE[study], REFERENCE[study])})", ""]
        body = []
        for composition, d, p in _points(sub):
            ref = next(r for r in sub if (r["composition"], r["d"]) == (composition, d))
            cells = [composition, f"{p:g}", str(d), f"{ref['reference_ler']:.3%}"]
            cells += [_cell(by.get((composition, d, label))) for label in labels]
            body.append(cells)
        out += _markdown(
            ["composition", "p", "d", "reference", *(NAMES.get(x, x) for x in labels)], body
        )
        out.append("")
    return "\n".join(out)


def _runtime(ds: Dataset) -> str:
    out = [
        "# Envelope-BP: decoding time per shot [ms]",
        "",
        "Decode seconds of the run over its shots (wall time in busy workers).",
        "",
    ]
    labels = [label for label in NAMES if label in set(ds.unique("decoder"))]
    body = []
    groups = ds.group_by("study", "composition", "d")
    for (study, composition, d), point in sorted(
        groups.items(),
        key=lambda kv: (STUDIES.index(kv[0][0]) if kv[0][0] in STUDIES else 9, kv[0][1], kv[0][2]),
    ):
        recs = {r.decoder: r for r in point}
        body.append(
            [str(study), composition, str(d)]
            + [f"{_ms(recs[x]):.3g}" if x in recs else "–" for x in labels]
        )
    out += _markdown(["study", "composition", "d", *(NAMES[x] for x in labels)], body)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def _style(label: str) -> dict[str, Any]:
    from atomloss.plotting import names

    if label in EM:
        return {"color": names.decoder_color("envelope_matching"), "linestyle": "--", "marker": "s"}
    teal = names.decoder_color("envelope_bp")
    return {
        "envelope_bp": {"color": teal, "linestyle": "-", "marker": "o"},
        "envelope_bp_or": {"color": names.INK["muted"], "linestyle": "-.", "marker": "v"},
        "envelope_bp_unflagged_factors": {"color": teal, "linestyle": ":", "marker": "^"},
    }.get(label, {"color": names.INK["secondary"], "linestyle": "-", "marker": "x"})


def _dodge(i: int) -> float:
    """Horizontal offset of series ``i`` (-1: the reference), so the intervals do not overlap."""
    return 0.12 * (i - 1)


def _panels(rows: Sequence[dict[str, Any]]) -> tuple[Figure, list[Any], list[str]]:
    from atomloss.plotting import names
    from atomloss.plotting.common import new_figure

    compositions = [c for c in COMPOSITIONS if any(r["composition"] == c for r in rows)]
    fig, axes = new_figure(1, len(compositions), sharey=False)
    out = list(axes[0])
    for ax, composition in zip(out, compositions, strict=True):
        p = next(r["p"] for r in rows if r["composition"] == composition)
        ax.set_title(f"{names.composition_label(composition)}, $p = {p:g}$", fontsize="medium")
        ax.set_xlabel("Code distance $d$")
        ax.set_xticks(sorted({r["d"] for r in rows}))
    return fig, out, compositions


def _ler_figure(rows: Sequence[dict[str, Any]]) -> Figure:
    from atomloss.plotting.common import interval_yerr

    fig, axes, compositions = _panels(rows)
    for ax, composition in zip(axes, compositions, strict=True):
        sub = sorted((r for r in rows if r["composition"] == composition), key=lambda r: r["d"])
        refs = list({r["d"]: r for r in sub}.values())  # one row per distance
        y = [r["reference_ler"] for r in refs]
        ax.errorbar(
            [r["d"] + _dodge(-1) for r in refs],
            y,
            yerr=interval_yerr(
                y, [r["reference_lo"] for r in refs], [r["reference_hi"] for r in refs]
            ),
            capsize=3,
            label="Envelope-Matching (better of tuned / default)",
            **_style("envelope_matching"),
        )
        for i, label in enumerate(PLOTTED):
            pts = [r for r in sub if r["decoder"] == label]
            if not pts:
                continue
            y = [r["ler"] for r in pts]
            ax.errorbar(
                [r["d"] + _dodge(i) for r in pts],
                y,
                yerr=interval_yerr(y, [r["ler_lo"] for r in pts], [r["ler_hi"] for r in pts]),
                capsize=3,
                label=NAMES[label],
                **_style(label),
            )
        ax.set_yscale("log")
    axes[0].set_ylabel("Logical error rate (memory, $3d$ rounds)")
    axes[0].legend(fontsize="small", loc="best")
    return fig


def _ratio_figure(rows: Sequence[dict[str, Any]]) -> Figure:
    from atomloss.plotting import names
    from atomloss.plotting.common import interval_yerr

    fig, axes, compositions = _panels(rows)
    for ax, composition in zip(axes, compositions, strict=True):
        for i, label in enumerate(PLOTTED):
            pts = sorted(
                (r for r in rows if r["composition"] == composition and r["decoder"] == label),
                key=lambda r: r["d"],
            )
            if not pts:
                continue
            y = [r["ratio"] for r in pts]
            ax.errorbar(
                [r["d"] + _dodge(i) for r in pts],
                y,
                yerr=interval_yerr(y, [r["ratio_lo"] for r in pts], [r["ratio_hi"] for r in pts]),
                capsize=3,
                label=NAMES[label],
                **_style(label),
            )
        ax.axhline(1.0, color=names.INK["muted"], linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("LER / better Envelope-Matching")
    axes[0].legend(fontsize="small")
    return fig


if __name__ == "__main__":
    run(main)
