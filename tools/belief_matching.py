"""Recompute paired rates and pointwise 95% intervals from the BMPE data.

    uv run python tools/belief_matching.py --circuit transversal --comparator ip --d 11 13 --block
    uv run python tools/belief_matching.py --comparator milp --pooled

Rates default to per-round probabilities. With --block
they are whole-circuit percentages. See docs/belief-matching.md for the protocol.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from itertools import product
from pathlib import Path

import numpy as np

from atomloss.analysis.per_round import per_round_rate

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "belief_matching"
COUNTS = np.array(list(product(range(3), repeat=3)))
BINS = [f"h{i}{j}{k}" for i, j, k in COUNTS]
DRAWS = 4000


def paired_counts(row: Mapping[str, str]) -> np.ndarray:
    """Return observed counts followed by paired bootstrap counts, one triple per draw."""
    hist = np.array([int(row[key]) for key in BINS], dtype=np.int64)
    n = int(row["shots"])
    if n <= 0 or np.any(hist < 0) or 2 * hist.sum() != n:
        raise ValueError("expected one histogram entry per pair of shots")
    counts = hist @ COUNTS
    if counts.tolist() != [int(row[f"{k}_errors"]) for k in ("bmpe", "comparator", "em")]:
        raise ValueError("histogram does not reproduce the recorded errors")
    # Preserve the streams used for the main controls, extra controls and MILP.
    memory = row["circuit"] == "memory"
    family = 1 if row["study"] == "higher" else 0 if memory else 2
    seed = [20261106, family, int(row["d"]), round(10 * float(row["eta"]))]
    if row["comparator"] != "milp":
        seed.append(1 if row["comparator"] == ("ip" if memory else "z1") else 2)
    rng = np.random.default_rng(seed)
    patterns = n // 2
    draws = rng.multinomial(patterns, hist / patterns, size=DRAWS)
    return np.vstack((counts, draws @ COUNTS))


def summaries(
    rows: Iterable[dict[str, str]], *, block: bool = False, pooled: bool = False
) -> Iterator[dict[str, str | int | float]]:
    """Pool equal-sized strata after resampling, before converting to per-round rates."""
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = row["study"], row["circuit"], row["d"], row["comparator"]
        groups[key if pooled else (*key, row["eta"])].append(row)
    for group in groups.values():
        row = group[0]
        if pooled:
            if len(group) != 3 or {float(r["eta"]) for r in group} != {1, 0.8, 0.5}:
                raise ValueError("pooling requires all three compositions")
            if len({r["shots"] for r in group}) != 1:
                raise ValueError("pooling requires equal sample sizes")
        elif len(group) != 1:
            raise ValueError("duplicate operating point")
        shots = sum(int(r["shots"]) for r in group)
        errors = np.sum([paired_counts(r) for r in group], axis=0)
        q = errors / shots
        rates = 100 * q if block else per_round_rate(q, 3 * int(row["d"]), folded=False)
        if not np.isfinite(rates).all() or (rates <= 0).any():
            raise ValueError("rate or ratio outside the supported range for the released data")
        a, b, c = rates.T
        record: dict[str, str | int | float] = {
            "study": row["study"],
            "circuit": row["circuit"],
            "d": row["d"],
            "eta": "pooled" if pooled else row["eta"],
            "p": "" if pooled else row["p"],
            "shots": shots,
            "comparator": row["comparator"],
        }
        unit = "block_pct" if block else "eps"
        for j, label in enumerate(("bmpe", "comparator", "em")):
            record[f"{label}_errors"] = int(errors[0, j])
        for name, values in (
            (f"bmpe_{unit}", a),
            (f"comparator_{unit}", b),
            (f"em_{unit}", c),
            ("bmpe_over_comparator", a / b),
            ("comparator_over_bmpe", b / a),
            ("bmpe_over_em", a / c),
            ("em_over_bmpe", c / a),
            ("comparator_over_em", b / c),
        ):
            lo, hi = np.quantile(values[1:], [0.025, 0.975])
            record[name] = float(values[0])
            record[name + "_lo95"] = float(lo)
            record[name + "_hi95"] = float(hi)
        # Only the MILP comparison defines the fraction of the EM-to-MILP gap closed.
        record["gap_closed"] = ""
        record["gap_closed_lo95"] = ""
        record["gap_closed_hi95"] = ""
        if row["comparator"] == "milp" and (c > b).all():
            closed = (c - a) / (c - b)
            record["gap_closed"] = float(closed[0])
            lo, hi = np.quantile(closed[1:], [0.025, 0.975])
            record["gap_closed_lo95"] = float(lo)
            record["gap_closed_hi95"] = float(hi)
        yield record


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--study", choices=["fixed", "higher"], default="fixed")
    p.add_argument("--circuit", choices=["memory", "transversal"])
    p.add_argument("--comparator", choices=["ip", "uf", "z1", "milp"])
    p.add_argument("--d", type=int, nargs="+", help="one or more distances")
    p.add_argument("--block", action="store_true", help="report block LER in percent")
    p.add_argument(
        "--pooled", action="store_true", help="pool the three compositions at each distance"
    )
    p.add_argument("--csv", action="store_true", help="write all statistics as CSV")
    args = p.parse_args()
    with (DATA / "paired.csv").open(newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["study"] == args.study
            and (not args.circuit or r["circuit"] == args.circuit)
            and (not args.comparator or r["comparator"] == args.comparator)
            and (not args.d or int(r["d"]) in args.d)
        ]
    if not rows:
        p.error("no operating points for this selection")
    output = list(summaries(rows, block=args.block, pooled=args.pooled))
    if not args.csv:
        unit = "block_pct" if args.block else "eps"
        fmt = ".3f" if args.block else ".5g"
        print("Block LER (%)" if args.block else "Per-round LER")
        print(
            "circuit        d    eta   shots   other        BMPE       other          EM    BMPE / other [95% CI]    gap closed"
        )
        for r in output:
            a, b, c = (float(r[f"{k}_{unit}"]) for k in ("bmpe", "comparator", "em"))
            ratio, lo, hi = (
                float(r["bmpe_over_comparator" + suf]) for suf in ("", "_lo95", "_hi95")
            )
            gap = f"{float(r['gap_closed']):.1%}" if r["gap_closed"] != "" else ""
            print(
                f"{r['circuit']:12} {r['d']:>3} {r['eta']:>6} {r['shots']:>7}   "
                f"{str(r['comparator']).upper():5} {a:11{fmt}} {b:11{fmt}} {c:11{fmt}}    "
                f"{ratio:.3f} [{lo:.3f}, {hi:.3f}] {gap:>12}".rstrip()
            )
        return
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
    main()
