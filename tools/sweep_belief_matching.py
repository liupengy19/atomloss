"""Reconstruct the error-rate sweeps and finite-size crossings from paired loop counts."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from itertools import groupby, pairwise, product
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np
from belief_matching import DATA
from replay_belief_matching import CONFIGS, read_loop

from atomloss.analysis.per_round import per_round_rate
from atomloss.config import Config, Point, config_from_dict, config_hash, load_config
from atomloss.results.io import load_result, shots_dir
from atomloss.results.schema import PairStats, PointResult, pair_key
from atomloss.sim.plan import LoopSchedule
from atomloss.sim.seeds import RNG_LAYOUT

DRAWS = 2000
CAP = 0.45
COUNTS = np.array(list(product(range(3), repeat=2)))
BINS = [f"h{i}{j}" for i, j in COUNTS]
COMPOSITIONS = {1.0: "p0.0_l1.0", 0.8: "p0.2_l0.8", 0.5: "p0.5_l0.5"}

type Curve = dict[float, tuple[np.ndarray, int]]
type Row = dict[str, Any]


def sweep_grid() -> Iterator[tuple[Path, Config, Point]]:
    """Recreate the point order used to seed the bootstrap for the paper."""
    for family, name in product(("memory", "transversal"), COMPOSITIONS.values()):
        grid = []
        for part in ("tail", "near"):
            path = CONFIGS / part / family / f"{name}.toml"
            cfg = load_config(path)
            grid.extend((path, cfg, pt) for pt in cfg.points())
        yield from sorted(grid, key=lambda record: (record[2].d, record[2].p))


def native_loops(index: int, cfg: Config, pt: PointResult, directory: Path) -> list[Row]:
    """Reconstruct each joint histogram while preserving independent stopping."""
    labels = ("ebp_rt_av1", "em_pub")
    if pt.status not in {"done", "max_shots"} or not pt.loop_shots:
        raise ValueError(f"incomplete sweep point {index}")
    schedule = LoopSchedule(cfg.stopping, 2, cfg.sampling.block_patterns)
    totals = np.zeros((2, 3), dtype=np.int64)
    paired = PairStats()
    tags = cfg.meta.tags
    rows = []
    for k, shots in enumerate(pt.loop_shots):
        plan = schedule.plan(k)
        if not plan or plan.shots != shots:
            raise ValueError(f"unexpected sample size at point {index}, loop {k}")
        active = [pt.decoders[label].shots > plan.shots_before for label in labels]
        counts = np.zeros((2, plan.patterns), dtype=np.int64)
        failures = []
        for j, label in enumerate(labels):
            if not active[j]:
                continue
            truth, pred, status = read_loop(directory, cfg, pt, label, k, plan.block_sizes())
            if status.any():
                raise ValueError(f"unexpected decoder status at point {index}, loop {k}")
            failed = truth != pred
            failures.append(failed.T.ravel())
            counts[j] = failed.sum(axis=1)
            totals[j] += [shots, counts[j].sum(), counts[j] @ counts[j]]
        if all(active):
            paired.add_chunk(failures[0], failures[1], 2)
        hist = np.bincount(3 * counts[0] + counts[1], minlength=9)
        rows.append(
            {
                "index": index,
                "circuit": tags["circuit"],
                "d": pt.d,
                "eta": tags["loss_share"],
                "p": pt.p,
                "part": tags["study"],
                "loop": k,
                "bmpe_active": int(active[0]),
                "em_active": int(active[1]),
                **dict(zip(BINS, hist.tolist(), strict=True)),
            }
        )
    for label, total in zip(labels, totals, strict=True):
        stats = pt.decoders[label]
        if total.tolist() != [stats.shots, stats.errors, stats.sum_sq]:
            raise ValueError(f"shot data disagree with {label} statistics at point {index}")
    if paired != pt.paired.get(pair_key(*labels)):
        raise ValueError(f"inconsistent paired statistics at point {index}")
    return rows


def recover(root: Path) -> list[Row]:
    files: dict[Path, dict[tuple[int, int], PointResult]] = {}
    rows = []
    for index, (path, cfg, op) in enumerate(sweep_grid()):
        result = root / path.relative_to(CONFIGS.parent).with_suffix(".json")
        if result not in files:
            data = load_result(result)
            actual = config_from_dict(data.config)
            if (
                data.rng_layout != RNG_LAYOUT
                or data.config_hash != config_hash(cfg)
                or replace(actual, runtime=cfg.runtime) != cfg
            ):
                raise ValueError(f"sweep config or RNG layout mismatch in {result}")
            files[result] = {pt.key: pt for pt in data.points}
        point = files[result].get((op.d, op.p_index))
        if point is None or point.p != op.p:
            raise ValueError(f"missing d={op.d}, p={op.p} in {result}")
        rows.extend(native_loops(index, cfg, point, shots_dir(result)))
    return rows


def sample(index: int, loops: list[Row]) -> tuple[np.ndarray, np.ndarray]:
    """Stratify by loop. A decoder that has already stopped adds no trials."""
    rng = np.random.default_rng([20261106, 3, index])
    errors = np.zeros((DRAWS + 1, 2), dtype=np.int64)
    shots = np.zeros(2, dtype=np.int64)
    alive = np.ones(2, dtype=bool)
    tail = loops[0]["part"] == "tail"
    for k, row in enumerate(loops):
        active = np.array([int(row[key]) for key in ("bmpe_active", "em_active")])
        hist = np.array([int(row[h]) for h in BINS])
        n = hist.sum()
        if (
            int(row["loop"]) != k
            or not np.array_equal(alive, active)
            or n <= 0
            or np.any(hist < 0)
            or not alive.any()
        ):
            raise ValueError(f"invalid sweep loop {k} at point {index}")
        counts = hist @ COUNTS
        if counts[~alive].any():
            raise ValueError("failures after stopping")
        shots += 2 * n * active
        errors[0] += counts
        errors[1:] += rng.multinomial(n, hist / n, size=DRAWS) @ COUNTS
        alive &= ((k + 1 < (1 if tail else 5)) | (errors[0] < (500 if tail else 1500))) & (
            shots < 1_000_000
        )
    if alive.any():
        raise ValueError(f"incomplete sweep point {index}")
    return shots, errors


def rates(base: Row, n: np.ndarray, counts: np.ndarray) -> Row:
    q = counts / n
    eps = per_round_rate(q, base["rounds"], folded=False)
    out = base.copy()
    for j, key in enumerate(("bmpe", "em")):
        out[f"{key}_shots"] = n[j]
        out[f"{key}_failures"] = counts[0, j]
        out[f"{key}_ler"] = q[0, j]
        out[f"{key}_eps"] = eps[0, j] if q[0, j] < 0.5 else None
        ci = np.quantile(eps[1:, j], [0.025, 0.975]) if q[0, j] <= CAP else [None, None]
        out[f"{key}_eps_lo95"], out[f"{key}_eps_hi95"] = ci
    for key, values in (("ratio", q), ("eps_ratio", eps)):
        if max(q[0]) > CAP:
            out[key] = out[f"{key}_lo95"] = out[f"{key}_hi95"] = None
        else:
            ratio = values[:, 0] / values[:, 1]
            out[key] = ratio[0]
            out[f"{key}_lo95"], out[f"{key}_hi95"] = np.quantile(ratio[1:], [0.025, 0.975])
    return out


def fit(x: np.ndarray, curve: Curve, grid: np.ndarray, d: int) -> np.ndarray:
    """Fit log ε as a quadratic in scaled log p by binomial Fisher scoring.

    The response is a block failure. Its probability is (1 - (1 - 2ε)^(3d))/2.
    Fit the observation and all bootstrap samples on the same physical grid.
    """
    n = np.array([curve[p][1] for p in grid])
    failures = np.column_stack([curve[p][0] for p in grid])
    design = np.column_stack((np.ones_like(x), x, x * x))
    rounds = 3 * d
    initial = np.log(per_round_rate(np.clip(failures / n, 1e-8, 0.495), rounds))
    coeff = initial @ np.linalg.pinv(design).T
    for _ in range(30):
        eps = np.exp(np.clip(coeff @ design.T, -30, math.log(0.15)))
        q = (1 - (1 - 2 * eps) ** rounds) * 0.5
        derivative = rounds * eps * (1 - 2 * eps) ** (rounds - 1)
        weight = derivative / (q * (1 - q))
        score = ((failures - n * q) * weight) @ design
        information = design.T @ ((n * weight * derivative)[..., None] * design)
        step = np.linalg.solve(information, score[..., None])[..., 0]
        change = np.max(np.abs(step @ design.T), axis=1)
        # Limit the change in predicted log rate to 0.5 at every fitted p.
        coeff += step / np.maximum(1.0, 2 * change[:, None])
        if change.max() < 1e-9:
            return coeff
    raise RuntimeError(f"Fisher scoring failed to converge at d={d}")


def interval(low: np.ndarray, high: np.ndarray) -> tuple[float | None, float | None]:
    """Keep bounds for roots outside the fit window, including open endpoints."""
    rank = math.floor(0.025 * (len(low) - 2))
    left = np.sort(low[1:])[rank]
    right = np.sort(high[1:])[-rank - 1]
    return (float(left) if left > 0 else None, float(right) if np.isfinite(right) else None)


def crossing(a: int, b: int, small: Curve, large: Curve) -> tuple[Row, np.ndarray, np.ndarray]:
    """Find the first crossing where the larger code changes from better to worse."""
    common = sorted(small.keys() & large.keys())
    ps = np.array([p for p in common if all(c[p][0][0] / c[p][1] <= CAP for c in (small, large))])
    if len(ps) < 3:
        raise ValueError("insufficient common grid for a quadratic fit")

    def observed(curve: Curve, d: int) -> np.ndarray:
        return per_round_rate([curve[p][0][0] / curve[p][1] for p in ps], 3 * d)

    delta = observed(large, b) - observed(small, a)
    switches = np.flatnonzero((delta[:-1] < 0) & (delta[1:] >= 0))
    if switches.size:
        j = switches[0]
        center = math.sqrt(ps[j] * ps[j + 1])
    else:
        center = ps[-1] if delta[-1] < 0 else ps[0]
    grid = ps[(ps >= 0.7 * center) & (ps <= 1.45 * center)]
    if len(grid) < 3:
        grid = ps
    x = np.log(grid / center)
    scale = np.max(np.abs(x))
    x /= scale
    constant, linear, quadratic = (fit(x, large, grid, b) - fit(x, small, grid, a)).T
    # The positive-slope root. Avoid cancellation when the linear term is positive.
    with np.errstate(divide="ignore", invalid="ignore"):
        disc = np.sqrt(linear**2 - 4 * quadratic * constant)
        root = np.where(
            linear >= 0, -2 * constant / (linear + disc), (disc - linear) / (2 * quadratic)
        )
    valid = (root >= x[0]) & (root <= x[-1])
    lower = (quadratic * x[-1] + linear) * x[-1] + constant < 0
    pc = center * np.exp(scale * np.clip(root, x[0], x[-1]))
    lo = np.where(valid, pc, np.where(lower, grid[-1], 0))
    hi = np.where(valid, pc, np.where(lower, np.inf, grid[0]))
    ci = interval(lo, hi)
    return (
        {
            "kind": "value" if valid[0] else "lower_bound" if lower[0] else "upper_bound",
            "pc": pc[0] if valid[0] else None,
            "bound": None if valid[0] else grid[-1] if lower[0] else grid[0],
            "p_fit": " ".join(map(str, grid)),
            "p_range": f"{grid[0]} {grid[-1]}",
            "lo95": ci[0],
            "hi95": ci[1],
        },
        lo,
        hi,
    )


def analyze(loops: list[Row]) -> dict[str, list[Row]]:
    points = []
    curves: dict[tuple[str, float, str, int], Curve] = defaultdict(dict)
    for index, group in groupby(loops, key=itemgetter("index")):
        rows = list(group)
        row = rows[0]
        if int(index) != len(points) or any(
            r[k] != row[k] for r in rows for k in ("circuit", "eta", "d", "p", "part")
        ):
            raise ValueError(f"inconsistent sweep metadata at index {index}")
        circuit, d, eta, p = row["circuit"], int(row["d"]), float(row["eta"]), float(row["p"])
        if row["part"] not in {"near", "tail"}:
            raise ValueError("unknown stopping rule")
        n, counts = sample(int(index), rows)
        base = {
            "circuit": circuit,
            "d": d,
            "eta": eta,
            "p": p,
            "rounds": 3 * d,
            "part": row["part"],
        }
        points.append(rates(base, n, counts))
        for j, decoder in enumerate(("ebp_rt_av1", "em_pub")):
            curves[circuit, eta, decoder, d][p] = (counts[:, j], int(n[j]))
    crossings = []
    ratios = []
    # The d=3 CNOT points enter the rate curves only. The memory 5–7 fit is diagnostic.
    for circuit, distances in (("memory", [5, 7, 9, 11]), ("transversal", [5, 7, 9])):
        for eta, composition in COMPOSITIONS.items():
            for a, b in pairwise(distances):
                bounds = []
                for decoder in ("ebp_rt_av1", "em_pub"):
                    fit_row, lo, hi = crossing(
                        a, b, curves[circuit, eta, decoder, a], curves[circuit, eta, decoder, b]
                    )
                    crossings.append(
                        dict(
                            circuit=circuit,
                            eta=eta,
                            composition=composition,
                            decoder=decoder,
                            pair=f"{a}-{b}",
                            **fit_row,
                        )
                    )
                    bounds.append((lo, hi))
                if a >= distances[-3]:
                    (al, ah), (bl, bh) = bounds
                    lower = al / bh
                    upper = np.divide(ah, bl, out=np.full_like(ah, np.inf), where=bl > 0)
                    lo95, hi95 = interval(lower, upper)
                    ratios.append(
                        {
                            "circuit": circuit,
                            "eta": eta,
                            "pair": f"{a}-{b}",
                            "lo": lower[0],
                            "hi": upper[0] if np.isfinite(upper[0]) else None,
                            "lo95": lo95,
                            "hi95": hi95,
                        }
                    )
    return {"sweep": points, "crossings": crossings, "crossing_ratios": ratios}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="output directory for CSV files")
    p.add_argument(
        "--results-root",
        type=Path,
        help="recover sweep_loops.csv from complete near and tail runs with saved shots",
    )
    args = p.parse_args()
    if args.results_root:
        loops = recover(args.results_root)
    else:
        with (DATA / "sweep_loops.csv").open(newline="") as f:
            loops = list(csv.DictReader(f))
    results = analyze(loops)
    if args.results_root:
        results["sweep_loops"] = loops
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} rows in {name}.csv")


if __name__ == "__main__":
    main()
