"""Measure one fixed point on the development stream and verify every prediction.

    uv run python tools/time_belief_matching.py configs/belief_matching/fixed/memory/p0.0_l1.0.toml --d 5

Pin this process to a single core and limit numerical libraries to one thread
for comparable measurements. The output identifies the matching backend.
"""

from __future__ import annotations

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import numpy as np
import pymatching

from atomloss.circuits import build_circuit
from atomloss.config import Config, EnvelopeBPConfig, EnvelopeMatchingConfig, Point, load_config
from atomloss.decoders import envelope_bp, envelope_matching
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.envelope_bp.matcher import in_place_available
from atomloss.decoders.marginal_matching import ReweightedMatchingSession
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

DEVELOPMENT_SEED = 21


def measure(
    decoder: envelope_bp.EnvelopeBPSession | ReweightedMatchingSession,
    batch: ShotBatch,
    warmup: int,
    shots: int,
) -> tuple[float, np.ndarray]:
    """Mean decoder time in ms and predictions, excluding sampling, unpacking and checks."""
    count = warmup + shots
    is_bp = isinstance(decoder, envelope_bp.EnvelopeBPSession)
    view = decoder.prepared.view if is_bp else decoder.view
    inputs = shot_inputs(view, batch, slice(0, count))
    det = inputs.det.view(np.uint8)
    matching_det = np.ascontiguousarray(det[:, decoder.prepared.matching_columns]) if is_bp else det
    quiet = ~matching_det.any(axis=1)
    predicted = np.zeros(count, dtype=bool)
    elapsed = np.empty(count, dtype=np.int64)
    gc.collect()
    enabled = gc.isenabled()
    gc.disable()
    try:
        for k in range(count):
            flags = inputs.heralds(k, candidates_only=is_bp)
            if isinstance(decoder, envelope_bp.EnvelopeBPSession):
                start = time.perf_counter_ns()
                if not quiet[k]:
                    flip, unmatched = decoder._decode_shot(det[k], matching_det[k], flags, None)
                    if unmatched:
                        raise RuntimeError("unmatched syndrome")
                    predicted[k] = flip
            else:
                start = time.perf_counter_ns()
                predicted[k] = decoder.matching(flags).decode(inputs.det[k])[0]
            elapsed[k] = time.perf_counter_ns() - start
    finally:
        if enabled:
            gc.enable()
    ref = decoder.decode(batch, slice(0, count))
    if ref.status.any() or not np.array_equal(ref.pred, predicted):
        raise RuntimeError("timed predictions disagree with the batch decoder")
    return float(elapsed[warmup:].mean() / 1e6), predicted


def compare_backends(
    prepared: envelope_bp.PreparedEnvelopeBP,
    batch: ShotBatch,
    warmup: int,
    shots: int,
    repeat: int,
) -> tuple[list[float], list[float]]:
    """Time both BMPE paths on the same inputs, alternating which runs first."""
    rebuild, inplace = prepared.open(), prepared.open()
    try:
        if not rebuild.matcher or not inplace.matcher or not inplace.matcher.in_place:
            raise RuntimeError("compare requires an enabled Matching.set_edge_weights build")
        rebuild.matcher.in_place = False
        rebuild_ms: list[float] = []
        inplace_ms: list[float] = []
        reference = None
        runs = [(rebuild, rebuild_ms), (inplace, inplace_ms)]
        for _ in range(repeat):
            for session, times in runs:
                ms, pred = measure(session, batch, warmup, shots)
                if reference is not None and not np.array_equal(pred, reference):
                    raise RuntimeError("BMPE predictions differ between passes or backends")
                reference = pred
                times.append(ms)
            runs.reverse()
        if not inplace.matcher.in_place or inplace.matcher.graphs_built != 1:
            raise RuntimeError("in-place BMPE did not use one persistent graph")
        if rebuild.matcher.graphs_built < 2:
            raise RuntimeError("need at least two active shots to compare graph updates")
        return rebuild_ms, inplace_ms
    finally:
        rebuild.close()
        inplace.close()


def comparison_row(
    cfg: Config,
    pt: Point,
    warmup: int,
    shots: int,
    rebuild_ms: list[float],
    inplace_ms: list[float],
) -> dict[str, str | int | float]:
    """One backend_timings.csv row, including the individual run means."""
    baseline, patched = statistics.median(rebuild_ms), statistics.median(inplace_ms)
    row: dict[str, str | int | float] = {
        "circuit": str(cfg.meta.tags["circuit"]),
        "d": pt.d,
        "eta": float(cfg.meta.tags["loss_share"]),
        "p": pt.p,
        "pymatching": pymatching.__version__,
        "seed": DEVELOPMENT_SEED,
        "warmup": warmup,
        "shots": shots,
        "repeat": len(rebuild_ms),
        "rebuild_ms_shot": baseline,
        "inplace_ms_shot": patched,
        "speedup": baseline / patched,
    }
    for label, times in [("rebuild", rebuild_ms), ("inplace", inplace_ms)]:
        row.update({f"{label}_{j}": ms for j, ms in enumerate(times, 1)})
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--d", type=int, required=True)
    p.add_argument(
        "--decoder",
        choices=["bmpe", "em", "both", "compare"],
        default="both",
        help="compare times the rebuild and in-place BMPE paths and checks identical predictions",
    )
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--comparison-csv", type=Path, help="save the BMPE backend comparison and runs")
    args = p.parse_args()
    if args.comparison_csv and args.decoder != "compare":
        p.error("--comparison-csv requires --decoder compare")
    if args.decoder == "compare" and not in_place_available():
        p.error("compare needs in-place matching enabled. See patches/pymatching/README.md")
    if args.repeat < 1 or args.shots < 1 or args.warmup < 0 or args.shots + args.warmup > 1100:
        p.error("require positive repetitions and shots, and at most 1100 shots including warm-up")
    cfg = load_config(args.config)
    if cfg.meta.tags.get("study") != "fixed" or cfg.meta.tags.get("campaign") != "belief_matching":
        p.error("expected a configs/belief_matching/fixed config")
    if args.d not in cfg.sweep.distances:
        p.error("distance outside the config")
    (pt,) = (pt for pt in cfg.points() if pt.d == args.d)
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    batch = LossSampler(bundle.circuit, pt.noise.herald_flip).sample(550, 2, DEVELOPMENT_SEED)
    selected = "bmpe" if args.decoder == "compare" else args.decoder
    for name, label in [("bmpe", "ebp_rt_av1"), ("em", "em_pub")]:
        if selected not in ("both", name):
            continue
        dc = cfg.decoders[label]
        problem = LossProblem.build(bundle, dc.detectors, dc.observable)
        backend = "rebuild"
        if isinstance(dc, EnvelopeBPConfig):
            prepared = envelope_bp.prepare(problem, dc)
            if args.decoder == "compare":
                rebuild_ms, inplace_ms = compare_backends(
                    prepared, batch, args.warmup, args.shots, args.repeat
                )
                row = comparison_row(cfg, pt, args.warmup, args.shots, rebuild_ms, inplace_ms)
                if args.comparison_csv:
                    args.comparison_csv.parent.mkdir(parents=True, exist_ok=True)
                    with args.comparison_csv.open("w", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                        writer.writerow(row)
                print(
                    f"bmpe d={args.d} p={pt.p:g} pymatching={pymatching.__version__} "
                    f"rebuild {row['rebuild_ms_shot']:.5f} ms/shot "
                    f"in-place {row['inplace_ms_shot']:.5f} ms/shot speedup {row['speedup']:.3f}x"
                )
                return
            session = prepared.open()
        elif isinstance(dc, EnvelopeMatchingConfig):
            session = envelope_matching.prepare(problem, dc).open()
        else:
            raise ValueError(f"unexpected decoder for {name}")
        try:
            times = [
                measure(session, batch, args.warmup, args.shots)[0] for _ in range(args.repeat)
            ]
            if isinstance(session, envelope_bp.EnvelopeBPSession) and session.matcher:
                if session.matcher.in_place and session.matcher.graphs_built == 1:
                    backend = "in-place"
                elif session.matcher.in_place and session.matcher.graphs_built > 1:
                    backend = "mixed"
        finally:
            session.close()
        ms = statistics.median(times)
        print(
            f"{name} d={args.d} p={pt.p:g} pymatching={pymatching.__version__} {backend} "
            f"{ms:.5f} ms/shot {ms / bundle.rounds:.5f} ms/round"
        )


if __name__ == "__main__":
    main()
