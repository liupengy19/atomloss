"""Measure one fixed point on the development stream and verify every prediction.

    uv run python tools/time_belief_matching.py configs/belief_matching/fixed/memory/p0.0_l1.0.toml --d 5

Pin this process to a single core and limit numerical libraries to one thread
for comparable measurements. The output identifies the matching backend.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from pathlib import Path

import numpy as np
import pymatching

from atomloss.circuits import build_circuit
from atomloss.config import EnvelopeBPConfig, EnvelopeMatchingConfig, load_config
from atomloss.decoders import envelope_bp, envelope_matching
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.marginal_matching import ReweightedMatchingSession
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch


def measure(
    decoder: envelope_bp.EnvelopeBPSession | ReweightedMatchingSession,
    batch: ShotBatch,
    warmup: int,
    shots: int,
) -> float:
    """Mean decoder time in ms, excluding sampling, unpacking and verification."""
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
    return float(elapsed[warmup:].mean() / 1e6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--decoder", choices=["bmpe", "em", "both"], default="both")
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    if args.repeat < 1 or args.shots < 1 or args.warmup < 0 or args.shots + args.warmup > 1100:
        p.error("require positive repetitions and shots, and at most 1100 shots including warm-up")
    cfg = load_config(args.config)
    if cfg.meta.tags.get("study") != "fixed" or cfg.meta.tags.get("campaign") != "belief_matching":
        p.error("expected a configs/belief_matching/fixed config")
    if args.d not in cfg.sweep.distances:
        p.error("distance outside the config")
    (pt,) = (pt for pt in cfg.points() if pt.d == args.d)
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    batch = LossSampler(bundle.circuit, pt.noise.herald_flip).sample(550, 2, 21)
    for name, label in [("bmpe", "ebp_rt_av1"), ("em", "em_pub")]:
        if args.decoder not in ("both", name):
            continue
        dc = cfg.decoders[label]
        problem = LossProblem.build(bundle, dc.detectors, dc.observable)
        backend = "rebuild"
        if isinstance(dc, EnvelopeBPConfig):
            session = envelope_bp.prepare(problem, dc).open()
            if session.matcher and session.matcher.in_place:
                backend = "in-place"
        elif isinstance(dc, EnvelopeMatchingConfig):
            session = envelope_matching.prepare(problem, dc).open()
        else:
            raise ValueError(f"unexpected decoder for {name}")
        try:
            times = [measure(session, batch, args.warmup, args.shots) for _ in range(args.repeat)]
        finally:
            session.close()
        ms = statistics.median(times)
        print(
            f"{name} d={args.d} p={pt.p:g} pymatching={pymatching.__version__} {backend} "
            f"{ms:.5f} ms/shot {ms / bundle.rounds:.5f} ms/round"
        )


if __name__ == "__main__":
    main()
