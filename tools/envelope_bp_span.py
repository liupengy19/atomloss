"""Check that the Pauli Envelope rows of Envelope-BP describe the loss of one atom exactly.

Envelope-BP models a loss event by its Pauli Envelope rows (``EventRows``, ``Envelope.PAULI``) as
independent fair coins. The sampler instead removes the gates of the lost atom. This tool
compares, for every reachable loss event of one circuit, the Pauli Envelope rows with the DEM of
the Pauli-free circuit with that event's gates removed (the Remove Gates rows,
``Envelope.REMOVE_GATES``: ``circuit_from_loss_events`` of the single event, gauge-tolerant DEM):

- every Remove Gates mechanism must have p = 1/2;
- the GF(2) span of the Remove Gates rows must equal the span of the Pauli Envelope rows (the
  rank of each and of both together agree): then the gate-removal channel of a single loss is the
  uniform distribution over that span, which is what independent fair coins on the rows give when
  the rows are linearly independent (also counted);
- with ``--detectors Z_0``, also the graph-like rows of the matching side (rows split into parts
  by ``envelope_matching.graphlike_parts`` are counted).

Rows are vectors over the problem's detectors plus the observable. The Remove Gates DEMs (one per
event) run on a fork pool of ``--workers`` processes and go to the decoder cache.

    uv run --offline python tools/envelope_bp_span.py                       # d = 5, all detectors
    uv run --offline python tools/envelope_bp_span.py -d 3 --detectors Z_0 --workers 8
    uv run --offline python tools/envelope_bp_span.py --composition p0.0_l1.0 -p 0.02
"""

from __future__ import annotations

import argparse
import collections
import multiprocessing
import os
import sys
from collections.abc import Sequence

import numpy as np


def rank(rows: Sequence[int]) -> int:
    """GF(2) rank of rows given as integer bit masks."""
    basis: list[int] = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return len(basis)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("-d", type=int, default=5, help="code distance (default 5)")
    ap.add_argument("-p", type=float, default=0.0131, help="physical error rate (default 0.0131)")
    ap.add_argument(
        "--composition", default="p0.2_l0.8", help="Pauli/loss mix pX_lY (default p0.2_l0.8)"
    )
    ap.add_argument(
        "--detectors", default="all", help="'all' (default) or a detector tag, e.g. Z_0"
    )
    ap.add_argument("--workers", type=int, default=min(8, os.process_cpu_count() or 1))
    args = ap.parse_args(argv)

    from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
    from atomloss.config.enums import Envelope, Order, Variant
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.envelope_bp.build import matching_patch
    from atomloss.decoders.envelope_matching import graphlike_parts
    from atomloss.decoders.marginal_matching import BaseGraph
    from atomloss.decoders.problem import LossProblem
    from atomloss.decoders.rows import EventRows
    from atomloss.plotting.names import parse_composition

    mix = parse_composition(args.composition)
    if mix is None:
        ap.error(f"--composition must look like p0.2_l0.8, got {args.composition!r}")
    x, y = mix
    pauli = max(x, 1e-8) * args.p
    loss = y / 2 * args.p
    noise = NoiseRates(
        reset=pauli,
        gate1=pauli,
        gate2=pauli,
        measure=pauli,
        idle_pauli=pauli,
        loss=loss,
        idle_loss=loss,
        herald_flip=loss,
    )
    spec = CircuitSpec(
        variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
    )
    bundle = build_circuit(spec, args.d, noise)
    tags = () if args.detectors == "all" else (args.detectors,)
    problem = LossProblem.build(bundle, tags, "")
    pauli_rows = EventRows.build(problem, Envelope.PAULI)
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        removed = EventRows.build(
            problem, Envelope.REMOVE_GATES, map_fn=pool.imap, cache=PrepCache()
        )
    events = np.flatnonzero(pauli_rows.reachable).tolist()
    pb, rb = pauli_rows.row_bitsets(), removed.row_bitsets()
    half = bool(np.allclose(removed.dem.p, 0.5, rtol=0.0, atol=1e-12)) if removed.num_rows else True
    equal = independent = 0
    mismatch: collections.Counter[tuple[int, int, int]] = collections.Counter()
    for e in events:
        a, b = pb[pauli_rows.rows(e)], rb[removed.rows(e)]
        ra, rr, rj = rank(a), rank(b), rank([*a, *b])
        if ra == rr == rj:
            equal += 1
        else:
            mismatch[(ra, rr, rj)] += 1
        independent += ra == len(a)
    print(
        f"d = {args.d}, {args.composition}, p = {args.p:g}, detectors {args.detectors}: "
        f"{len(events)} reachable loss events, {problem.num_detectors} detectors"
    )
    print(f"all remove-gates mechanisms p = 1/2: {half}")
    print(f"span(remove gates) == span(Pauli Envelope): {equal} / {len(events)}")
    print(f"Pauli Envelope rows linearly independent: {independent} / {len(events)}")
    if mismatch:
        print("(rank Pauli, rank remove gates, rank joint) of the mismatches:", dict(mismatch))
    if tags:
        faults = BaseGraph.from_problem(problem).faults()
        patch = matching_patch(problem)
        split = sum(
            len(graphlike_parts(dets, obs, patch, faults)) > 1
            for e in events
            for dets, obs in pauli_rows.event_keys(e)
        )
        print(f"Pauli Envelope rows split into graph-like parts: {split} / {pauli_rows.num_rows}")
    return 0 if half and equal == len(events) else 1


if __name__ == "__main__":
    sys.exit(main())
