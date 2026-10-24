"""Benchmark the loss samplers on MIDSWAP memory circuits (alternating orders, 3d rounds).

Measures single-core throughput of ``LossSampler`` (target: >= 30k shots/s at d = 9) and, for
reference, the cost of ``LossModel.from_circuit`` and of one ``circuit_from_loss_events``.
``--sampler`` picks the sampler under test: ``stim`` (``LossSampler``, the default), ``masked``
or ``port`` (the numba samplers of ``atomloss.loss.frames``; both print the dropped gates per
shot and time their first call, which compiles or loads the sampling kernels, separately;
``port`` also prints its precompute time, which in a fresh environment includes compiling the
precompute kernels), or ``reference`` (``ReferenceSampler``; use few patterns).

    uv run --offline python tools/bench_sampler.py                # d = 7 and 9
    uv run --offline python tools/bench_sampler.py -d 9 --patterns 10000 -m 2 --profile
    uv run --offline python tools/bench_sampler.py -d 9 --sampler masked
    uv run --offline python tools/bench_sampler.py --circuit some.stim.gz

Circuits for ``-d`` come from ``atomloss.circuits`` at the production noise of the near-threshold
MIDSWAP configs (p = 0.0240, loss and herald multipliers 0.25); when that package is unavailable
the golden fixture ``midswap_mem_alt_d{d}_prod`` is used if present.
"""

from __future__ import annotations

import argparse
import gzip
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import stim

from atomloss.loss import LossModel, LossSampler, ReferenceSampler, circuit_from_loss_events

if TYPE_CHECKING:
    from atomloss.loss.frames import FrameSampler

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "fixtures" / "golden" / "circuits"
PROD_P = 0.02402123320025837
PROD_HERALD_FLIP = 0.25 * PROD_P
SAMPLERS = ("stim", "masked", "port", "reference")


def midswap_circuit(d: int) -> tuple[stim.Circuit, str]:
    try:
        from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
        from atomloss.config.enums import Basis, Experiment, Order, Variant
    except ImportError:
        path = GOLDEN / f"midswap_mem_alt_d{d}_prod.stim.gz"
        if not path.is_file():
            raise SystemExit(f"no circuit for d={d}: no atomloss.circuits, no {path}") from None
        return stim.Circuit(gzip.decompress(path.read_bytes()).decode()), f"fixture {path.name}"
    spec = CircuitSpec(
        variant=Variant.MIDSWAP,
        experiment=Experiment.MEMORY,
        bases=(Basis.Z,),
        rounds_per_distance=3,
        x_order=(Order.N0, Order.N3),
        z_order=(Order.Z0, Order.Z3),
    )
    mult = NoiseRates(
        reset=0.5,
        gate1=0.5,
        gate2=0.5,
        measure=0.5,
        idle_pauli=0.5,
        loss=0.25,
        idle_loss=0.25,
        herald_flip=0.25,
    )
    bundle = build_circuit(spec, d, NoiseRates.scaled(mult, PROD_P))
    return bundle.circuit, f"atomloss.circuits MIDSWAP d={d}"


def load_circuit(path: str) -> stim.Circuit:
    data = Path(path).read_bytes()
    return stim.Circuit((gzip.decompress(data) if path.endswith(".gz") else data).decode())


class ProfilingSampler(LossSampler):
    """LossSampler that accumulates wall time per step kind."""

    def __init__(self, circuit: stim.Circuit, herald_flip: float) -> None:
        super().__init__(circuit, herald_flip)
        self.seconds: dict[str, float] = defaultdict(float)
        for name in (
            "_segment",
            "_loss",
            "_refill",
            "_shuttle",
            "_gate2",
            "_measure",
            "_migrate",
            "_finish",
        ):
            setattr(self, name, self._timed(name.strip("_"), getattr(self, name)))

    def _timed(self, label: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any) -> Any:
            start = time.perf_counter()
            try:
                return fn(*args)
            finally:
                self.seconds[label] += time.perf_counter() - start

        return wrapper


def make_sampler(
    kind: str, circuit: stim.Circuit, herald_flip: float, profile: bool
) -> LossSampler | ReferenceSampler | FrameSampler:
    if kind == "stim":
        return (ProfilingSampler if profile else LossSampler)(circuit, herald_flip)
    if kind == "reference":
        return ReferenceSampler(circuit, herald_flip)
    from atomloss.loss.frames import MaskedFrameSampler, PortSampler

    return (MaskedFrameSampler if kind == "masked" else PortSampler)(circuit, herald_flip)


def bench(label: str, circuit: stim.Circuit, args: argparse.Namespace) -> None:
    start = time.perf_counter()
    model = LossModel.from_circuit(circuit)
    model_s = time.perf_counter() - start
    rng = np.random.default_rng(0)
    events = np.flatnonzero(rng.random(model.num_loss) < model.loss_prob)
    start = time.perf_counter()
    circuit_from_loss_events(model, events)
    regen_s = time.perf_counter() - start

    start = time.perf_counter()
    sampler = make_sampler(args.sampler, circuit, args.herald_flip, args.profile)
    compile_s = time.perf_counter() - start
    shots = args.patterns * args.m
    start = time.perf_counter()
    sampler.sample(min(args.patterns, 64), args.m, 0)  # warm-up
    first_s = time.perf_counter() - start
    if isinstance(sampler, ProfilingSampler):
        sampler.seconds.clear()
    best = float("inf")
    for rep in range(args.repeats):
        start = time.perf_counter()
        sampler.sample(args.patterns, args.m, rep + 1)
        best = min(best, time.perf_counter() - start)
    print(label if args.sampler == "stim" else f"{label} [{args.sampler}]")
    print(
        f"  qubits={circuit.num_qubits} detectors={circuit.num_detectors} "
        f"measurements={circuit.num_measurements} loss_events={model.num_loss} "
        f"gates={model.num_gates} losses/pattern={model.loss_prob.sum():.1f}"
    )
    print(
        f"  LossModel.from_circuit {model_s:.3f} s | circuit_from_loss_events "
        f"{regen_s * 1e3:.1f} ms ({len(events)} events) | sampler compile {compile_s:.3f} s"
    )
    precompute = getattr(sampler, "precompute_seconds", None)
    if args.sampler in ("masked", "port"):
        extra = f" | port precompute {precompute:.3f} s" if precompute is not None else ""
        print(f"  first call (numba compile or cache load) {first_s:.3f} s{extra}")
    print(
        f"  sample(n={args.patterns}, m={args.m}): best of {args.repeats} = {best:.3f} s -> "
        f"{best / shots * 1e6:.1f} us/shot, {shots / best:,.0f} shots/s/core"
    )
    removed = getattr(sampler, "removed_gates_per_shot", None)
    if removed is not None:
        print(f"  dropped gates per shot {removed:.1f}")
    if isinstance(sampler, ProfilingSampler):
        total = sum(sampler.seconds.values())
        parts = sorted(sampler.seconds.items(), key=lambda kv: -kv[1])
        print("  per step kind: " + ", ".join(f"{k} {v / total:.0%}" for k, v in parts))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("-d", "--distance", type=int, action="append", help="MIDSWAP distance")
    parser.add_argument("--circuit", action="append", default=[], help=".stim or .stim.gz file")
    parser.add_argument("--patterns", type=int, default=10_000, help="loss patterns per call")
    parser.add_argument("-m", type=int, default=2, help="shots per pattern")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--herald-flip", type=float, default=PROD_HERALD_FLIP)
    parser.add_argument("--profile", action="store_true", help="time each step kind (stim only)")
    parser.add_argument(
        "--sampler", choices=SAMPLERS, default="stim", help="sampler to benchmark (default: stim)"
    )
    args = parser.parse_args(argv)
    if args.profile and args.sampler != "stim":
        parser.error("--profile needs --sampler stim")
    if args.distance is None and not args.circuit:
        args.distance = [7, 9]
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for d in args.distance or ():
        circuit, label = midswap_circuit(d)
        bench(label, circuit, args)
    for path in args.circuit:
        bench(path, load_circuit(path), args)


if __name__ == "__main__":
    main()
