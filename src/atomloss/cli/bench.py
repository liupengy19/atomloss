"""atomloss bench: Benchmark the sampler and the decoders of a config on one point."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from atomloss.cli.circuit import add_point_arguments, load, point_of, point_text, table

if TYPE_CHECKING:
    from atomloss.circuits import CircuitBundle
    from atomloss.config import Config, Point
    from atomloss.decoders.cache import PrepCache
    from atomloss.loss.batch import ShotBatch
    from atomloss.loss.sampler import LossSampler
    from atomloss.sim.engine import Preparer
    from atomloss.sim.tasks import SessionLike

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_CONFIG = 3
DEFAULT_SHOTS = 1000
DEFAULT_REPEAT = 3


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Benchmark the sampler and the decoders of a config on one point",
        description=(
            "Time, in this process, the fast loss sampler (shots/s, with the config's "
            "shots_per_pattern and block size; the circuit compile is reported separately) and "
            "each decoder on point (D, P): prepare and open once, then decode every shot on its "
            "own --repeat times (ms per shot: mean, p50, p95, max). Matching decoders are also "
            "timed decoding whole blocks, as runs do ('batch' ms per shot). The decoders' "
            "logical error rate and status counts on the benchmark shots are shown as a sanity "
            "check. Exit code 2 when a decoder failed (e.g. no Gurobi license)."
        ),
    )
    add_point_arguments(p)
    p.add_argument(
        "--shots",
        type=int,
        default=DEFAULT_SHOTS,
        metavar="N",
        help=f"shots to sample and decode (default: {DEFAULT_SHOTS}; rounded up to whole patterns)",
    )
    p.add_argument(
        "--decoders",
        type=label_list,
        metavar="LABELS",
        help="comma-separated decoder labels (default: all decoders of CONFIG)",
    )
    p.add_argument(
        "--repeat",
        type=int,
        default=DEFAULT_REPEAT,
        metavar="R",
        help=f"timed passes over the shots, for the sampler and every decoder (default: "
        f"{DEFAULT_REPEAT}; MILP decoders solve shots * R times)",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="prepare without the on-disk preparation cache (time the full build)",
    )
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    return p


def run(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    if cfg is None:
        return EXIT_CONFIG
    from atomloss.config import ConfigError

    try:
        point = point_of(cfg, args.distance, p=args.p, p_index=args.p_index)
        labels = select_labels(cfg, args.decoders)
        if args.shots < 1 or args.repeat < 1:
            raise ValueError("--shots and --repeat must be >= 1")
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    result = bench(
        cfg, point, labels, shots=args.shots, repeat=args.repeat, cache=_cache(args.no_cache)
    )
    print(json.dumps(result.to_dict(), indent=1) if args.json else result.text())
    return EXIT_FAILED if any(d.error for d in result.decoders) else EXIT_OK


# ------------------------------------------------------------------------------------------------
# Shared with atomloss info --calibrate


def select_labels(cfg: Config, labels: Sequence[str] | None) -> tuple[str, ...]:
    """``labels`` (validated) or every decoder label of ``cfg``."""
    if labels is None:
        return tuple(cfg.decoders)
    unknown = [lab for lab in labels if lab not in cfg.decoders]
    if unknown:
        raise ValueError(f"--decoders: no decoder {unknown}; have {list(cfg.decoders)}")
    return tuple(dict.fromkeys(labels))


def sample_blocks(
    sampler: LossSampler, cfg: Config, point: Point, shots: int, *, loop: int = 0
) -> list[ShotBatch]:
    """``ceil(shots / m)`` patterns of loop ``loop`` of ``point``, in the run's RNG blocks, with
    their true loss patterns (which Envelope-BP's oracle mode reads; the sampled bits are the
    same without them)."""
    from atomloss.config.enums import PatternType
    from atomloss.loss.patterns import draw_patterns
    from atomloss.sim.seeds import block_seed, pattern_generator

    sampling = cfg.sampling
    m, size = sampling.shots_per_pattern, sampling.block_patterns
    patterns = -(-shots // m)
    out: list[ShotBatch] = []
    for b, lo in enumerate(range(0, patterns, size)):
        n = min(size, patterns - lo)
        forced = None
        if sampling.patterns.type is not PatternType.BERNOULLI:
            rng = pattern_generator(sampling.seed, point.d, point.p, loop, b)
            forced = draw_patterns(sampler, n, rng, sampling.patterns)
        seed = block_seed(sampling.seed, point.d, point.p, loop, b)
        out.append(sampler.sample(n, m, seed, forced=forced, return_patterns=True))
    return out


def make_sampler(cfg: Config, bundle: CircuitBundle, point: Point) -> tuple[LossSampler, float]:
    """The point's LossSampler and its compile time [s]."""
    from atomloss.loss.sampler import LossSampler

    t = time.perf_counter()
    sampler = LossSampler(
        bundle.circuit, point.noise.herald_flip, pauli_free=cfg.ablation.pauli_free_sampling
    )
    return sampler, time.perf_counter() - t


def make_preparer(cache: PrepCache | None) -> Preparer:
    from atomloss.sim.engine import RegistryPreparer

    return RegistryPreparer(cache)


def _cache(disabled: bool) -> PrepCache | None:
    if disabled:
        return None
    from atomloss.decoders.cache import PrepCache

    return PrepCache()


def label_list(text: str) -> tuple[str, ...]:
    labels = tuple(t.strip() for t in text.split(",") if t.strip())
    if not labels:
        raise argparse.ArgumentTypeError("expected comma-separated decoder labels")
    return labels


# ------------------------------------------------------------------------------------------------
# Benchmark


@dataclass(slots=True)
class DecoderBench:
    label: str
    type: str
    kind: str = ""
    prepare_seconds: float = 0.0
    open_seconds: float = 0.0
    shot_seconds: list[float] = field(default_factory=list)  # one decode call per shot
    batch_seconds: list[float] = field(default_factory=list)  # per pass, whole blocks (matching)
    shots: int = 0
    errors: int = 0
    status: dict[str, int] = field(default_factory=dict)
    error: str = ""

    def shot_ms(self) -> dict[str, float]:
        """mean / p50 / p95 / max of the per-shot decode calls [ms]."""
        import numpy as np

        if not self.shot_seconds:
            return {}
        ms = np.asarray(self.shot_seconds) * 1e3
        p50, p95 = np.percentile(ms, [50, 95])
        return {"mean": float(ms.mean()), "p50": float(p50), "p95": float(p95), "max": ms.max()}

    def batch_ms(self) -> float | None:
        """ms per shot when decoding whole blocks (mean over passes); None if not timed."""
        if not self.batch_seconds or not self.shots:
            return None
        return 1e3 * sum(self.batch_seconds) / (len(self.batch_seconds) * self.shots)

    def to_dict(self) -> dict[str, Any]:
        ms = self.shot_ms()
        return {
            "type": self.type,
            "kind": self.kind,
            "prepare_seconds": self.prepare_seconds,
            "open_seconds": self.open_seconds,
            "shot_ms": {k: float(v) for k, v in ms.items()},
            "batch_ms": self.batch_ms(),
            "shots": self.shots,
            "errors": self.errors,
            "ler": self.errors / self.shots if self.shots else None,
            "status": self.status,
            "error": self.error or None,
        }


@dataclass(slots=True)
class BenchResult:
    point: Point
    shots: int
    repeat: int
    rounds: int
    circuit: dict[str, Any]
    build_seconds: float
    compile_seconds: float
    sample_seconds: list[float]  # per pass
    blocks: int
    decoders: list[DecoderBench]

    @property
    def shots_per_second(self) -> float:
        return self.shots / min(self.sample_seconds)

    def to_dict(self) -> dict[str, Any]:
        pt = self.point
        return {
            "point": {"d": pt.d, "p": pt.p, "p_index": pt.p_index, "rounds": self.rounds},
            "circuit": self.circuit,
            "shots": self.shots,
            "repeat": self.repeat,
            "build_seconds": self.build_seconds,
            "sampler": {
                "compile_seconds": self.compile_seconds,
                "blocks": self.blocks,
                "seconds": self.sample_seconds,
                "shots_per_second": self.shots_per_second,
            },
            "decoders": {d.label: d.to_dict() for d in self.decoders},
        }

    def text(self) -> str:
        c = self.circuit
        best = min(self.sample_seconds)
        lines = [
            f"point     {point_text(self.point)}, {self.rounds} rounds",
            f"circuit   {c['num_qubits']} qubits, {c['num_detectors']} detectors, "
            f"{c['num_measurements']} measurements, {c['num_loss_sites']} loss sites "
            f"(build {self.build_seconds:.3f} s)",
            f"sampler   compile {self.compile_seconds:.3f} s; {self.shots} shots in {self.blocks} "
            f"blocks: {self.shots_per_second:,.0f} shots/s ({1e6 * best / self.shots:.2f} us/shot,"
            f" best of {self.repeat})",
        ]
        header = (
            "decoder",
            "type",
            "kind",
            "prepare_s",
            "open_s",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "max_ms",
            "batch_ms",
            "ler",
            "status",
        )
        rows: list[tuple[str, ...]] = [header]
        for d in self.decoders:
            if d.error:
                rows.append((d.label, d.type, d.kind or "-", *["-"] * 8, f"error: {d.error}"))
                continue
            ms = d.shot_ms()
            batch = d.batch_ms()
            status = ", ".join(f"{k} {v}" for k, v in d.status.items() if k != "ok") or "ok"
            rows.append(
                (
                    d.label,
                    d.type,
                    d.kind,
                    f"{d.prepare_seconds:.3f}",
                    f"{d.open_seconds:.3f}",
                    *(f"{ms[k]:.4g}" for k in ("mean", "p50", "p95", "max")),
                    "-" if batch is None else f"{batch:.4g}",
                    f"{d.errors / d.shots:.4g}" if d.shots else "-",
                    status,
                )
            )
        return "\n".join(lines + table(rows, left=3, free_last=True))


def bench(
    cfg: Config,
    point: Point,
    labels: Sequence[str],
    *,
    shots: int = DEFAULT_SHOTS,
    repeat: int = DEFAULT_REPEAT,
    cache: PrepCache | None = None,
    preparer: Preparer | None = None,
) -> BenchResult:
    """Time the sampler and the decoders ``labels`` of ``cfg`` at ``point`` (in-process)."""
    from atomloss.circuits import build_circuit
    from atomloss.sim.engine import circuit_stats

    t = time.perf_counter()
    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    build_seconds = time.perf_counter() - t
    sampler, compile_seconds = make_sampler(cfg, bundle, point)
    sample_seconds: list[float] = []
    batches: list[ShotBatch] = []
    for _ in range(repeat):
        t = time.perf_counter()
        batches = sample_blocks(sampler, cfg, point, shots)
        sample_seconds.append(time.perf_counter() - t)
    preparer = make_preparer(cache) if preparer is None else preparer
    decoders = [_bench_decoder(cfg, bundle, label, batches, repeat, preparer) for label in labels]
    return BenchResult(
        point=point,
        shots=sum(b.num_shots for b in batches),
        repeat=repeat,
        rounds=bundle.rounds,
        circuit=circuit_stats(bundle),
        build_seconds=build_seconds,
        compile_seconds=compile_seconds,
        sample_seconds=sample_seconds,
        blocks=len(batches),
        decoders=decoders,
    )


def _bench_decoder(
    cfg: Config,
    bundle: CircuitBundle,
    label: str,
    batches: Sequence[ShotBatch],
    repeat: int,
    preparer: Preparer,
) -> DecoderBench:
    import numpy as np

    from atomloss.decoders.base import Status

    dcfg = cfg.decoders[label]
    out = DecoderBench(label, dcfg.type.value)
    session: SessionLike | None = None
    try:
        t = time.perf_counter()
        prepared = preparer(label, bundle, dcfg, map_fn=map)
        out.prepare_seconds = time.perf_counter() - t
        out.kind = prepared.kind
        t = time.perf_counter()
        session = prepared.open()
        out.open_seconds = time.perf_counter() - t
        obs_index = bundle.observable_index(dcfg.observable)
        session.decode(batches[0], np.zeros(1, dtype=np.int64))  # warm-up (lazy setup)
        status = np.zeros(len(Status), dtype=np.int64)
        for r in range(repeat):
            for batch in batches:
                obs = batch.obs_bool()[:, obs_index]
                for k in range(batch.num_shots):
                    sel = np.array([k], dtype=np.int64)
                    t = time.perf_counter()
                    res = session.decode(batch, sel)
                    out.shot_seconds.append(time.perf_counter() - t)
                    if r == 0:
                        out.errors += int(res.pred[0] != obs[k])
                        status[int(res.status[0])] += 1
        out.shots = sum(b.num_shots for b in batches)
        out.status = {s.name.lower(): int(status[s]) for s in Status if status[s]}
        if out.kind == "matching":
            for _ in range(repeat):
                t = time.perf_counter()
                for batch in batches:
                    session.decode(batch)
                out.batch_seconds.append(time.perf_counter() - t)
    except Exception as exc:  # report and continue with the other decoders
        out.error = f"{type(exc).__name__}: {exc}"
    finally:
        if session is not None:
            session.close()
    return out
