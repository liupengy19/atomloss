"""atomloss info: Describe a config: settings, hashes, points, circuit sizes, decoder costs."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atomloss.cli.bench import label_list, make_preparer, make_sampler, sample_blocks, select_labels
from atomloss.cli.circuit import load, table
from atomloss.plotting.names import DECODER_NAMES, ENVELOPE_NAMES  # stdlib only

if TYPE_CHECKING:
    from atomloss.circuits import CircuitBundle
    from atomloss.config import Config, Point, StoppingSpec
    from atomloss.decoders.cache import PrepCache
    from atomloss.sim.engine import Preparer

EXIT_OK = 0
EXIT_CONFIG = 3
DEFAULT_CALIBRATE = 200
NO_ERRORS_BOUND = 3.0  # with no error in n shots, LER <= 3 / n (95 %): shots are a lower bound


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Describe a config: settings, hashes, points, circuit sizes, decoder costs",
        description=(
            "Print the normalized settings of CONFIG, its config / physics / decoder hashes, the "
            "points with their circuit sizes, and how each decoder's detector / observable "
            "filter resolves at every distance. --calibrate N times, in this process, sampling, "
            "preparing and decoding N shots per point and decoder, and extrapolates the cost of "
            "a run under the [stopping] rule from the error rate seen on those shots (shot "
            "counts marked '>=' are lower bounds: no error was seen)."
        ),
    )
    p.add_argument("config", type=Path, metavar="CONFIG", help="atomloss/1 TOML config")
    p.add_argument(
        "--points",
        nargs="+",
        action="extend",
        metavar="SEL",
        help="describe a subset of points: d=5,7 and/or p=0:2 (p index slice, half-open), "
        "p=1,3 or p=0.0103 (a value of [sweep].p)",
    )
    p.add_argument(
        "--calibrate",
        type=int,
        nargs="?",
        const=DEFAULT_CALIBRATE,
        metavar="N",
        help=f"time N shots per point and decoder (default N: {DEFAULT_CALIBRATE}) and "
        "estimate the cost of the run",
    )
    p.add_argument(
        "--decoders",
        type=label_list,
        metavar="LABELS",
        help="calibrate only these comma-separated decoder labels (default: all)",
    )
    p.add_argument(
        "--workers",
        metavar="N|physical",
        help="workers of the wall-time estimate: N, 'physical' or 'auto' (default: "
        "[runtime].workers, 0 = auto)",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="calibrate without the on-disk preparation cache",
    )
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    return p


def run(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    if cfg is None:
        return EXIT_CONFIG
    from atomloss.sim.plan import PointSelection
    from atomloss.sim.pool import resolve_workers

    try:
        points = cfg.points()
        if args.points:
            points = PointSelection.parse(args.points, cfg.sweep.p).select(points)
            if not points:
                raise ValueError(f"--points {' '.join(args.points)} selects no point")
        labels = select_labels(cfg, args.decoders)
        if args.calibrate is not None and args.calibrate < 1:
            raise ValueError("--calibrate N needs N >= 1")
        workers = resolve_workers(args.workers if args.workers else cfg.runtime.workers)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    from atomloss.circuits import build_circuit

    spec = cfg.circuit_spec()
    bundles = [build_circuit(spec, pt.d, pt.noise) for pt in points]
    data = describe(cfg, args.config, points, bundles)
    calibration: Calibration | None = None
    if args.calibrate is not None:
        from atomloss.decoders.cache import PrepCache

        cache = None if args.no_cache else PrepCache()
        calibration = calibrate(
            cfg,
            points,
            bundles,
            labels,
            shots=args.calibrate,
            workers=workers,
            cache=cache,
            progress=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
        data["calibration"] = calibration.to_dict()
    if args.json:
        print(json.dumps(data, indent=1))
    else:
        text = describe_text(data)
        if calibration is not None:
            text += "\n\n" + calibration.text(cfg.stopping)
        print(text)
    return EXIT_OK


# ------------------------------------------------------------------------------------------------
# Description


def describe(
    cfg: Config, path: Path | None, points: Sequence[Point], bundles: Sequence[CircuitBundle]
) -> dict[str, Any]:
    """JSON-safe description of ``cfg``: normalized config, hashes, points and filters."""
    from atomloss.config import config_hash, decoder_hash, physics_hash
    from atomloss.sim.engine import circuit_stats

    rows: list[dict[str, Any]] = []
    by_d: dict[int, CircuitBundle] = {}
    for pt, bundle in zip(points, bundles, strict=True):
        rows.append({"d": pt.d, "p": pt.p, "p_index": pt.p_index, "rounds": bundle.rounds})
        rows[-1].update(circuit_stats(bundle))
        by_d.setdefault(pt.d, bundle)
    filters: list[dict[str, Any]] = []
    for label, dcfg in cfg.decoders.items():
        for d, bundle in by_d.items():
            entry: dict[str, Any] = {
                "label": label,
                "d": d,
                "detector_tags": list(dcfg.detectors),
                "num_detectors": bundle.num_detectors,
            }
            entry["detectors"] = len(bundle.detector_columns(dcfg.detectors))
            try:
                index = bundle.observable_index(dcfg.observable)
            except ValueError as exc:
                entry["error"] = str(exc)
            else:
                entry["observable_index"] = index
                entry["observable_tag"] = bundle.observable_tags[index]
            filters.append(entry)
    return {
        "config": None if path is None else str(path),
        "normalized": cfg.to_dict(),
        "hashes": {
            "config": config_hash(cfg),
            "physics": physics_hash(cfg),
            "decoders": {label: decoder_hash(cfg, label) for label in cfg.decoders},
        },
        "points": rows,
        "filters": filters,
    }


def describe_text(data: Mapping[str, Any]) -> str:
    """Text form of ``describe``."""
    from atomloss.config import AblationSpec
    from atomloss.config.schema import dump_fields

    cfg = data["normalized"]
    meta = cfg["meta"]
    lines: list[tuple[str, str]] = []
    if data["config"] is not None:
        lines.append(("config", data["config"]))
    name = meta["name"] + (f" -- {meta['description']}" if meta["description"] else "")
    if name:
        lines.append(("name", name))
    if meta["tags"]:
        lines.append(("tags", _kv(meta["tags"])))
    for section in ("code", "noise", "sweep", "sampling", "stopping"):
        lines.append((section, _kv(cfg[section])))
    defaults = dump_fields(AblationSpec())
    changed = {k: v for k, v in cfg["ablation"].items() if v != defaults[k]}
    lines.append(("ablation", _kv(changed) if changed else "(defaults)"))
    lines.append(("runtime", _kv(cfg["runtime"])))
    hashes = data["hashes"]
    lines.append(("hashes", f"config  {hashes['config']}"))
    lines.append(("", f"physics {hashes['physics']}"))
    out = _aligned(lines)

    rows: list[tuple[str, ...]] = [("decoder", "type", "name", "hash", "settings")]
    for label, dec in cfg["decoders"].items():
        settings = {k: v for k, v in dec.items() if k != "type"}
        if not settings.get("detectors"):
            settings["detectors"] = "all"
        rows.append(
            (
                label,
                dec["type"],
                _display_name(dec),
                hashes["decoders"][label].removeprefix("sha256:")[:12],
                _kv(settings),
            )
        )
    out += ["", *table(rows, left=4, free_last=True)]

    rows = [("label", "d", "detectors", "observable")]
    for f in data["filters"]:
        tags = ",".join(f["detector_tags"]) or "all"
        obs = f"error: {f['error']}" if "error" in f else f"L{f['observable_index']} "
        obs += f.get("observable_tag", "")
        rows.append(
            (f["label"], str(f["d"]), f"{f['detectors']}/{f['num_detectors']} ({tags})", obs)
        )
    out += ["", "decoder filters", *table(rows, left=1, free_last=True)]

    header = ("d", "p_index", "p", "rounds", "qubits", "detectors", "meas", "loss_sites", "sha256")
    rows = [header]
    for pt in data["points"]:
        rows.append(
            (
                str(pt["d"]),
                str(pt["p_index"]),
                f"{pt['p']:.6g}",
                str(pt["rounds"]),
                str(pt["num_qubits"]),
                str(pt["num_detectors"]),
                str(pt["num_measurements"]),
                str(pt["num_loss_sites"]),
                pt["sha256"][:12],
            )
        )
    out += ["", f"points ({len(data['points'])})", *table(rows, left=0)]
    return "\n".join(out)


def _display_name(dec: Mapping[str, Any]) -> str:
    kind = str(dec["type"])
    name = DECODER_NAMES.get(kind, kind)
    envelope = str(dec.get("envelope") or "")
    return f"{name} ({ENVELOPE_NAMES.get(envelope, envelope)})" if envelope else name


def _aligned(rows: Sequence[tuple[str, str]]) -> list[str]:
    width = max(len(k) for k, _ in rows)
    return [f"{k.ljust(width)}  {v}".rstrip() for k, v in rows]


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    if isinstance(value, Mapping):
        return "{" + _kv(value, sep=", ") + "}"
    return str(value) if value != "" else '""'


def _kv(table: Mapping[str, Any], sep: str = " ") -> str:
    return sep.join(f"{k}={_value(v)}" for k, v in table.items())


# ------------------------------------------------------------------------------------------------
# Calibration and cost estimate


@dataclass(slots=True)
class DecoderCalibration:
    label: str
    kind: str = ""
    prepare_seconds: float = 0.0
    open_seconds: float = 0.0
    decode_seconds: float = 0.0  # all calibration shots, one decode call per block
    errors: int = 0
    status: dict[str, int] = field(default_factory=dict)  # decoder status counts
    error: str = ""
    ler: float = 0.0  # estimate: errors / shots, or NO_ERRORS_BOUND / shots without errors
    bound: bool = False  # no error seen: ler is an upper bound, shots a lower bound
    shots: int = 0  # expected shots until the decoder stops
    seconds: float = 0.0  # expected decode time of those shots

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "prepare_seconds": self.prepare_seconds,
            "open_seconds": self.open_seconds,
            "decode_seconds": self.decode_seconds,
            "errors": self.errors,
            "status": self.status,
            "ler_estimate": self.ler,
            "lower_bound": self.bound,
            "expected_shots": self.shots,
            "expected_decode_seconds": self.seconds,
            "error": self.error or None,
        }


@dataclass(slots=True)
class PointCalibration:
    point: Point
    shots: int
    compile_seconds: float
    sample_seconds: float
    decoders: list[DecoderCalibration] = field(default_factory=list)

    @property
    def ok(self) -> list[DecoderCalibration]:
        return [d for d in self.decoders if not d.error]

    @property
    def expected_shots(self) -> int:
        """Shots sampled until every (working) decoder has stopped."""
        return max((d.shots for d in self.ok), default=0)

    @property
    def expected_seconds(self) -> float:
        """Core seconds: compile + prepare + sampling + decoding (working decoders only)."""
        fixed = self.compile_seconds + sum(d.prepare_seconds + d.open_seconds for d in self.ok)
        sampling = self.expected_shots * self.sample_seconds / self.shots
        return fixed + sampling + sum(d.seconds for d in self.ok)

    @property
    def bound(self) -> bool:
        return any(d.bound for d in self.ok)

    def to_dict(self) -> dict[str, Any]:
        pt = self.point
        return {
            "d": pt.d,
            "p": pt.p,
            "p_index": pt.p_index,
            "shots": self.shots,
            "compile_seconds": self.compile_seconds,
            "sample_seconds": self.sample_seconds,
            "decoders": {d.label: d.to_dict() for d in self.decoders},
            "expected_shots": self.expected_shots,
            "expected_core_seconds": self.expected_seconds,
            "lower_bound": self.bound,
        }


@dataclass(slots=True)
class Calibration:
    shots: int
    workers: int
    points: list[PointCalibration]

    @property
    def core_seconds(self) -> float:
        return sum(pc.expected_seconds for pc in self.points)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shots": self.shots,
            "workers": self.workers,
            "points": [pc.to_dict() for pc in self.points],
            "expected_core_seconds": self.core_seconds,
            "expected_wall_seconds": self.core_seconds / self.workers,
            "lower_bound": any(pc.bound for pc in self.points),
        }

    def text(self, stopping: StoppingSpec) -> str:
        header = (
            "d",
            "p_index",
            "p",
            "sample_us",
            "decoder",
            "prepare_s",
            "decode_ms",
            "errors",
            "ler~",
            "shots~",
            "core_s~",
            "status",
        )
        rows: list[tuple[str, ...]] = [header]
        for pc in self.points:
            pt = pc.point
            head = (str(pt.d), str(pt.p_index), f"{pt.p:.6g}")
            head += (f"{1e6 * pc.sample_seconds / pc.shots:.3g}",)
            for i, d in enumerate(pc.decoders):
                lead = head if i == 0 else ("",) * len(head)
                if d.error:
                    rows.append((*lead, d.label, *["-"] * 6, f"error: {d.error}"))
                    continue
                ge = ">=" if d.bound else ""
                status = ", ".join(f"{k} {n}" for k, n in d.status.items() if k != "ok")
                rows.append(
                    (
                        *lead,
                        d.label,
                        f"{d.prepare_seconds + d.open_seconds:.3g}",
                        f"{1e3 * d.decode_seconds / pc.shots:.3g}",
                        str(d.errors),
                        ("<=" if d.bound else "") + f"{d.ler:.3g}",
                        ge + f"{d.shots}",
                        ge + f"{d.seconds:.3g}",
                        status or "ok",
                    )
                )
            ge = ">=" if pc.bound else ""
            rows.append(
                (
                    *("",) * len(head),
                    "(point)",
                    "",
                    "",
                    "",
                    "",
                    ge + str(pc.expected_shots),
                    ge + f"{pc.expected_seconds:.3g}",
                    "",
                )
            )
        total = self.core_seconds
        bound = any(pc.bound for pc in self.points)
        ge = ">= " if bound else ""
        s = stopping
        lines = [
            f"calibration ({self.shots} shots per point, in-process; cost under min_errors="
            f"{s.min_errors} min_loops={s.min_loops} first_loop_shots={s.first_loop_shots} "
            f"growth={s.growth:g} max_loop_shots={s.max_loop_shots} max_shots={s.max_shots})",
            *table(rows, left=0, free_last=True),
            f"estimate: {ge}{total / 3600:.3g} core-h for {len(self.points)} points, "
            f"{ge}{_duration(total / self.workers)} on {self.workers} workers (ideal scaling)",
        ]
        if s.max_seconds:
            lines.append(f"(max_seconds={s.max_seconds:g} may stop points earlier)")
        return "\n".join(lines)


def calibrate(
    cfg: Config,
    points: Sequence[Point],
    bundles: Sequence[CircuitBundle],
    labels: Sequence[str],
    *,
    shots: int = DEFAULT_CALIBRATE,
    workers: int = 1,
    cache: PrepCache | None = None,
    preparer: Preparer | None = None,
    progress: Callable[[str], None] | None = None,
) -> Calibration:
    """Time ``shots`` shots per point and decoder in-process and extrapolate the run's cost."""
    preparer = make_preparer(cache) if preparer is None else preparer
    out: list[PointCalibration] = []
    for i, (pt, bundle) in enumerate(zip(points, bundles, strict=True)):
        if progress is not None:
            progress(f"calibrating point {i + 1}/{len(points)}: d={pt.d} p={pt.p:.6g}")
        sampler, compile_seconds = make_sampler(cfg, bundle, pt)
        t = time.perf_counter()
        batches = sample_blocks(sampler, cfg, pt, shots)
        sample_seconds = time.perf_counter() - t
        n = sum(b.num_shots for b in batches)
        pc = PointCalibration(pt, n, compile_seconds, sample_seconds)
        for label in labels:
            dc = _calibrate_decoder(cfg, bundle, label, batches, preparer)
            if not dc.error:
                dc.bound = dc.errors == 0
                dc.ler = (dc.errors or NO_ERRORS_BOUND) / n
                dc.shots = expected_shots(dc.ler, cfg.stopping, cfg.sampling)
                dc.seconds = dc.shots * dc.decode_seconds / n
            pc.decoders.append(dc)
        out.append(pc)
    return Calibration(shots, workers, out)


def expected_shots(ler: float, stopping: StoppingSpec, sampling: Any) -> int:
    """Shots after which a decoder with error rate ``ler`` stops, if every loop sees its
    expected number of errors (the ``max_seconds`` guard is ignored)."""
    from atomloss.sim.plan import LoopSchedule, decide

    m = sampling.shots_per_pattern
    schedule = LoopSchedule(stopping, m, sampling.block_patterns)
    done = 0
    for k in range(sys.maxsize):
        plan = schedule.plan(k)
        if plan is None:
            break
        done += plan.shots
        if decide(math.floor(ler * done), k + 1, done, 0.0, stopping, m) is not None:
            break
    return done


def _calibrate_decoder(
    cfg: Config, bundle: CircuitBundle, label: str, batches: Sequence[Any], preparer: Preparer
) -> DecoderCalibration:
    import numpy as np

    from atomloss.decoders.base import Status

    dcfg = cfg.decoders[label]
    out = DecoderCalibration(label)
    session = None
    try:
        t = time.perf_counter()
        prepared = preparer(label, bundle, dcfg, map_fn=map)
        out.prepare_seconds = time.perf_counter() - t
        out.kind = prepared.kind
        t = time.perf_counter()
        session = prepared.open()
        out.open_seconds = time.perf_counter() - t
        obs_index = bundle.observable_index(dcfg.observable)
        counts: Counter[int] = Counter()
        for batch in batches:
            t = time.perf_counter()
            res = session.decode(batch)
            out.decode_seconds += time.perf_counter() - t
            out.errors += int((res.pred != batch.obs_bool()[:, obs_index]).sum())
            counts.update(np.asarray(res.status).tolist())
        out.status = {Status(code).name.lower(): n for code, n in sorted(counts.items())}
    except Exception as exc:  # report and continue with the other decoders
        out.error = f"{type(exc).__name__}: {exc}"
    finally:
        if session is not None:
            session.close()
    return out


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.3g} s"
    if seconds < 7200:
        return f"{seconds / 60:.3g} min"
    if seconds < 172800:
        return f"{seconds / 3600:.3g} h"
    return f"{seconds / 86400:.3g} d"
