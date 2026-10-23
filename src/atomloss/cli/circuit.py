"""atomloss circuit: Export or inspect the circuit of one point of a config."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import stim

    from atomloss.circuits import CircuitBundle
    from atomloss.config import Config, DecoderConfig, Point

EXIT_OK = 0
EXIT_CONFIG = 3

# = atomloss.circuits.visualize.DIAGRAMS (kept here: light import; checked by the tests).
DIAGRAMS = (
    "timeline-svg",
    "timeline-text",
    "timeslice-svg",
    "detslice-svg",
    "detslice-with-ops-svg",
    "matchgraph-svg",
    "matchgraph-3d",
)
FORMATS = ("stim", "crumble", *DIAGRAMS, "dem", "stats")
TICK_DIAGRAMS = frozenset(
    {"timeline-svg", "timeline-text", "timeslice-svg", "detslice-svg", "detslice-with-ops-svg"}
)
FLAT_BY_DEFAULT = frozenset({"crumble", *DIAGRAMS})


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Export or inspect the circuit of a config point",
        description=(
            "Build the circuit of point (D, P) of CONFIG and print it (or write it to -o FILE). "
            "Formats: stim (full-precision program text), crumble (a Crumble URL), stim diagrams "
            "(timeline / timeslice / detslice SVG, ...), dem (detector error model: of the "
            "loss-free circuit, or with --loss-events the gauge-tolerant DEM of that loss "
            "pattern) and stats (sizes, detectors per tag, loss sites by kind and qubit role, "
            "operations, depth). The circuit shown is the config's loss circuit, optionally "
            "restricted to a decoder's detectors and observable (--decoder), regenerated for a "
            "loss pattern (--loss-events: lost gates removed, lost measurements randomized), "
            "without Pauli noise (--noiseless) or without loss instructions (--strip-loss)."
        ),
    )
    add_point_arguments(p)
    p.add_argument(
        "-f",
        "--format",
        choices=FORMATS,
        default="stim",
        metavar="FORMAT",
        help=f"one of {', '.join(FORMATS)} (default: stim)",
    )
    p.add_argument(
        "--noiseless",
        action="store_true",
        help="drop the Pauli noise channels (loss stays; add --strip-loss for the ideal circuit)",
    )
    p.add_argument(
        "--strip-loss",
        action="store_true",
        help="drop the loss instructions (I_ERROR[loss], R[REFILL])",
    )
    p.add_argument(
        "--loss-events",
        type=_event_list,
        metavar="IDS",
        help="comma-separated loss ids (flat order of I_ERROR[loss] targets; see --format stats "
        "and atomloss.circuits.visualize.loss_sites): the circuit seen by that loss pattern",
    )
    p.add_argument(
        "--decoder",
        metavar="LABEL",
        help="keep only the detectors and observable of decoder LABEL ([decoders.LABEL])",
    )
    p.add_argument(
        "--flat-coords",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="map QUBIT_COORDS(x, y, px, py) to (x + S*px, y + S*py) and DETECTOR(x, y, t, px, py) "
        "to (x + S*px, y + S*py, t) (default: on for crumble and diagrams, off otherwise)",
    )
    p.add_argument(
        "--spacing",
        type=float,
        metavar="S",
        help="patch spacing S of the flat coordinates (implies --flat-coords; default: largest "
        "patch x coordinate + 2)",
    )
    p.add_argument(
        "--tick",
        type=_tick,
        metavar="T|A:B",
        help="diagrams: only TICK T, or TICKs A..B-1 (needed for readable time/det slices)",
    )
    p.add_argument("--json", action="store_true", help="stats: print JSON instead of text")
    p.add_argument(
        "-o", "--output", type=Path, metavar="FILE", help="write to FILE (default: stdout)"
    )
    return p


def add_point_arguments(p: argparse.ArgumentParser) -> None:
    """CONFIG, -d and (-p | --p-index): one point of a config (also used by ``atomloss bench``)."""
    p.add_argument("config", type=Path, metavar="CONFIG", help="atomloss/1 TOML config")
    p.add_argument(
        "-d",
        "--distance",
        type=int,
        required=True,
        metavar="D",
        help="code distance (need not be in [sweep].distances)",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-p",
        type=float,
        dest="p",
        metavar="P",
        help="physical error rate (any valid value; the [noise] multipliers apply)",
    )
    group.add_argument(
        "--p-index", type=int, metavar="I", help="index I into [sweep].p (negative from the end)"
    )


def run(args: argparse.Namespace) -> int:
    cfg = load(args.config)
    if cfg is None:
        return EXIT_CONFIG
    from atomloss.config import ConfigError

    try:
        point = point_of(cfg, args.distance, p=args.p, p_index=args.p_index)
        decoder = decoder_of(cfg, args.decoder)
        _check_options(args)
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    from atomloss.circuits import build_circuit

    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    try:
        view = CircuitView.build(
            bundle,
            decoder=decoder,
            decoder_label=args.decoder,
            loss_events=args.loss_events,
            noiseless=args.noiseless,
            strip_loss=args.strip_loss,
        )
        text = render(view, point, args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    if not text.endswith("\n"):
        text += "\n"
    if args.output is None:
        sys.stdout.write(text)
    else:
        from atomloss.util.atomic import write_text_atomic

        write_text_atomic(args.output, text)
        print(f"wrote {args.output}", file=sys.stderr)
    return EXIT_OK


# ------------------------------------------------------------------------------------------------
# Shared with atomloss info / bench


def load(path: Path) -> Config | None:
    """The config at ``path``, or None after printing the error."""
    from atomloss.config import ConfigError, load_config

    try:
        return load_config(path)
    except ConfigError as exc:
        print(f"error: {path}: {exc}", file=sys.stderr)
    except OSError as exc:
        print(f"error: cannot read {path}: {exc.strerror or exc}", file=sys.stderr)
    return None


def point_of(cfg: Config, d: int, *, p: float | None = None, p_index: int | None = None) -> Point:
    """Point (d, p) of ``cfg``, with p given by value or by its index into ``[sweep].p``.

    ``d`` and ``p`` need not be in the sweep but must be valid for the config (the distance for
    the variant, the noise rates at p). ``p_index`` of the result is the position of ``p`` in
    ``[sweep].p``, or -1. Raises ``ConfigError`` or ``ValueError``.
    """
    import dataclasses

    from atomloss.config import ConfigError, SweepSpec
    from atomloss.config.schema import check_distance

    check_distance(cfg.code.variant, d, "-d")
    ps = cfg.sweep.p
    if (p is None) == (p_index is None):
        raise ValueError("give exactly one of p and p_index")
    if p_index is not None:
        if not -len(ps) <= p_index < len(ps):
            raise ValueError(f"--p-index {p_index} out of range for {len(ps)} values of [sweep].p")
        index = p_index % len(ps)
        value = ps[index]
    else:
        assert p is not None
        hits = [i for i, q in enumerate(ps) if math.isclose(q, p, rel_tol=1e-9, abs_tol=0.0)]
        index = hits[0] if hits else -1
        value = ps[index] if hits else p
    try:
        sweep = SweepSpec(distances=(d,), p=(value,))
    except ConfigError as exc:
        raise ValueError(f"-p: {exc.reason}") from None
    try:  # re-validates the noise rates at this p
        single = dataclasses.replace(cfg, sweep=sweep)
    except ConfigError as exc:
        raise ValueError(f"p={value:g}: {exc}") from None
    (point,) = single.points()
    return dataclasses.replace(point, p_index=index)


def decoder_of(cfg: Config, label: str | None) -> DecoderConfig | None:
    if label is None:
        return None
    try:
        return cfg.decoders[label]
    except KeyError:
        raise ValueError(f"--decoder {label}: no such decoder; have {list(cfg.decoders)}") from None


def point_text(point: Point) -> str:
    where = f"p_index {point.p_index}" if point.p_index >= 0 else "not in [sweep].p"
    return f"d={point.d} p={point.p:.6g} ({where})"


def table(rows: Sequence[Sequence[str]], *, left: int = 1, free_last: bool = False) -> list[str]:
    """Aligned text rows: the first ``left`` columns left-aligned, the others right-aligned; with
    ``free_last`` the last column is appended unpadded."""
    if not rows:
        return []
    n = len(rows[0]) - free_last
    widths = [max(len(r[i]) for r in rows) for i in range(n)]
    out: list[str] = []
    for r in rows:
        cells = [
            v.ljust(w) if i < left else v.rjust(w)
            for i, (v, w) in enumerate(zip(r[:n], widths, strict=True))
        ]
        out.append("  ".join([*cells, *r[n:]]).rstrip())
    return out


# ------------------------------------------------------------------------------------------------
# Circuit selection and rendering


@dataclass(frozen=True, slots=True)
class CircuitView:
    """The circuit that ``atomloss circuit`` shows, and how it was derived from the bundle."""

    bundle: CircuitBundle
    circuit: stim.Circuit
    decoder: str | None
    loss_events: tuple[int, ...] | None
    noiseless: bool
    strip_loss: bool
    pattern: dict[str, Any] | None  # --loss-events: what the pattern does to the circuit

    @classmethod
    def build(
        cls,
        bundle: CircuitBundle,
        *,
        decoder: DecoderConfig | None = None,
        decoder_label: str | None = None,
        loss_events: Sequence[int] | None = None,
        noiseless: bool = False,
        strip_loss: bool = False,
    ) -> CircuitView:
        """Restrict to ``decoder``'s filters, then regenerate for ``loss_events`` (from the
        Pauli-free circuit if ``noiseless``) or drop Pauli noise / loss instructions."""
        import numpy as np

        from atomloss.loss import LossModel, circuit_from_loss_events, strip_pauli_noise

        circuit = bundle.circuit
        if decoder is not None:
            if not len(bundle.detector_columns(decoder.detectors)):
                raise ValueError(f"decoder {decoder_label}: its detector filter selects nothing")
            bundle.observable_index(decoder.observable)
            circuit = bundle.filtered(decoder.detectors, decoder.observable)
        pattern = None
        events = None
        if loss_events is not None:
            events = tuple(sorted(set(loss_events)))
            model = LossModel.from_circuit(circuit)
            if events and (events[0] < 0 or events[-1] >= model.num_loss):
                raise ValueError(
                    f"--loss-events must lie in [0, {model.num_loss}) for this circuit, got "
                    f"{list(events)}"
                )
            ids = np.asarray(events, dtype=np.int64)
            lost = model.loss_to_measurement.mask(ids, model.num_measurements)
            pattern = {
                "events": list(events),
                "dropped_gates": int(model.loss_to_gate.mask(ids, model.num_gates).sum()),
                "lost_measurements": np.flatnonzero(lost).tolist(),
            }
            if noiseless:
                model = LossModel.from_circuit(model.pauli_free_circuit)
            circuit = circuit_from_loss_events(model, events)
        else:
            if strip_loss:
                circuit = LossModel.from_circuit(circuit).circuit_without_loss
            if noiseless:
                circuit = strip_pauli_noise(circuit)
        return cls(
            bundle=bundle,
            circuit=circuit,
            decoder=decoder_label if decoder is not None else None,
            loss_events=events,
            noiseless=noiseless,
            strip_loss=strip_loss or events is not None,
            pattern=pattern,
        )

    def dem(self) -> stim.DetectorErrorModel:
        """The loss-free DEM, or the gauge-tolerant DEM of the loss pattern."""
        from atomloss.loss import LossModel, gauge_tolerant_dem

        if self.loss_events is not None:
            return gauge_tolerant_dem(self.circuit)
        circuit = self.circuit
        if not self.strip_loss:  # R[REFILL] is a real reset for stim
            circuit = LossModel.from_circuit(circuit).circuit_without_loss
        return circuit.detector_error_model()


def render(view: CircuitView, point: Point, args: argparse.Namespace) -> str:
    """The text of ``args.format`` for ``view``."""
    from atomloss.circuits import exact_text, visualize as viz

    fmt = args.format
    flat = args.flat_coords
    if flat is None:  # --spacing alone asks for flat coordinates too
        flat = fmt in FLAT_BY_DEFAULT or args.spacing is not None
    circuit = view.circuit
    if fmt == "stats":
        stats = circuit_stats(view, point)
        return json.dumps(stats, indent=1) if args.json else stats_text(stats)
    if fmt == "crumble":
        return viz.to_crumble_url(circuit, flat=flat, spacing=args.spacing)
    if fmt in DIAGRAMS:
        extra: dict[str, object] = {} if args.tick is None else {"tick": args.tick}
        return viz.diagram(circuit, fmt, flat=flat, spacing=args.spacing, **extra)
    if fmt == "dem":
        if flat:
            view = _with_circuit(view, viz.flat_coords(circuit, args.spacing))
        return str(view.dem())
    assert fmt == "stim"
    return exact_text(viz.flat_coords(circuit, args.spacing) if flat else circuit)


def circuit_stats(view: CircuitView, point: Point) -> dict[str, Any]:
    """``atomloss circuit --format stats`` data (JSON-safe)."""
    import hashlib

    from atomloss.circuits.visualize import circuit_summary, qubit_roles
    from atomloss.loss import LossModel

    bundle = view.bundle
    roles = qubit_roles(bundle)
    spec = bundle.spec
    summary = circuit_summary(view.circuit, roles=roles)
    out: dict[str, Any] = {
        "variant": spec.variant.name,
        "experiment": spec.experiment.name,
        "bases": [b.name for b in spec.bases],
        "d": point.d,
        "p": point.p,
        "p_index": point.p_index,
        "rounds": bundle.rounds,
        "num_patches": bundle.num_patches,
        "bundle_sha256": bundle.sha256,
        "circuit_sha256": hashlib.sha256(str(view.circuit).encode()).hexdigest(),
        "view": {
            "decoder": view.decoder,
            "loss_events": None if view.loss_events is None else list(view.loss_events),
            "noiseless": view.noiseless,
            "strip_loss": view.strip_loss,
        },
        "qubits_by_role": {r: roles.count(r) for r in sorted(set(roles), key=_role_order)},
        **summary,
    }
    if summary["loss_sites"]["total"]:
        model = LossModel.from_circuit(view.circuit)
        out["heralded_measurements"] = int((model.measurement_to_loss.lengths() > 0).sum())
    if view.pattern is not None:
        out["pattern"] = view.pattern
    return out


def stats_text(s: dict[str, Any]) -> str:
    """Human-readable ``circuit_stats``."""
    loss = s["loss_sites"]
    where = f"p_index {s['p_index']}" if s["p_index"] >= 0 else "not in [sweep].p"
    rows: list[tuple[str, str]] = [
        (
            "circuit",
            f"{s['variant']} {s['experiment']} (bases {''.join(s['bases'])}), d={s['d']}, "
            f"p={s['p']:.6g} ({where}), {s['rounds']} rounds",
        ),
        ("view", _view_text(s["view"])),
        ("sha256", _sha_text(s)),
        (
            "qubits",
            f"{s['num_qubits']} ("
            + ", ".join(f"{n} {r}" for r, n in s["qubits_by_role"].items())
            + ")",
        ),
        ("detectors", f"{s['num_detectors']}: " + _counts(s["detectors_by_tag"])),
        (
            "observables",
            f"{s['num_observables']}: "
            + ", ".join(
                f"L{o['index']} {o['tag'] or '(untagged)'} ({o['records']} records)"
                for o in s["observables"]
            ),
        ),
    ]
    meas = f"{s['num_measurements']}"
    if "heralded_measurements" in s:
        meas += f" ({s['heralded_measurements']} can be heralded lost)"
    rows.append(("measurements", meas))
    rows.append(("loss sites", f"{loss['total']}: " + _counts(loss["by_kind"])))
    if loss["total"] and "by_kind_role" in loss:
        for role, n in sorted(loss["by_role"].items(), key=lambda kv: _role_order(kv[0])):
            kinds = {
                k.split("/")[0]: v
                for k, v in loss["by_kind_role"].items()
                if k.endswith(f"/{role}")
            }
            rows.append(("", f"{role} {n} ({_counts(kinds)})"))
    if "pattern" in s:
        pat = s["pattern"]
        lost = pat["lost_measurements"]
        rows.append(
            (
                "pattern",
                f"{len(pat['events'])} loss events: {pat['dropped_gates']} gates dropped, "
                f"{len(lost)} measurements randomized {lost}",
            )
        )
    rows.append(("operations", _counts(s["operations"])))
    rows.append(("noise", _counts(s["noise"])))
    rows.append(("time", f"{s['ticks']} ticks, depth {s['depth']} (ticks with operations)"))
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"{k.ljust(width)}  {v}" for k, v in rows)


def _sha_text(s: dict[str, Any]) -> str:
    if s["circuit_sha256"] == s["bundle_sha256"]:
        return s["circuit_sha256"]
    return f"{s['circuit_sha256']} (point circuit {s['bundle_sha256']})"


def _role_order(role: str) -> tuple[bool, str]:
    return (role != "data", role)


def _view_text(view: dict[str, Any]) -> str:
    parts: list[str] = []
    if view["decoder"] is not None:
        parts.append(f"decoder {view['decoder']}")
    if view["loss_events"] is not None:
        parts.append(f"loss events {view['loss_events']}")
    if view["noiseless"]:
        parts.append("no Pauli noise")
    if view["strip_loss"]:
        parts.append("no loss instructions")
    return ", ".join(parts) or "full loss circuit"


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in counts.items()) or "-"


def _with_circuit(view: CircuitView, circuit: stim.Circuit) -> CircuitView:
    import dataclasses

    return dataclasses.replace(view, circuit=circuit)


def _check_options(args: argparse.Namespace) -> None:
    fmt = args.format
    if args.tick is not None and fmt not in TICK_DIAGRAMS:
        raise ValueError(f"--tick applies to {', '.join(sorted(TICK_DIAGRAMS))}, not {fmt}")
    if args.json and fmt != "stats":
        raise ValueError("--json applies to --format stats only")
    if args.spacing is not None and args.flat_coords is False:
        raise ValueError("--spacing needs --flat-coords")
    if args.spacing is not None and not (math.isfinite(args.spacing) and args.spacing > 0):
        raise ValueError(f"--spacing must be > 0, got {args.spacing}")


def _event_list(text: str) -> tuple[int, ...]:
    items = [t.strip() for t in text.split(",") if t.strip()]
    try:
        return tuple(int(t) for t in items)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated loss ids, got {text!r}"
        ) from None


def _tick(text: str) -> int | range:
    try:
        if ":" in text:
            lo, _, hi = text.partition(":")
            start, stop = int(lo), int(hi)
            if not 0 <= start < stop:
                raise ValueError
            return range(start, stop)
        tick = int(text)
        if tick < 0:
            raise ValueError
        return tick
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected T or A:B with 0 <= A < B, got {text!r}"
        ) from None
