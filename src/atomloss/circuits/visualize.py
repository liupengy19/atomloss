"""Visualization and inspection helpers: flat coordinates, Crumble links, stim SVG diagrams,
loss sites, qubit roles and circuit summaries."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import stim

from atomloss.circuits.bundle import CircuitBundle
from atomloss.circuits.tags import LOSS_TAG, SHUTTLING_SWAP_TAG

type LossKind = Literal["reset", "gate", "measurement", "idle"]
LOSS_KINDS: tuple[LossKind, ...] = ("reset", "gate", "measurement", "idle")
ANCILLA = "ancilla"

DIAGRAMS = (
    "timeline-svg",
    "timeline-text",
    "timeslice-svg",
    "detslice-svg",
    "detslice-with-ops-svg",
    "matchgraph-svg",
    "matchgraph-3d",
)


def _circuit(obj: stim.Circuit | CircuitBundle) -> stim.Circuit:
    return obj.circuit if isinstance(obj, CircuitBundle) else obj


def auto_spacing(circuit: stim.Circuit) -> float:
    """Patch spacing that keeps patches apart: the largest in-patch x coordinate plus 2."""
    xs = [
        inst.gate_args_copy()[0]
        for inst in circuit
        if isinstance(inst, stim.CircuitInstruction) and inst.name == "QUBIT_COORDS"
    ]
    return (max(xs) if xs else 0.0) + 2.0


def flat_coords(obj: stim.Circuit | CircuitBundle, spacing: float | None = None) -> stim.Circuit:
    """Map ``QUBIT_COORDS(x, y, px, py)`` to ``(x + s*px, y + s*py)`` and
    ``DETECTOR(x, y, t, px, py)`` to ``(x + s*px, y + s*py, t)`` (integer-truncated).
    ``spacing=None`` picks ``auto_spacing``.
    """
    circuit = _circuit(obj)
    s = auto_spacing(circuit) if spacing is None else spacing
    out = stim.Circuit()
    for inst in circuit:
        if not isinstance(inst, stim.CircuitInstruction):
            raise ValueError("flat_coords expects a flat circuit")
        args = inst.gate_args_copy()
        if inst.name == "QUBIT_COORDS" and len(args) >= 4:
            x, y, px, py = args[:4]
            new = [int(x + s * px), int(y + s * py)]
        elif inst.name == "DETECTOR" and len(args) >= 5:
            x, y, t, px, py = args[:5]
            new = [int(x + s * px), int(y + s * py), int(t)]
        else:
            out.append(inst)
            continue
        out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), new, tag=inst.tag))
    return out


def to_crumble_url(
    obj: stim.Circuit | CircuitBundle, *, flat: bool = True, spacing: float | None = None
) -> str:
    """Crumble link of the circuit (2-D coordinates by default, as Crumble expects)."""
    circuit = flat_coords(obj, spacing) if flat else _circuit(obj)
    return circuit.to_crumble_url()


def diagram(
    obj: stim.Circuit | CircuitBundle,
    kind: str = "timeline-svg",
    *,
    flat: bool = True,
    spacing: float | None = None,
    **kwargs: object,
) -> str:
    """A stim diagram (``kind`` in ``DIAGRAMS``) as text/SVG; kwargs go to ``Circuit.diagram``."""
    if kind not in DIAGRAMS:
        raise ValueError(f"unknown diagram {kind!r}; choose from {DIAGRAMS}")
    circuit = flat_coords(obj, spacing) if flat else _circuit(obj)
    return str(circuit.diagram(kind, **kwargs))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------
# Inspection


@dataclass(frozen=True, slots=True)
class LossSite:
    """One loss event (target of an ``I_ERROR[loss]``), numbered in flat circuit order."""

    event: int  # loss id, as used by LossModel / circuit_from_loss_events / --loss-events
    qubit: int
    kind: LossKind  # operation the loss follows: reset, gate (CX), measurement, else idle
    p: float
    instruction: int  # index of its I_ERROR[loss] in the flat circuit
    tick: int  # TICKs before it (time step)


def loss_sites(obj: stim.Circuit | CircuitBundle) -> tuple[LossSite, ...]:
    """Every loss event with its qubit, probability and kind.

    The emitter puts the loss of an operation right after the operation and its Pauli noise, and
    idle loss on qubits that sat out a CX layer. A target of ``I_ERROR[loss]`` therefore follows
    reset / gate / measurement when that operation acted on it with nothing but Pauli noise on its
    qubits in between, and is idle loss otherwise (this also splits an ``I_ERROR[loss]`` that
    stim fused from a gate loss and an idle loss with equal probabilities).
    """
    out: list[LossSite] = []
    tail: tuple[LossKind, frozenset[int]] | None = None  # last operation and its qubits
    tick = 0
    circuit = _circuit(obj)
    for i in range(len(circuit)):
        inst = circuit[i]
        if not isinstance(inst, stim.CircuitInstruction):
            raise ValueError("loss_sites expects a flat circuit")
        name = inst.name
        if name == "TICK":
            tick += 1
            tail = None
            continue
        qubits = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if name == "I_ERROR" and inst.tag == LOSS_TAG:
            (p,) = inst.gate_args_copy()
            for q in qubits:
                kind: LossKind = tail[0] if tail is not None and q in tail[1] else "idle"
                out.append(LossSite(len(out), q, kind, p, i, tick))
            continue
        data = stim.gate_data(name)
        if data.is_noisy_gate and not data.produces_measurements:
            if tail is not None and not tail[1].issuperset(qubits):
                tail = None
        elif data.produces_measurements:
            tail = ("measurement", frozenset(qubits))
        elif data.is_reset and not inst.tag:
            tail = ("reset", frozenset(qubits))
        elif data.is_unitary and inst.tag != SHUTTLING_SWAP_TAG:
            tail = ("gate", frozenset(qubits))
        else:  # annotations, shuttling swaps, refills
            tail = None
    return tuple(out)


def qubit_roles(bundle: CircuitBundle) -> tuple[str, ...]:
    """Role of every qubit slot of the bundle's layout: ``"data"`` or ``"ancilla"``.

    Shuttling moves atoms between slots; roles (and the loss ablation masks) refer to slots.
    """
    from atomloss.circuits.layout import Layout, Role
    from atomloss.circuits.variants import VARIANTS

    spec = bundle.spec
    geometry = VARIANTS[spec.variant].geometry(bundle.d, spec.x_order, spec.z_order)
    layout = Layout(geometry, bundle.num_patches)
    if layout.num_qubits != bundle.circuit.num_qubits:
        raise ValueError("bundle circuit does not match its layout")
    local = ["data" if role is Role.DATA else ANCILLA for role in geometry.roles]
    return tuple(local * bundle.num_patches)


def circuit_summary(
    obj: stim.Circuit | CircuitBundle, *, roles: Sequence[str] | None = None
) -> dict[str, Any]:
    """Sizes of a flat circuit as JSON-safe data.

    Keys: qubit / detector / observable / measurement counts, ``detectors_by_tag`` (a detector
    counts once for each of its comma-separated tags), ``observables`` (index, tag, records),
    ``loss_sites`` (total, ``by_kind`` and, with qubit ``roles`` (default: ``qubit_roles`` of a
    bundle), ``by_role`` and ``by_kind_role``), ``operations`` (gates, resets, measurements and
    shuttles counted per qubit or pair, keyed ``NAME`` or ``NAME[tag]``), ``noise`` (channel
    targets per name), ``ticks`` and ``depth`` (time steps that contain an operation).
    """
    circuit = _circuit(obj)
    if roles is None and isinstance(obj, CircuitBundle):
        roles = qubit_roles(obj)
    by_tag: Counter[str] = Counter()
    observables: dict[int, dict[str, Any]] = {}
    operations: Counter[str] = Counter()
    noise: Counter[str] = Counter()
    ticks = depth = 0
    busy = False
    for inst in circuit:
        if not isinstance(inst, stim.CircuitInstruction):
            raise ValueError("circuit_summary expects a flat circuit")
        name = inst.name
        if name == "TICK":
            ticks += 1
            depth += busy
            busy = False
            continue
        if name == "DETECTOR":
            by_tag.update(inst.tag.split(",") if inst.tag else ["(untagged)"])
            continue
        if name == "OBSERVABLE_INCLUDE":
            index = int(inst.gate_args_copy()[0])
            entry = observables.setdefault(index, {"index": index, "tag": inst.tag, "records": 0})
            entry["records"] += len(inst.targets_copy())
            continue
        data = stim.gate_data(name)
        n = len(inst.targets_copy())
        if data.is_noisy_gate and not data.produces_measurements:
            if not (name == "I_ERROR" and inst.tag == LOSS_TAG):
                noise[name] += n
            continue
        if data.is_unitary or data.is_reset or data.produces_measurements:
            key = f"{name}[{inst.tag}]" if inst.tag else name
            operations[key] += n // 2 if data.is_two_qubit_gate else n
            busy = True
    depth += busy
    sites = loss_sites(circuit)
    loss: dict[str, Any] = {
        "total": len(sites),
        "by_kind": {k: v for k in LOSS_KINDS if (v := sum(s.kind == k for s in sites))},
    }
    if roles is not None:
        if len(roles) != circuit.num_qubits:
            raise ValueError(f"{len(roles)} roles for {circuit.num_qubits} qubits")
        loss["by_role"] = dict(sorted(Counter(roles[s.qubit] for s in sites).items()))
        pairs = Counter(f"{s.kind}/{roles[s.qubit]}" for s in sites)
        loss["by_kind_role"] = dict(sorted(pairs.items()))
    return {
        "num_qubits": circuit.num_qubits,
        "num_detectors": circuit.num_detectors,
        "num_observables": circuit.num_observables,
        "num_measurements": circuit.num_measurements,
        "detectors_by_tag": dict(sorted(by_tag.items())),
        "observables": [observables[k] for k in sorted(observables)],
        "loss_sites": loss,
        "operations": dict(sorted(operations.items())),
        "noise": dict(sorted(noise.items())),
        "ticks": ticks,
        "depth": depth,
    }
