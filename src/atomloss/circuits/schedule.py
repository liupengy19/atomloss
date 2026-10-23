"""Physical schedule: logical program -> flat list of physical operations.

The operation sequence determines the stim instruction order, the loss-event numbering and stim's
instruction fusion. One data-driven round template serves all variants (see ``variants.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from atomloss.circuits.layout import Offset, Role, Sel
from atomloss.circuits.logical import (
    CnotOp,
    InitOp,
    LogicalOp,
    MeasureOp,
    Patches,
    RoundOp,
    SwapPatchesOp,
)
from atomloss.circuits.tags import Frames, patch_tag, round_detector_tag
from atomloss.circuits.variants import VariantSpec
from atomloss.config.enums import Basis


@dataclass(frozen=True, slots=True)
class Reset:
    basis: Basis
    sels: tuple[Sel, ...]
    patches: Patches


@dataclass(frozen=True, slots=True)
class Measure:
    basis: Basis
    sels: tuple[Sel, ...]
    patches: Patches


@dataclass(frozen=True, slots=True)
class Cnot:
    """One CNOT layer between ancillas ``anc`` and their data partners at ``offset``."""

    anc: Sel
    offset: Offset
    data_control: bool
    patches: Patches
    tracked: bool = True  # occupies an interaction layer (idle-noise accounting)

    def reversed(self) -> Cnot:
        """The same pairs with control and target exchanged."""
        return replace(self, data_control=not self.data_control)

    def untracked(self) -> Cnot:
        """A copy that takes no gate time (ideal feed-forward correction)."""
        return replace(self, tracked=False)


@dataclass(frozen=True, slots=True)
class Shuttle:
    """Noiseless shuttling swap of ancillas ``anc`` with their data partners at ``offset``."""

    anc: Sel
    offset: Offset
    patches: Patches


@dataclass(frozen=True, slots=True)
class Tick:
    """End of a time step: idle noise on untouched data of active patches, then ``TICK``."""


@dataclass(frozen=True, slots=True)
class IdealBegin:
    pass


@dataclass(frozen=True, slots=True)
class IdealEnd:
    pass


@dataclass(frozen=True, slots=True)
class ShiftRecords:
    """Move the current measurement record of the qubits to "previous" (no stim output)."""

    sels: tuple[Sel, ...]
    patches: Patches


@dataclass(frozen=True, slots=True)
class Detectors:
    """Round detectors: per patch, Z then X checks, comparing with the previous round.

    The detector of a check on ``patches[i]`` XORs its current record with the previous records of
    the same check on every patch in ``x_sources[i]`` / ``z_sources[i]``.
    """

    patches: Patches
    x_sources: tuple[Patches, ...]
    z_sources: tuple[Patches, ...]
    x_tags: tuple[str, ...]
    z_tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TransversalCnot:
    control: int
    target: int
    ideal: bool


@dataclass(frozen=True, slots=True)
class TransversalShuttle:
    a: int
    b: int


@dataclass(frozen=True, slots=True)
class MeasureData:
    """Transversal data readout, final detectors and (optionally) the logical observables."""

    patches: Patches
    bases: tuple[Basis, ...]
    x_from: tuple[Patches, ...]
    z_from: tuple[Patches, ...]
    compare_prev: bool
    include_observable: bool
    tags: tuple[str, ...]


type PhysOp = (
    Reset
    | Measure
    | Cnot
    | Shuttle
    | Tick
    | IdealBegin
    | IdealEnd
    | ShiftRecords
    | Detectors
    | TransversalCnot
    | TransversalShuttle
    | MeasureData
)

TICK = Tick()
IDEAL_BEGIN = IdealBegin()
IDEAL_END = IdealEnd()
_DATA = (Sel(Role.DATA),)
_Z = Sel(Role.Z)
_X = Sel(Role.X)


def _init(op: InitOp) -> list[PhysOp]:
    """Reset data in the init basis and measure only the checks of the other type."""
    ps = op.patches
    out: list[PhysOp] = [IDEAL_BEGIN] if op.noiseless else []
    if op.basis is Basis.Z:
        out += [Reset(Basis.Z, _DATA, ps), Reset(Basis.X, (_X,), ps), TICK]
        for o in op.x_order.offsets:
            out += [Cnot(_X, o, False, ps), TICK]
        out.append(Measure(Basis.X, (_X,), ps))
    else:
        out += [Reset(Basis.X, _DATA, ps), Reset(Basis.Z, (_Z,), ps), TICK]
        for o in op.z_order.offsets:
            out += [Cnot(_Z, o, True, ps), TICK]
        out.append(Measure(Basis.Z, (_Z,), ps))
    out += [ShiftRecords((_Z, _X), ps), TICK]
    if op.noiseless:
        out.append(IDEAL_END)
    return out


def _shuttle(c: Cnot) -> Shuttle:
    return Shuttle(c.anc, c.offset, c.patches)


def _round(vs: VariantSpec, op: RoundOp, detectors: Detectors) -> list[PhysOp]:
    ps = op.patches
    xs = [Cnot(_X, o, False, ps) for o in op.x_order.offsets]
    zs = [Cnot(_Z, o, True, ps) for o in op.z_order.offsets]
    # METEOR boundary teleportation in the swap layer: R ancillas pair the data qubits that no
    # ordinary ancilla touches there. X-type ones (reset in X, CX controls) read the old data atom
    # out in Z after the swap, Z-type ones (reset in Z, CX targets) in X.
    r_off = vs.r_offset(op.x_order, op.z_order)
    bx: list[Cnot] = []
    bz: list[Cnot] = []
    if r_off is not None:
        bx = [Cnot(Sel(Role.RX, r_off), r_off, False, ps)]
        bz = [Cnot(Sel(Role.RZ, r_off), r_off, True, ps)]
    rb = bx + bz
    out: list[PhysOp] = [IDEAL_BEGIN] if op.noiseless else []
    out += [
        Reset(Basis.Z, (_Z, *(c.anc for c in bz)), ps),
        Reset(Basis.X, (_X, *(c.anc for c in bx)), ps),
        TICK,
    ]
    match vs.swap_layer:
        case None:
            for cx, cz in zip(xs, zs, strict=True):
                out += [cx, cz, TICK]
            out += [Measure(Basis.Z, (_Z,), ps), Measure(Basis.X, (_X,), ps), TICK]
        case 0:
            # Layer 0, then swap each ancilla with its (swap-symmetric) layer-0 partner.
            out += [xs[0], zs[0], *rb, TICK]
            out += [_shuttle(c) for c in (xs[0], zs[0], *rb)]
            if rb:
                # Boundary readout; the feed-forward correction is an ideal CX that shares
                # layer 1's time step.
                out += [
                    Measure(Basis.Z, tuple(c.anc for c in bx), ps),
                    Measure(Basis.X, tuple(c.anc for c in bz), ps),
                ]
                out += [IDEAL_BEGIN, *(c.untracked() for c in bz + bx), IDEAL_END]
            for k in range(1, 4):
                out += [xs[k], zs[k], TICK]
            out += [Measure(Basis.Z, (_Z,), ps), Measure(Basis.X, (_X,), ps), TICK]
        case 3:
            # Layer 3 is reversed and followed by a swap, so the old data atom is read out; an
            # ideal repeat of the final CXs applies the Pauli-frame correction in the same step.
            for k in range(3):
                out += [xs[k], zs[k], TICK]
            final = [xs[3].reversed(), zs[3].reversed(), *rb]
            out += final
            out += [_shuttle(c) for c in (xs[3], zs[3], *rb)]
            out += [
                Measure(Basis.Z, (_Z, *(c.anc for c in bx)), ps),
                Measure(Basis.X, (_X, *(c.anc for c in bz)), ps),
            ]
            out += [IDEAL_BEGIN, *(c.untracked() for c in final), IDEAL_END, TICK]
        case _:
            raise AssertionError(vs.swap_layer)
    out.append(detectors)
    if op.noiseless:
        out.append(IDEAL_END)
    return out


def _sources(rep: dict[int, frozenset[int]], p: int) -> Patches:
    """Record sources of patch p's check: itself first, then ascending."""
    s = rep[p]
    return ((p,) if p in s else ()) + tuple(sorted(s - {p}))


def _detectors(
    patches: Patches, history: Sequence[tuple[int, int]], frames: Frames | None
) -> Detectors:
    """Detectors of a round after the transversal CNOTs in ``history`` (applied in order).

    ``rep_x[p]`` is the set of patches whose previous-round X checks multiply to the X check of
    ``p`` now (CNOT(c, t): X_c' = X_c X_t), and likewise ``rep_z`` (Z_t' = Z_c Z_t).
    """
    rep_x = {p: frozenset({p}) for p in patches}
    rep_z = dict(rep_x)
    for c, t in history:
        if c not in rep_x or t not in rep_x:
            raise ValueError(f"CNOT({c}, {t}) touches a patch outside the round {patches}")
        rep_x[c] = rep_x[c] ^ rep_x[t]
        rep_z[t] = rep_z[t] ^ rep_z[c]
    return Detectors(
        patches=patches,
        x_sources=tuple(_sources(rep_x, p) for p in patches),
        z_sources=tuple(_sources(rep_z, p) for p in patches),
        x_tags=tuple(round_detector_tag(frames, p, Basis.X) for p in patches),
        z_tags=tuple(round_detector_tag(frames, p, Basis.Z) for p in patches),
    )


def physical_schedule(
    logical: Sequence[LogicalOp], vs: VariantSpec, frames: dict[int, Frames]
) -> list[PhysOp]:
    """Expand a logical program into physical operations (frames from ``tags.backpropagate``)."""
    out: list[PhysOp] = []
    history: list[tuple[int, int]] = []  # transversal CNOTs since the last round detectors
    for i, op in enumerate(logical):
        match op:
            case InitOp():
                out += _init(op)
            case RoundOp():
                out += _round(vs, op, _detectors(op.patches, history, frames.get(i)))
                history.clear()
            case CnotOp(control=c, target=t, ideal=ideal):
                out += [TransversalCnot(c, t, ideal), TICK]
                history.append((c, t))
            case SwapPatchesOp(a=a, b=b):
                out += [TransversalShuttle(a, b), TICK]
            case MeasureOp():
                n = len(op.patches)
                out.append(
                    MeasureData(
                        patches=op.patches,
                        bases=op.bases,
                        x_from=op.x_from or ((),) * n,
                        z_from=op.z_from or ((),) * n,
                        compare_prev=op.compare_prev,
                        include_observable=op.include_observable,
                        tags=tuple(
                            patch_tag(p, b) for p, b in zip(op.patches, op.bases, strict=True)
                        ),
                    )
                )
    return out
