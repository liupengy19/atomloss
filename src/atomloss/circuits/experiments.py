"""Logical experiments: pure functions ``(spec, d, rounds) -> tuple[LogicalOp, ...]``.

Each experiment is registered in ``EXPERIMENTS`` with its per-patch init bases (which fix the
number of patches), its default round count and its planner. The last ``MeasureOp`` defines the
logical observables (one per measured patch, in order); MEMORY and TRANSVERSAL_CNOT measure every
patch in its init basis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atomloss.circuits.logical import (
    CnotOp,
    InitOp,
    LogicalOp,
    MeasureOp,
    Patches,
    RoundOp,
    SwapPatchesOp,
)
from atomloss.circuits.orders import round_orders
from atomloss.circuits.spec import CircuitSpec
from atomloss.circuits.tags import initial_frames
from atomloss.config.enums import Basis, Experiment


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    experiment: Experiment
    bases: Callable[[CircuitSpec], tuple[Basis, ...]]  # per-patch init basis (len = num patches)
    rounds: Callable[[CircuitSpec, int], int]  # default number of rounds (or cycles) at distance d
    plan: Callable[[CircuitSpec, int, int], tuple[LogicalOp, ...]]  # (spec, d, rounds)


def _init_ops(spec: CircuitSpec, bases: tuple[Basis, ...]) -> list[LogicalOp]:
    """One InitOp per basis group, groups in first-occurrence order."""
    groups: dict[Basis, list[int]] = {}
    for p, b in enumerate(bases):
        groups.setdefault(b, []).append(p)
    x0, z0 = round_orders(spec.x_order, spec.z_order, 0)
    return [InitOp(tuple(ps), b, x0, z0, spec.noiseless_init) for b, ps in groups.items()]


def _round_op(spec: CircuitSpec, patches: Patches, r: int, last: bool) -> RoundOp:
    x, z = round_orders(spec.x_order, spec.z_order, r)
    return RoundOp(patches, x, z, noiseless=spec.noiseless_final_round and last)


def _memory_bases(spec: CircuitSpec) -> tuple[Basis, ...]:
    if not spec.bases:
        raise ValueError("MEMORY needs at least one basis")
    return tuple(spec.bases)


def _plan_memory(spec: CircuitSpec, d: int, rounds: int) -> tuple[LogicalOp, ...]:
    bases = _memory_bases(spec)
    patches = tuple(range(len(bases)))
    ops = _init_ops(spec, bases)
    ops += [_round_op(spec, patches, r, r == rounds - 1) for r in range(rounds)]
    ops.append(MeasureOp(patches, bases))  # each patch is measured in its init basis
    return _checked(tuple(ops), bases)


def _cnot_bases(spec: CircuitSpec) -> tuple[Basis, ...]:
    bases = tuple(spec.bases)
    if len(bases) == 1:
        bases *= 2
    if len(bases) < 2:
        raise ValueError("TRANSVERSAL_CNOT needs at least two patches")
    return bases


def _plan_cnot(spec: CircuitSpec, d: int, rounds: int) -> tuple[LogicalOp, ...]:
    bases = _cnot_bases(spec)
    n = len(bases)
    if not spec.cnot_pairs:
        raise ValueError("TRANSVERSAL_CNOT needs at least one cnot pair")
    for c, t in spec.cnot_pairs:
        if not (0 <= c < n and 0 <= t < n) or c == t:
            raise ValueError(f"invalid cnot pair ({c}, {t}) for {n} patches")
    patches = tuple(range(n))
    ops = _init_ops(spec, bases)
    for r in range(rounds):
        ops.append(_round_op(spec, patches, r, r == rounds - 1))
        if r != rounds - 1:
            ops += [CnotOp(c, t) for c, t in spec.cnot_pairs]
    ops.append(MeasureOp(patches, bases))
    return _checked(tuple(ops), bases)


def _checked(ops: tuple[LogicalOp, ...], bases: tuple[Basis, ...]) -> tuple[LogicalOp, ...]:
    """Reject experiments whose observables are not fixed by the initial states."""
    for k, frame in enumerate(initial_frames(ops)):
        bad = {p for p in frame.x if bases[p] is not Basis.X} | {
            p for p in frame.z if bases[p] is not Basis.Z
        }
        if bad:
            raise ValueError(
                f"observable {k} is not deterministic for bases "
                f"{[b.value for b in bases]}: it acts on patches {sorted(bad)} in the wrong basis"
            )
    return ops


_TELEPORT_BASES = (Basis.Z, Basis.X, Basis.Z)


def _teleport_bases(spec: CircuitSpec) -> tuple[Basis, ...]:
    if tuple(spec.bases) not in ((Basis.Z,), _TELEPORT_BASES):
        raise ValueError("TELEPORTATION uses fixed bases (Z, X, Z); bases must be [Z] or [Z, X, Z]")
    return _TELEPORT_BASES


def _plan_teleportation(spec: CircuitSpec, d: int, rounds: int) -> tuple[LogicalOp, ...]:
    """``rounds`` cycles of one-bit teleportation 0 -> 1 -> 2, then a shuttle back to patch 0.

    There are no syndrome-extraction rounds (so ``noiseless_final_round`` and
    ``rounds_per_distance`` do not apply): each cycle re-initializes patches 1 (X) and 2 (Z),
    teleports with a transversal CNOT and a transversal readout (Z of patch 0, then X of patch 1),
    applies each Pauli-frame correction as an ideal CNOT, and swaps the data atoms of patches 2
    and 0. Readout detectors of later cycles are XORed with those of the previous cycle.
    """
    _teleport_bases(spec)
    x0, z0 = round_orders(spec.x_order, spec.z_order, 0)
    ni = spec.noiseless_init
    ops: list[LogicalOp] = [InitOp((0,), Basis.Z, x0, z0, ni)]
    for r in range(rounds):
        prev = r > 0
        ops += [
            InitOp((1,), Basis.X, x0, z0, ni),
            InitOp((2,), Basis.Z, x0, z0, ni),
            CnotOp(1, 0),
            MeasureOp((0,), (Basis.Z,), False, z_from=((1,),), compare_prev=prev),
            CnotOp(0, 1, ideal=True),
            CnotOp(1, 2),
            MeasureOp((1,), (Basis.X,), False, x_from=((0, 2),), compare_prev=prev),
            CnotOp(2, 1, ideal=True),
            SwapPatchesOp(0, 2),
        ]
    ops.append(MeasureOp((0,), (Basis.Z,), True, compare_prev=True))
    return tuple(ops)


def _rpd_rounds(spec: CircuitSpec, d: int) -> int:
    return spec.rounds_per_distance * d


EXPERIMENTS: dict[Experiment, ExperimentSpec] = {
    Experiment.MEMORY: ExperimentSpec(Experiment.MEMORY, _memory_bases, _rpd_rounds, _plan_memory),
    Experiment.TRANSVERSAL_CNOT: ExperimentSpec(
        Experiment.TRANSVERSAL_CNOT, _cnot_bases, _rpd_rounds, _plan_cnot
    ),
    Experiment.TELEPORTATION: ExperimentSpec(
        Experiment.TELEPORTATION, _teleport_bases, lambda spec, d: d, _plan_teleportation
    ),
}
