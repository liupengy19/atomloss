"""Observable backpropagation and the detector/observable tag strings.

Each logical observable is seeded by the last ``MeasureOp`` (one per measured patch, in order) and
propagated backwards through the logical program. A detector of a syndrome-extraction round is
tagged with every observable whose support at that round includes the patch in the detector's
basis, e.g. ``"Z_0,Z_1"``; without any, it falls back to the patch id, ``"X_{patch}"`` /
``"Z_{patch}"``. Final-measurement detectors are tagged ``"{basis}_{patch}"`` and
observables ``"{basis}_{patch}"``. Decoders filter on these strings.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from atomloss.circuits.logical import (
    CnotOp,
    InitOp,
    LogicalOp,
    MeasureOp,
    RoundOp,
    SwapPatchesOp,
)
from atomloss.config.enums import Basis

LOSS_TAG = "loss"
LOSS_RESOLVING_READOUT_TAG = "LOSS_RESOLVING_READOUT"
SHUTTLING_SWAP_TAG = "SHUTTLING_SWAP"
REFILL_TAG = "REFILL"


@dataclass(frozen=True, slots=True)
class ObsFrame:
    """Support of one logical observable: X part on patches ``x``, Z part on patches ``z``."""

    x: frozenset[int] = frozenset()
    z: frozenset[int] = frozenset()

    def before_cnot(self, control: int, target: int) -> ObsFrame:
        """Frame just before CNOT(control, target): X_c -> X_c X_t, Z_t -> Z_c Z_t."""
        x = self.x ^ {target} if control in self.x else self.x
        z = self.z ^ {control} if target in self.z else self.z
        return ObsFrame(x, z)

    def before_swap(self, a: int, b: int) -> ObsFrame:
        """Frame just before exchanging the states of patches a and b."""
        swap = {a: b, b: a}
        return ObsFrame(
            frozenset(swap.get(p, p) for p in self.x), frozenset(swap.get(p, p) for p in self.z)
        )


type Frames = tuple[ObsFrame, ...]


def _seed(ops: Sequence[LogicalOp]) -> tuple[int, Frames] | None:
    for i in range(len(ops) - 1, -1, -1):
        op = ops[i]
        if isinstance(op, MeasureOp):
            frames = tuple(
                ObsFrame(x=frozenset({p})) if b is Basis.X else ObsFrame(z=frozenset({p}))
                for p, b in zip(op.patches, op.bases, strict=True)
            )
            return i, frames
    return None


def _step_back(frames: Frames, op: LogicalOp) -> Frames:
    match op:
        case CnotOp(control=c, target=t):
            return tuple(f.before_cnot(c, t) for f in frames)
        case SwapPatchesOp(a=a, b=b):
            return tuple(f.before_swap(a, b) for f in frames)
        case _:
            return frames


def backpropagate(ops: Sequence[LogicalOp]) -> dict[int, Frames]:
    """Observable frames at every ``RoundOp`` / ``InitOp`` index (as they hold during that op)."""
    seeded = _seed(ops)
    if seeded is None:
        return {}
    last, frames = seeded
    out: dict[int, Frames] = {}
    for i in range(last - 1, -1, -1):
        op = ops[i]
        if isinstance(op, RoundOp | InitOp):
            out[i] = frames
        frames = _step_back(frames, op)
    return out


def initial_frames(ops: Sequence[LogicalOp]) -> Frames:
    """Observable frames at the very beginning of the program."""
    seeded = _seed(ops)
    if seeded is None:
        return ()
    last, frames = seeded
    for i in range(last - 1, -1, -1):
        frames = _step_back(frames, ops[i])
    return frames


def round_detector_tag(frames: Frames | None, patch: int, basis: Basis) -> str:
    """Tag of the ``basis`` detectors of ``patch`` in a syndrome-extraction round."""
    if frames is not None:
        members = [k for k, f in enumerate(frames) if patch in (f.x if basis is Basis.X else f.z)]
        if members:
            return ",".join(f"{basis.value}_{k}" for k in members)
    return f"{basis.value}_{patch}"


def patch_tag(patch: int, basis: Basis) -> str:
    """Tag of final-measurement detectors and of the observable of ``patch``."""
    return f"{basis.value}_{patch}"
