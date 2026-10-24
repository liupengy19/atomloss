"""atomloss.loss.frames: numba Pauli-frame loss samplers (opt-in; imports numba).

- ``MaskedFrameSampler``: bit-parallel masked Pauli frames over all shots of a tile, every gate
  masked per shot by the shot's loss pattern.
- ``PortSampler``: precomputed ideal-circuit responses of every random source, plus sparse
  per-shot corrections for the dropped gates (cost per shot scales with the dropped gates).

Both take the arguments of ``LossSampler`` and return the same ``ShotBatch`` layout. They equal
``circuit_from_loss_events`` + stim in distribution, with their own RNG: equal in distribution to
``LossSampler`` for a given seed, not bit-identical. ``validation`` checks the port model and the
masked-frame rules exactly; the sampling kernels are checked on small exact circuits and
statistically by the tests. The engine uses ``LossSampler``; these serve
``tools/bench_sampler.py`` and the tests. Importing ``atomloss.loss`` does not import this
package. Every numba kernel cached on disk lives in ``kernels`` (see its note on the disk cache).
"""

from __future__ import annotations

from atomloss.loss.frames.base import FrameSampler, PackedShots
from atomloss.loss.frames.compile import FrameProgram, compile_program
from atomloss.loss.frames.masked import MaskedFrameSampler
from atomloss.loss.frames.ports import PortModel, PortSampler
from atomloss.loss.frames.validation import DemComparison, bitexact_check, dem_equivalence_check

__all__ = [
    "DemComparison",
    "FrameProgram",
    "FrameSampler",
    "MaskedFrameSampler",
    "PackedShots",
    "PortModel",
    "PortSampler",
    "bitexact_check",
    "compile_program",
    "dem_equivalence_check",
]
