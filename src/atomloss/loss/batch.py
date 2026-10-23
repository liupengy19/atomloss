"""ShotBatch: the sampler's output, consumed by every decoder.

All bit arrays are packed along the shot axis with little-endian bit order, i.e. shot ``s`` is bit
``s % 8`` of byte ``s // 8`` (``np.packbits(..., bitorder="little")``), so a row is one detector,
observable or measurement across all shots.

Shot layout is replica-major: shot ``s = j * n_patterns + i`` is replica ``j`` (of ``m``) of loss
pattern ``i``. The ``m`` replicas of a pattern share its loss events but have independent Pauli
noise and herald flips.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ShotBatch:
    det: np.ndarray  # uint8 [D, ceil(S/8)]
    obs: np.ndarray  # uint8 [O, ceil(S/8)]
    herald: np.ndarray  # uint8 [M, ceil(S/8)]: measurement k flagged as lost (after herald flips)
    n_patterns: int
    m: int
    # Optional true loss events: uint8 [L, ceil(n_patterns/8)].
    loss_patterns: np.ndarray | None = None

    @property
    def num_shots(self) -> int:
        return self.n_patterns * self.m

    @property
    def num_detectors(self) -> int:
        return int(self.det.shape[0])

    @property
    def num_observables(self) -> int:
        return int(self.obs.shape[0])

    @property
    def num_measurements(self) -> int:
        return int(self.herald.shape[0])

    def _unpack(self, rows: np.ndarray) -> np.ndarray:
        bits = np.unpackbits(rows, axis=1, count=self.num_shots, bitorder="little")
        return np.ascontiguousarray(bits.T.astype(np.bool_))

    def det_bool(self, columns: np.ndarray | None = None) -> np.ndarray:
        """bool [S, D'] detection events, optionally restricted to detector ``columns``."""
        rows = self.det if columns is None else self.det[columns]
        return self._unpack(rows)

    def obs_bool(self) -> np.ndarray:
        """bool [S, O] observable flips."""
        return self._unpack(self.obs)

    def herald_bool(self) -> np.ndarray:
        """bool [S, M] heralded-lost measurements."""
        return self._unpack(self.herald)

    def herald_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """(indptr int64 [S+1], indices int32) of heralded measurements per shot, sorted per shot."""
        shots, meas = np.nonzero(self.herald_bool())
        indptr = np.zeros(self.num_shots + 1, dtype=np.int64)
        np.add.at(indptr, shots + 1, 1)
        np.cumsum(indptr, out=indptr)
        return indptr, meas.astype(np.int32)

    def pattern_index(self) -> np.ndarray:
        """int64 [S] loss-pattern index of each shot."""
        return np.tile(np.arange(self.n_patterns, dtype=np.int64), self.m)

    def errors_per_pattern(self, failed: np.ndarray) -> np.ndarray:
        """Sum a bool [S] failure mask over the m replicas of each pattern: int64 [n_patterns]."""
        return failed.reshape(self.m, self.n_patterns).sum(axis=0, dtype=np.int64)

    @staticmethod
    def concatenate(batches: list[ShotBatch]) -> ShotBatch:
        """Concatenate batches with m == 1 (the replica layout only survives for m == 1)."""
        if any(b.m != 1 for b in batches):
            raise ValueError("concatenate requires m == 1")

        def cat(rows: list[np.ndarray], counts: list[int]) -> np.ndarray:
            bits = [
                np.unpackbits(r, axis=1, count=c, bitorder="little")
                for r, c in zip(rows, counts, strict=True)
            ]
            return np.packbits(np.concatenate(bits, axis=1), axis=1, bitorder="little")

        counts = [b.num_shots for b in batches]
        return ShotBatch(
            det=cat([b.det for b in batches], counts),
            obs=cat([b.obs for b in batches], counts),
            herald=cat([b.herald for b in batches], counts),
            n_patterns=sum(counts),
            m=1,
        )
