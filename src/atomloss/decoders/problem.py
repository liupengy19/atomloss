"""LossProblem: one decoder's view of a circuit bundle (its detector / observable filter).

``LossProblem.build(bundle, detectors, observable)`` filters the bundle circuit (DETECTORs whose
tags miss ``detectors`` and OBSERVABLE_INCLUDEs not tagged ``observable`` are dropped) and analyses
the result with ``LossModel``. Facts relied on by every decoder (checked here and in the tests):

- detector ``i`` of the filtered circuit is batch detector ``det_columns[i]`` (same predicate,
  same order), so a decoder reads ``batch.det[det_columns]``;
- measurement ids and loss ids are those of the unfiltered circuit (filtering only removes
  annotations), so batch heralds index ``model.measurement_to_loss`` directly;
- observable indices are not renumbered: the filtered circuit may declare unused observables
  (e.g. ``L0`` when only ``L1`` is kept), and decoders predict observable ``obs_index``.

Several decoders with the same filter share one problem; derived products that are cheap but not
free (loss-free DEMs, envelope rows, coordinates) are memoised on it (``memo``). Pickling rebuilds
the problem from the bundle (``CircuitBundle`` pickles exactly; stim circuits would not).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import stim

from atomloss.decoders.base import ProblemView
from atomloss.loss.model import LossModel

if TYPE_CHECKING:
    from atomloss.circuits.bundle import CircuitBundle
    from atomloss.decoders.dem import SparseDEM

__all__ = ["LossProblem"]

T = TypeVar("T")


@dataclass(frozen=True, slots=True, eq=False)
class LossProblem:
    bundle: CircuitBundle
    circuit: stim.Circuit  # bundle.filtered(detectors, observable), with loss instructions
    model: LossModel  # LossModel.from_circuit(circuit)
    det_columns: np.ndarray  # int64 [D]: batch detector rows used by this problem
    obs_index: int  # batch observable row this problem's decoders predict
    detectors: tuple[str, ...]  # detector tag filter (sorted; () = all)
    observable: str  # observable tag filter ("" = the circuit's only observable)
    _memo: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def build(cls, bundle: CircuitBundle, detectors: Sequence[str], observable: str) -> LossProblem:
        det_columns = bundle.detector_columns(detectors)  # TypeError for a bare string
        if not len(det_columns):
            raise ValueError(f"detector filter {list(detectors)} selects no detector")
        obs_index = bundle.observable_index(observable)
        circuit = bundle.filtered(detectors, observable)
        if circuit.num_detectors != len(det_columns):
            raise AssertionError("filtered detectors differ from bundle.detector_columns")
        if circuit.num_measurements != bundle.circuit.num_measurements:
            raise AssertionError("filtering changed the measurement count")
        if circuit.num_observables <= obs_index:
            raise AssertionError(f"observable {obs_index} missing from the filtered circuit")
        return cls(
            bundle=bundle,
            circuit=circuit,
            model=LossModel.from_circuit(circuit),
            det_columns=det_columns,
            obs_index=obs_index,
            detectors=tuple(sorted(set(detectors))),
            observable=observable,
        )

    def __reduce__(self) -> tuple[object, ...]:
        return (LossProblem.build, (self.bundle, self.detectors, self.observable))

    @property
    def num_detectors(self) -> int:
        return len(self.det_columns)

    @property
    def num_measurements(self) -> int:
        return self.model.num_measurements

    @property
    def num_loss(self) -> int:
        return self.model.num_loss

    @property
    def circuit_without_loss(self) -> stim.Circuit:
        """Noisy loss-free circuit (``I_ERROR[loss]`` and ``R[REFILL]`` removed)."""
        return self.model.circuit_without_loss

    @property
    def pauli_free_circuit(self) -> stim.Circuit:
        """Loss circuit without Pauli noise (keeps loss and refill instructions)."""
        return self.model.pauli_free_circuit

    def memo(self, key: str, factory: Callable[[], T]) -> T:
        """``factory()`` computed once per problem and key."""
        if key not in self._memo:
            self._memo[key] = factory()
        return self._memo[key]

    @property
    def view(self) -> ProblemView:
        """The picklable part decoders need at decode time."""
        return self.memo(
            "view",
            lambda: ProblemView(
                det_columns=self.det_columns,
                obs_index=self.obs_index,
                num_batch_detectors=self.bundle.num_detectors,
                num_measurements=self.num_measurements,
                has_candidate=self.model.measurement_to_loss.lengths() > 0,
            ),
        )

    def detector_coords(self) -> np.ndarray:
        """float64 [D, k] coordinates of the problem's detectors, zero-padded to the longest."""

        def build() -> np.ndarray:
            raw = self.circuit.get_detector_coordinates()
            width = max((len(c) for c in raw.values()), default=0)
            out = np.zeros((self.num_detectors, width), dtype=np.float64)
            for i, c in raw.items():
                out[i, : len(c)] = c
            return out

        return self.memo("detector_coords", build)

    def loss_free_dem(self) -> SparseDEM:
        """Pauli DEM of the loss-free circuit for MILP decoders: ``gauge_tolerant_dem``
        (observable as a detector, gauge detectors allowed, approximate disjoint errors, no
        decomposition), one column per DEM error in DEM order."""

        def build() -> SparseDEM:
            from atomloss.decoders.dem import SparseDEM
            from atomloss.loss.regen import gauge_tolerant_dem

            dem = gauge_tolerant_dem(self.circuit_without_loss)
            return SparseDEM.from_stim(dem, self.obs_index, num_detectors=self.num_detectors)

        return self.memo("loss_free_dem", build)

    def matching_dem(self) -> stim.DetectorErrorModel:
        """Decomposed DEM of the loss-free circuit (stim ``decompose_errors=True``), the input of
        the reweighted-matching base graph and of naive matching."""
        return self.memo(
            "matching_dem",
            lambda: self.circuit_without_loss.detector_error_model(decompose_errors=True),
        )
