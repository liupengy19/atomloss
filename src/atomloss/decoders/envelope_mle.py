"""Envelope-MLE: a joint MILP over Pauli errors and loss patterns.

Precomputation (``prepare``, once per problem, in the parent process):

- the loss-free Pauli DEM (``LossProblem.loss_free_dem``, in DEM order) with weights
  ``ln((1 - p) / p)`` in float64;
- the envelope rows of every candidate loss event (``EventRows``; ``Envelope.PAULI`` from one
  tagged DEM, ``Envelope.REMOVE_GATES`` per event over ``map_fn`` and through the ``PrepCache``)
  and from them the loss patterns of every measurement (``MeasurementPatterns``: distinct XOR
  combinations of an event's rows, weights ``-ln(P / sum P)``, the empty pattern included);
- the naive-matching fallback (``observable_fallback``: the problem's own ``NaiveFallback``, or
  for a named observable such as transversal ``Z_1`` that of the observable's detectors).

Per shot (``EnvelopeMLESession.build``), the parity MILP of ``atomloss.decoders.gurobi`` with
x = the Pauli DEM mechanisms and one one-hot group of y = the patterns of every heralded
measurement that has a candidate loss event::

    minimize  c.x + w.y   s.t.  H x + A y - 2 k = syndrome,   sum_{y in group m} y = 1
    prediction = (o_x.x + o_y.y) mod 2

Shot loop and statuses: ``MilpSession`` (engine hard timeouts and ``TIMEOUT_NO_INCUMBENT`` /
``HARD_TIMEOUT`` -> naive-matching prediction; trivial shots -> 0 without a solve; ``on_shot``
before every solve; a heralded measurement without a candidate loss event gets no group, the shot
is still solved and recorded as ``FLAG_NO_CANDIDATE``).

An infeasible MILP raises ``MilpInfeasibleError``. Heralded measurements always admit their empty
pattern, so that needs a syndrome outside the span of the Pauli DEM and the heralded patterns: in
practice an unheralded lost measurement (herald flip) in a circuit without Pauli noise (the
campaign specs give "pure loss" points Pauli rates of 1e-8 instead of 0, which keeps every shot
feasible).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from atomloss.config.enums import Envelope
from atomloss.decoders.gurobi import MilpSession, ParityMilp, SolverParams
from atomloss.decoders.naive_matching import observable_fallback
from atomloss.decoders.patterns import MAX_SUBSETS, MeasurementPatterns

if TYPE_CHECKING:
    from atomloss.config.decoders import EnvelopeMLEConfig
    from atomloss.decoders.base import Fallback, MapFn, ProblemView, ShotInputs
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem

__all__ = ["EnvelopeMLESession", "PreparedEnvelopeMLE", "prepare"]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEnvelopeMLE:
    """Picklable prepared state of Envelope-MLE (see the module docstring)."""

    view: ProblemView
    envelope: Envelope
    pauli_columns: sp.csc_array  # int8 [D, E]: detectors of each loss-free Pauli mechanism
    pauli_obs: np.ndarray  # bool [E]: mechanism flips the observable
    pauli_weights: np.ndarray  # float64 [E]: ln((1 - p) / p)
    patterns: MeasurementPatterns
    params: SolverParams
    fallback: Fallback  # naive matching (observable_fallback)

    def __post_init__(self) -> None:
        e = self.pauli_columns.shape[1]
        if self.pauli_obs.shape != (e,) or self.pauli_weights.shape != (e,):
            raise ValueError(f"pauli_obs and pauli_weights must have shape ({e},)")
        if self.pauli_columns.shape[0] != self.view.num_detectors:
            raise ValueError("the Pauli DEM and the problem have different detector counts")
        if self.patterns.num_measurements != self.view.num_measurements:
            raise ValueError("the patterns and the problem have different measurement counts")
        if not np.array_equal(self.patterns.counts() > 0, self.view.has_candidate):
            raise ValueError("measurements with patterns differ from those with candidate events")

    @property
    def kind(self) -> Literal["milp"]:
        return "milp"

    def open(self) -> EnvelopeMLESession:
        return EnvelopeMLESession(self)


class EnvelopeMLESession(MilpSession):
    """``DecoderSession`` of Envelope-MLE (one per worker process; holds its Gurobi Env)."""

    def __init__(self, prepared: PreparedEnvelopeMLE) -> None:
        super().__init__(prepared.view, prepared.params, prepared.fallback)
        self.prepared = prepared

    def build(self, inputs: ShotInputs, k: int) -> ParityMilp:
        prep = self.prepared
        syndrome = inputs.det[k]
        heralded = inputs.heralds(k, candidates_only=True)
        if not len(heralded):
            return ParityMilp(syndrome, prep.pauli_columns, prep.pauli_weights, prep.pauli_obs)
        block = prep.patterns.block(heralded)
        return ParityMilp(
            syndrome,
            prep.pauli_columns,
            prep.pauli_weights,
            prep.pauli_obs,
            block.a_y,
            block.w,
            block.o_y,
            block.group_ptr,
        )


def prepare(
    problem: LossProblem,
    cfg: EnvelopeMLEConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
    max_subsets: int = MAX_SUBSETS,
) -> PreparedEnvelopeMLE:
    """Envelope-MLE for ``problem``.

    ``map_fn`` / ``cache`` parallelise and store the remove-gates rows; ``max_subsets`` bounds the
    pattern enumeration (``PatternLimitError`` beyond it, see ``atomloss.decoders.patterns``).
    """
    patterns = MeasurementPatterns.build(
        problem, cfg.envelope, map_fn=map_fn, cache=cache, max_subsets=max_subsets
    )
    pauli = problem.loss_free_dem()
    return PreparedEnvelopeMLE(
        view=problem.view,
        envelope=cfg.envelope,
        pauli_columns=sp.csc_array(pauli.H, dtype=np.int8),
        pauli_obs=pauli.obs,
        pauli_weights=pauli.weights(),
        patterns=patterns,
        params=SolverParams.from_config(cfg),
        fallback=observable_fallback(problem),
    )
