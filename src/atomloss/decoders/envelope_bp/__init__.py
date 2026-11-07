"""Envelope-BP: belief propagation with one exactly-one loss factor per heralded measurement, then
minimum-weight matching with the posterior edge weights (BeliefMatching).

**Model.** For a heralded measurement ``m`` the atom was lost at exactly one of its candidate loss
events, or the herald is wrong. Loss events of ``m`` whose envelopes (``EventRows``, ``envelope``)
produce the same rows form a *class*; the prior of class ``c`` is the probability that the atom
was first lost at one of its events, ``sum_{k in c} p_k prod_{j before k} (1 - p_j)`` along the
atom's path, times ``1 - herald_flip``, and the null class (no rows) has
``herald_flip * prod_k (1 - p_k)`` (``null_class``; ``instance``). Given the class, its rows are
independent fair coins and all other rows are absent. Envelope-Matching inserts the rows of every
candidate event as independent edges (an OR relaxation); Envelope-MLE solves the joint MAP
problem with a MILP. Envelope-BP keeps the exact mixture as a factor of a sum-product BP and reads
off posterior marginals.

**Decoder** (``mode = "belief_matching"``, the default):

1. BP over the undecomposed loss-free error model of the decoder's detectors (all of them by
   default, so the X-type detectors contribute the ``Z_ERROR(1/2)`` part of the envelope and the
   Y correlations of the Pauli noise), flooding schedule, ``iterations`` iterations (early stop
   once the hard decision satisfies the syndrome), one mixture factor per heralded measurement
   (``bp``: exact messages; ``merged``: one variable per mechanism, the rows attached to it and
   resolved with the box-plus, which avoids a 4-cycle per row);
2. the posterior ``q`` of every variable is projected onto the graph of the
   ``matching_detectors`` (parallel contributions combined with the independent rule, or added
   as in the original BeliefMatching with ``parallel_merge = "sum"``), edge weight ``-ln q``
   (``edge_weight = "neg_log"``) or ``ln((1 - q) / q)`` (``"llr"``);
3. PyMatching decodes the matching detectors' syndrome (``xz.Projection``), on one graph per
   session whose weights are set in place where PyMatching can (``matcher``).

Ablations: ``exactly_one = false`` (rows as independent priors), ``unflagged_prior`` /
``unflagged_factors`` (losses whose herald is down), ``damping``, ``min_sum``. Accuracy options:
``average_from`` (match on the posteriors averaged over the late iterations; both kernels),
``x_rematch`` (match the other basis first and reweight the Z parts it used, ``rematch``) and
``gate_gap`` (the complementary gap of the matching as soft output, and the Envelope-MLE MILP,
HiGHS, on the shots whose gap is below it; ``gate``). ``kernel = "fast"`` runs BP with ``fastbp``
(the same messages with cheaper arithmetic, and the options ``schedule``, ``factor_rule``,
``min_sum_offset``, ``check_damping``); the readout after BP is the same for both kernels. Other
modes:
``relay`` (memory-BP legs, the converged solution of least exact cost; ``xz``), and on the
matching detectors only (``zgraph``): ``z_belief_matching``, ``icm`` / ``prior_icm`` (class
searches scored by matching), ``prior_marginal`` and ``oracle`` (true classes; the engine then
samples with ``return_patterns=True``, see ``needs_loss_patterns``).

**Shots.** The heralds of a shot are its heralded measurements with a candidate loss event
(``ShotInputs.heralds(candidates_only=True)``; a herald without one has only the null class).
A shot whose syndrome on the decoder's detectors is all zero predicts 0 without decoding: BP then
keeps every marginal positive, so every weight is positive and the matching is empty, and in
``relay`` leg 0 converges at its first iteration to the all-zero decision, which has the least
exact cost. That needs ``gamma0 >= 0``: a negative memory strength can flip a variable whose
heralded rows bring its intrinsic LLR to about 0, so ``relay`` with ``gamma0 < 0`` decodes these
shots. The same holds for an all-zero syndrome on the matching detectors in every mode except
``relay`` and ``belief_matching`` with ``"llr"`` weights (where a posterior above 1/2 gives a
negative weight), so those shots are skipped too. Shots the engine watchdog killed get the Naive
Matching prediction on the matching detectors (``HARD_TIMEOUT``): its graph is the decomposed DEM
of the matching problem, which stim decomposes also where it cannot decompose the DEM of all
detectors (``TRANSVERSAL_CNOT`` at d >= 5); on a memory circuit it is the Z component of the
latter. A syndrome without a perfect matching predicts 0 (``UNMATCHED``). Every other shot is
``OK``; each decoded shot reports ``on_shot``, so the watchdog's task limit applies per shot (a
relay shot can take seconds).

**Preparation** (``prepare``, in the parent process): the instances (``build``, memoised on the
problem, so all Envelope-BP decoders of a point with one detector filter share them), the merged
graph and its projection, the class priors, and a warm-up that compiles the numba kernels before
the workers fork. The prepared decoder holds arrays only; each worker's session builds its
PyMatching graphs.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from atomloss.config.decoders import detector_bases
from atomloss.config.enums import Envelope, EnvelopeBPMode
from atomloss.decoders.base import DecodeResult, ProblemView, Selection, Status, shot_inputs
from atomloss.decoders.envelope_bp import fastbp
from atomloss.decoders.envelope_bp.bp import warm_up
from atomloss.decoders.envelope_bp.build import (
    bp_instance,
    graphlike_instance,
    matching_columns,
    matching_patch,
    matching_problem,
)
from atomloss.decoders.envelope_bp.gate import GapMatcher, MleGate
from atomloss.decoders.envelope_bp.instance import EnvelopeInstance
from atomloss.decoders.envelope_bp.matcher import PairMatcher, warm_up as warm_up_matcher
from atomloss.decoders.envelope_bp.merged import MergedGraph, or_relaxed_prior
from atomloss.decoders.envelope_bp.rematch import XRematch, decode_keys
from atomloss.decoders.envelope_bp.xz import Projection, RelaySession, relay_rng, run_relay
from atomloss.decoders.envelope_bp.zgraph import ZGraph, ZGraphSession
from atomloss.decoders.marginal_matching import BaseGraph
from atomloss.decoders.naive_matching import NaiveFallback, warn_unmatched
from atomloss.decoders.patterns import MAX_SUBSETS, MeasurementPatterns, PatternLimitError

if TYPE_CHECKING:
    from atomloss.config.decoders import EnvelopeBPConfig
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss.batch import ShotBatch

__all__ = ["EnvelopeBPSession", "PreparedEnvelopeBP", "prepare"]

log = logging.getLogger(__name__)

_MERGED = (EnvelopeBPMode.BELIEF_MATCHING, EnvelopeBPMode.Z_BELIEF_MATCHING)  # fast kernel
_BELIEF = (*_MERGED, EnvelopeBPMode.RELAY)
_SEARCH = (EnvelopeBPMode.ICM, EnvelopeBPMode.PRIOR_ICM)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEnvelopeBP:
    """Picklable prepared state of Envelope-BP (see the module docstring)."""

    view: ProblemView
    config: EnvelopeBPConfig
    matching_columns: np.ndarray  # int64 [Dm]: matching detectors among the problem's detectors
    instance: EnvelopeInstance  # what BP / the class search runs on
    cls_lp: np.ndarray  # float64 [C]: class log priors given a herald
    null_lp: np.ndarray  # float64 [M]
    fallback: NaiveFallback  # Naive Matching on the matching detectors (killed shots)
    graph: MergedGraph | None = None  # belief-matching modes
    projection: Projection | None = None  # belief-matching modes
    zgraph: ZGraph | None = None  # class-search, prior-marginal and oracle modes
    cls_lp_u: np.ndarray | None = None  # unflagged_factors: class log priors given no herald
    null_lp_u: np.ndarray | None = None
    row_q: np.ndarray | None = None  # OR relaxation: prior row marginals (inst.meas_rows)
    meas_with_rows: np.ndarray | None = None  # int32: measurements with rows (unflagged_factors)
    gap: GapMatcher | None = None  # gate_gap > 0: complementary-gap BeliefMatching
    gate: MleGate | None = None  # gate_gap > 0: Envelope-MLE (HiGHS) on the small-gap shots
    rematch: XRematch | None = None  # x_rematch: matching of the other basis first

    @property
    def kind(self) -> Literal["matching"]:
        return "matching"

    @property
    def needs_loss_patterns(self) -> bool:
        """The oracle mode reads the true loss patterns of the batch."""
        return self.config.mode is EnvelopeBPMode.ORACLE

    def open(self) -> EnvelopeBPSession:
        return EnvelopeBPSession(self)


class EnvelopeBPSession:
    """``DecoderSession`` of Envelope-BP (one per worker process)."""

    def __init__(self, prepared: PreparedEnvelopeBP) -> None:
        self.prepared = prepared
        cfg = prepared.config
        self.cfg = cfg
        self.mode = cfg.mode
        self.unmatched = 0
        self.zsession: ZGraphSession | None = None
        if prepared.zgraph is not None:
            # the oracle only needs the prediction of its matching: no pattern costs
            oracle = self.mode is EnvelopeBPMode.ORACLE
            self.zsession = ZGraphSession(
                prepared.zgraph,
                objective="class" if oracle else cfg.icm_objective,
                sweeps=cfg.icm_sweeps,
                iterations=cfg.iterations,
                min_sum=cfg.min_sum,
                alpha=cfg.min_sum_alpha,
                edge_weight=cfg.edge_weight,
            )
        self.matcher: PairMatcher | None = None  # the projection's graph (weights set per shot)
        if prepared.projection is not None:
            self.matcher = prepared.projection.matcher(cfg.edge_weight, merge=cfg.parallel_merge)
        self.fast: fastbp.FastBP | None = None
        if cfg.kernel == "fast" and self.mode in _MERGED and prepared.graph is not None:
            self.fast = fastbp.FastBP(
                prepared.graph,
                prepared.instance,
                fastbp.FastOptions.from_config(cfg),
                prepared.cls_lp,
                prepared.null_lp,
                cls_lp_u=prepared.cls_lp_u,
                null_lp_u=prepared.null_lp_u,
            )
        self.relay: RelaySession | None = None
        if self.mode is EnvelopeBPMode.RELAY and prepared.graph is not None:
            self.relay = RelaySession(
                prepared.graph, prepared.instance, prepared.cls_lp, prepared.null_lp
            )
        # whether an all-zero syndrome on the decoder's / the matching detectors always predicts 0
        self.quiet_full = not (self.mode is EnvelopeBPMode.RELAY and cfg.gamma0 < 0)
        self.quiet_matching = not (
            self.mode is EnvelopeBPMode.RELAY
            or (self.mode is EnvelopeBPMode.BELIEF_MATCHING and cfg.edge_weight == "llr")
        )

    def decode(
        self,
        batch: ShotBatch,
        shots: Selection = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        start = time.perf_counter()
        prep = self.prepared
        inputs = shot_inputs(prep.view, batch, shots, hard_timeout=hard_timeout)
        n = len(inputs)
        pred = np.zeros(n, dtype=np.bool_)
        status = np.zeros(n, dtype=np.uint8)
        killed = inputs.hard_timeout
        if killed.any():
            pred[killed] = prep.fallback.predict(inputs.det[killed][:, prep.matching_columns])
            status[killed] = Status.HARD_TIMEOUT
        det = inputs.det.view(np.uint8)
        det_m = np.ascontiguousarray(det[:, prep.matching_columns])
        if self.quiet_full:
            quiet = ~(det_m if self.quiet_matching else det).any(axis=1)
        else:
            quiet = np.zeros(n, dtype=np.bool_)
        todo = np.flatnonzero(~killed & ~quiet)
        oracle = self.mode is EnvelopeBPMode.ORACLE
        if oracle and batch.loss_patterns is None:
            raise ValueError(
                "Envelope-BP mode 'oracle' needs the true loss patterns: sample the batch with "
                "return_patterns=True"
            )
        unmatched = 0
        for k in todo.tolist():
            if on_shot is not None:
                on_shot(k)
            flags = inputs.heralds(k, candidates_only=True)
            lost = _lost_events(batch, int(inputs.shots[k])) if oracle else None
            flip, no_match = self._decode_shot(det[k], det_m[k], flags, lost)
            pred[k] = flip
            if no_match:
                status[k] = Status.UNMATCHED
                unmatched += 1
        if unmatched:
            if not self.unmatched:
                warn_unmatched(unmatched, n)
            self.unmatched += unmatched
        return DecodeResult(pred, status, time.perf_counter() - start)

    def _decode_shot(
        self,
        det: np.ndarray,
        det_m: np.ndarray,
        flags: np.ndarray,
        lost: np.ndarray | None,
    ) -> tuple[bool, bool]:
        """(prediction, unmatched) of one shot: uint8 syndromes of the problem's and of the
        matching detectors, int32 heralded measurements, true loss events (oracle)."""
        prep, cfg, mode = self.prepared, self.cfg, self.mode
        if mode in _BELIEF:
            graph, projection, matcher = prep.graph, prep.projection, self.matcher
            assert graph is not None and projection is not None and matcher is not None
            syndrome = det_m if mode is EnvelopeBPMode.Z_BELIEF_MATCHING else det
            prior = None
            unflagged = None
            if cfg.unflagged_factors:
                assert prep.meas_with_rows is not None
                unflagged = np.setdiff1d(prep.meas_with_rows, flags, assume_unique=True)
            if not cfg.exactly_one:
                assert prep.row_q is not None
                prior = or_relaxed_prior(graph, prep.instance, flags, prep.row_q)
            if self.fast is not None:
                fast = self.fast.run(
                    flags if cfg.exactly_one else flags[:0],
                    syndrome,
                    unflagged=unflagged,
                    prior_llr=prior,
                )
                return self._readout(fast.marg, det, det_m, flags)
            if cfg.exactly_one:
                state = graph.new_state(
                    prep.instance,
                    flags,
                    prep.cls_lp,
                    prep.null_lp,
                    unflagged=unflagged,
                    cls_lp_u=prep.cls_lp_u,
                    null_lp_u=prep.null_lp_u,
                )
            else:
                state = graph.new_state(
                    prep.instance, flags[:0], prep.cls_lp, prep.null_lp, prior_llr=prior
                )
            if mode is EnvelopeBPMode.RELAY:
                assert self.relay is not None
                first, best = run_relay(
                    graph,
                    self.relay,
                    state,
                    syndrome,
                    flags,
                    iterations=cfg.iterations,
                    legs=cfg.relay_legs,
                    leg_iterations=cfg.relay_iterations,
                    gamma0=cfg.gamma0,
                    gamma_min=cfg.gamma_min,
                    gamma_max=cfg.gamma_max,
                    stop_converged=cfg.relay_stop_converged,
                    rng=relay_rng(cfg.relay_seed, det, flags),
                    min_sum=cfg.min_sum,
                    alpha=cfg.min_sum_alpha,
                    damping=cfg.damping,
                )
                if best is not None:
                    return bool(best), False
                return projection.decode_with(matcher, first.marg, det_m)
            res = graph.run(
                state,
                syndrome,
                iterations=cfg.iterations,
                min_sum=cfg.min_sum,
                alpha=cfg.min_sum_alpha,
                damping=cfg.damping,
                prior_llr=prior,
                average_from=cfg.average_from,
            )
            return self._readout(res.marg, det, det_m, flags)
        zs = self.zsession
        assert zs is not None
        if mode is EnvelopeBPMode.PRIOR_MARGINAL:
            return zs.prior_marginal(det_m, flags)
        if mode is EnvelopeBPMode.ORACLE:
            assert lost is not None
            cost, flip = zs.score(det_m, flags, zs.oracle_classes(flags, lost))
        else:
            if mode is EnvelopeBPMode.ICM:
                z, order = zs.bp_argmax(det_m, flags)
            else:
                z, order = zs.prior_argmax(flags), None
            _, cost, flip, _ = zs.icm(det_m, flags, z, order)
        return bool(flip), math.isinf(cost)

    def _readout(
        self, marg: np.ndarray, det: np.ndarray, det_m: np.ndarray, flags: np.ndarray
    ) -> tuple[bool, bool]:
        """(prediction, unmatched) from the posterior LLRs ``marg`` of either kernel:
        BeliefMatching, after the rematch over the other basis (``x_rematch``) and with the
        Envelope-MLE gate on the small-gap shots (``gate_gap``)."""
        prep, cfg = self.prepared, self.cfg
        projection, matcher = prep.projection, self.matcher
        assert projection is not None and matcher is not None
        weights = None if prep.rematch is None else prep.rematch.z_weights(marg, det)
        if prep.gap is None:
            if weights is not None:
                return decode_keys(projection.pairs, weights, det_m)
            return projection.decode_with(matcher, marg, det_m)
        assert prep.gate is not None
        if weights is None:
            flip, gap, no_match = prep.gap.decode(marg, det_m, cfg.edge_weight)
        else:
            flip, gap, no_match = prep.gap.decode_weights(weights, det_m)
        if not no_match and gap < cfg.gate_gap:
            solved, _ = prep.gate.solve(det, flags, marg)
            if solved is not None:
                flip = solved
        return flip, no_match

    def close(self) -> None:
        self.zsession = None
        self.matcher = None


def _lost_events(batch: ShotBatch, shot: int) -> np.ndarray:
    """int64 loss events of the pattern of batch shot ``shot`` (replica-major layout)."""
    assert batch.loss_patterns is not None
    i = shot % batch.n_patterns
    return np.flatnonzero((batch.loss_patterns[:, i >> 3] >> (i & 7)) & 1)


def _check_subsets(inst: EnvelopeInstance, mode: EnvelopeBPMode) -> None:
    worst = float(inst.subset_counts().max(initial=0.0))
    if worst > MAX_SUBSETS:
        raise PatternLimitError(
            f"Envelope-BP mode {mode.value!r} enumerates the row subsets of every class, and a "
            f"measurement needs {worst:.3g} > {MAX_SUBSETS} of them (a lost atom stays lost for "
            "many rounds here); use mode 'belief_matching' or alternating CNOT orders"
        )


def prepare(
    problem: LossProblem,
    cfg: EnvelopeBPConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedEnvelopeBP:
    """Envelope-BP for ``problem`` (see the module docstring)."""
    if len(detector_bases(cfg.matching_detectors)) != 1:
        raise ValueError(
            f"matching_detectors must be of a single basis, got {list(cfg.matching_detectors)}"
        )
    mode = cfg.mode
    envelope = Envelope(cfg.envelope)
    if problem.observable and problem.observable not in cfg.matching_detectors:
        raise ValueError(
            f"observable {problem.observable!r} is predicted from the matching graph, but "
            f"matching_detectors {list(cfg.matching_detectors)} do not select its detectors "
            f"(use matching_detectors = [{problem.observable!r}])"
        )
    mproblem = matching_problem(problem, cfg.matching_detectors)
    columns = matching_columns(problem, mproblem)
    tags = ",".join(mproblem.detectors)
    graph = projection = zgraph = None
    cls_lp_u = null_lp_u = row_q = meas_with_rows = None
    if mode in _BELIEF:
        zonly = mode is EnvelopeBPMode.Z_BELIEF_MATCHING
        owner = mproblem if zonly else problem
        if zonly:
            inst = graphlike_instance(mproblem, envelope, map_fn=map_fn, cache=cache)
            det_index = np.arange(mproblem.num_detectors, dtype=np.int64)
        else:
            inst = bp_instance(problem, envelope, map_fn=map_fn, cache=cache)
            det_index = np.full(problem.num_detectors, -1, dtype=np.int64)
            det_index[columns] = np.arange(len(columns), dtype=np.int64)
        which = f"{'graphlike' if zonly else 'instance'}:{envelope.value}"
        graph = owner.memo(
            f"envelope_bp:merged:{which}:{cfg.unflagged_prior}",
            lambda: MergedGraph.build(inst, unflagged_prior=cfg.unflagged_prior),
        )
        projection = owner.memo(
            f"envelope_bp:projection:{which}:{tags}",
            lambda: Projection.build(
                graph,
                det_index,
                mproblem.num_detectors,
                matching_patch(mproblem),
                BaseGraph.from_problem(mproblem).faults(),
            ),
        )
        if projection.num_split:
            log.info(
                "Envelope-BP: %d mechanisms split into graph-like parts on %s",
                projection.num_split,
                tags,
            )
        cls_lp, null_lp = inst.class_log_priors(null_class=cfg.null_class)
        if cfg.unflagged_factors:
            cls_lp_u, null_lp_u = inst.class_log_priors_unflagged()
            meas_with_rows = np.flatnonzero(np.diff(inst.meas_row_ptr) > 0).astype(np.int32)
        if not cfg.exactly_one:
            row_q = inst.row_marginals(cls_lp)
    else:
        inst = graphlike_instance(mproblem, envelope, map_fn=map_fn, cache=cache)
        zgraph = ZGraph.build(inst, null_class=cfg.null_class)
        cls_lp, null_lp = zgraph.cls_lp, zgraph.null_lp
    if mode is EnvelopeBPMode.RELAY or (mode in _SEARCH and cfg.icm_objective == "pattern"):
        _check_subsets(inst, mode)
    rematch = None
    if cfg.x_rematch:
        assert graph is not None and projection is not None
        rematch = _x_rematch(problem, graph, projection, cfg.matching_detectors)
    gap = gate = None
    if cfg.gate_gap > 0:
        assert graph is not None and projection is not None
        gap = GapMatcher.build(projection)
        patterns = problem.memo(
            f"envelope_bp:patterns:{envelope.value}",
            lambda: MeasurementPatterns.build(problem, envelope, map_fn=map_fn, cache=cache),
        )
        gate = MleGate.build(
            problem, graph, patterns, prune=cfg.gate_prune, time_limit=cfg.gate_time_limit
        )
    warm_up()
    warm_up_matcher()
    if cfg.kernel == "fast":
        fastbp.warm_up()
    return PreparedEnvelopeBP(
        view=problem.view,
        config=cfg,
        matching_columns=columns,
        instance=inst,
        cls_lp=cls_lp,
        null_lp=null_lp,
        fallback=NaiveFallback.from_problem(mproblem),
        graph=graph,
        projection=projection,
        zgraph=zgraph,
        cls_lp_u=cls_lp_u,
        null_lp_u=null_lp_u,
        row_q=row_q,
        meas_with_rows=meas_with_rows,
        gap=gap,
        gate=gate,
        rematch=rematch,
    )


def _other_basis(tags: Sequence[str]) -> tuple[str, ...]:
    """``("Z_0",)`` -> ``("X_0",)``: the detector tags of the other basis on the same patches."""
    swap = {"Z": "X", "X": "Z"}
    return tuple(sorted(swap[t[0]] + t[1:] for t in tags if t[:1] in swap and t[1:2] == "_"))


def _x_rematch(
    problem: LossProblem, graph: MergedGraph, projection: Projection, tags: Sequence[str]
) -> XRematch:
    """The rematch over the other basis of ``tags`` (``x_rematch``)."""
    other = _other_basis(tags)
    xproblem = matching_problem(problem, other)
    if not xproblem.num_detectors:
        raise ValueError(f"x_rematch: the circuit has no {list(other)} detectors")
    columns = matching_columns(problem, xproblem)  # ValueError if BP does not see them
    det_index = np.full(problem.num_detectors, -1, dtype=np.int64)
    det_index[columns] = np.arange(len(columns), dtype=np.int64)
    xproj = problem.memo(
        f"envelope_bp:projection:instance:x_rematch:{','.join(other)}",
        lambda: Projection.build(
            graph,
            det_index,
            xproblem.num_detectors,
            matching_patch(xproblem),
            BaseGraph.from_problem(xproblem).faults(),
        ),
    )
    return XRematch.build(projection, xproj, columns)
