"""Exact checks of the frame samplers' models, used by the tests.

- ``bitexact_check``: on random loss patterns with randomly supplied randomness (fired noise
  components, lost-measurement flips, gauge bits), the port evaluation (``kernels.port_eval``)
  must equal ``frame_eval`` bit for bit. ``frame_eval`` is a separate scalar reference of the
  masked-frame rules for one shot (what ``kernels.masked_frames`` does per shot), not that kernel.
- ``dem_equivalence_check``: per loss pattern, the loss-conditioned error model implied by the
  port model must equal stim's ``gauge_tolerant_dem`` of ``circuit_from_loss_events`` (what the
  reference sampler samples). Both sides are reduced modulo their gauge span (``error(0.5)``
  mechanisms of the DEM; on the port side lost-measurement flips, the gauge bits reaching dropped
  gates or outputs, and noise components of independent probability 1/2), mechanisms with equal
  reduced signature are merged, and the spans, the signature sets and the merged probabilities
  are compared. Port-side probabilities use stim's exact conversion of depolarizing channels into
  independent Paulis, so only X / Y / Z_ERROR, DEPOLARIZE1 / 2 and measurement flips are handled
  (PAULI_CHANNEL_1 / 2 raise ValueError).

The DEM check fixes the law of the port model (``PortModel.build``'s maps, ``compile``'s channel
probabilities) against stim; the bit-exact check ties the port evaluation to the scalar
masked-frame rules. Neither runs the sampling kernels (``kernels.masked_frames``,
``kernels.port_tile``: geometric skipping, component choice, lost-measurement and herald flips,
tiles); the unit circuits and the statistical tests (``tests/statistical/test_frames_stats.py``)
check those.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import stim
from numba import njit

from atomloss.loss.frames.compile import (
    CH_DEPOLARIZE1,
    CH_DEPOLARIZE2,
    CH_FLIP,
    CH_PAULI,
    FrameProgram,
    compile_program,
)
from atomloss.loss.frames.kernels import (
    LAST_GATE,
    OP_CX,
    OP_CZ,
    OP_FLIP,
    OP_H,
    OP_M,
    OP_MR,
    OP_MX,
    OP_NOISE1,
    OP_NOISE2,
    OP_R,
    OP_RX,
    OP_S,
    OP_SWAP,
    port_eval,
    port_signatures,
)
from atomloss.loss.frames.ports import PortModel
from atomloss.loss.model import LossModel
from atomloss.loss.regen import circuit_from_loss_events, gauge_tolerant_dem

SIGNATURE_CHUNK = 4096  # units per port_signatures call
REL_TOLERANCE = 1e-9


@njit  # not cached: it reads the op codes of ``kernels`` (see the disk cache note there)
def frame_eval(
    op_code,
    op_a,
    op_b,
    op_arg,
    comp_pauli,
    op_gauge,
    base_gauge,
    num_qubits,
    num_meas,
    dropped,
    fired_comp,
    lost_x,
    lost_z,
    gauge_val,
    out_ptr,
    out_idx,
):
    """Outputs uint8 [num_outputs] of one masked-frame shot with supplied randomness.

    ``dropped`` uint8 [num_slots]; ``fired_comp`` int64 [n_sites]: the component that fires at
    each site, -1 for none (record flips included); ``lost_x`` / ``lost_z`` uint8 [num_meas]:
    flips before each measurement; ``gauge_val`` uint8 [num_gauge] in the port model's order
    (initial Z per qubit, then one per reset / measurement op).
    """
    x = np.zeros(num_qubits, np.uint8)
    z = np.zeros(num_qubits, np.uint8)
    for q in range(num_qubits):
        z[q] = gauge_val[q]
    rec = np.zeros(num_meas, np.uint8)
    for o in range(op_code.shape[0]):
        c = op_code[o]
        a = op_a[o]
        b = op_b[o]
        i = op_arg[o]
        if c <= LAST_GATE:
            if i >= 0 and dropped[i]:
                continue
            if c == OP_CX:
                x[b] ^= x[a]
                z[a] ^= z[b]
            elif c == OP_CZ:
                za = x[b]
                zb = x[a]
                z[a] ^= za
                z[b] ^= zb
            elif c == OP_SWAP:
                x[a], x[b] = x[b], x[a]
                z[a], z[b] = z[b], z[a]
            elif c == OP_H:
                x[a], z[a] = z[a], x[a]
            elif c == OP_S:
                z[a] ^= x[a]
        elif OP_R <= c <= OP_RX:
            g = gauge_val[op_gauge[o] - base_gauge]
            if c == OP_R:
                x[a] = 0
                z[a] = g
            else:
                z[a] = 0
                x[a] = g
        elif OP_M <= c <= OP_MR:
            x[a] ^= lost_x[i]
            z[a] ^= lost_z[i]
            g = gauge_val[op_gauge[o] - base_gauge]
            if c == OP_MX:
                rec[i] = z[a]
                x[a] = g
            else:
                rec[i] = x[a]
                if c == OP_MR:
                    x[a] = 0
                z[a] = g
        elif OP_NOISE1 <= c <= OP_NOISE2:
            j = fired_comp[i]
            if j >= 0:
                x[a] ^= comp_pauli[j, 0]
                z[a] ^= comp_pauli[j, 1]
                if c == OP_NOISE2:
                    x[b] ^= comp_pauli[j, 2]
                    z[b] ^= comp_pauli[j, 3]
        elif c == OP_FLIP:
            if fired_comp[i] >= 0:
                rec[b] ^= 1
    out = np.zeros(out_ptr.shape[0] - 1, np.uint8)
    for r in range(out.shape[0]):
        for k in range(out_ptr[r], out_ptr[r + 1]):
            out[r] ^= rec[out_idx[k]]
    return out


def _model(circuit: stim.Circuit | LossModel) -> LossModel:
    return circuit if isinstance(circuit, LossModel) else LossModel.from_circuit(circuit)


def bitexact_check(
    circuit: stim.Circuit | LossModel,
    *,
    trials: int = 200,
    seed: int = 0,
    p_site: float = 0.02,
    max_losses: int = 10,
) -> int:
    """Shots (of ``trials``) where the port evaluation differs from the masked one; must be 0.

    Each trial drops the gates of up to ``max_losses`` random loss events, fires each noise site
    with probability ``p_site`` (a uniform component), flips each lost measurement in X and Z
    with probability 1/2 and draws every gauge bit uniformly.
    """
    model = _model(circuit)
    p = compile_program(model)
    pm = PortModel.build(p)
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        size = int(rng.integers(0, min(max_losses, p.num_loss) + 1))
        events = rng.choice(p.num_loss, size=size, replace=False)
        dropped = p.loss_slot.mask(events, p.num_slots).astype(np.uint8)
        lost = p.loss_meas.mask(events, p.num_measurements)
        fired_comp = np.full(p.num_sites, -1, dtype=np.int64)
        hit = np.flatnonzero(rng.random(p.num_sites) < p_site)
        fired_comp[hit] = rng.integers(p.site_ptr[hit], p.site_ptr[hit + 1])
        lost_x = ((rng.random(p.num_measurements) < 0.5) & lost).astype(np.uint8)
        lost_z = ((rng.random(p.num_measurements) < 0.5) & lost).astype(np.uint8)
        gauge_val = (rng.random(pm.num_gauge) < 0.5).astype(np.uint8)
        want = frame_eval(
            p.op_code,
            p.op_a,
            p.op_b,
            p.op_arg,
            p.comp_pauli,
            pm.op_gauge,
            pm.base_gauge,
            p.num_qubits,
            p.num_measurements,
            dropped,
            fired_comp,
            lost_x,
            lost_z,
            gauge_val,
            p.outputs.indptr,
            p.outputs.indices,
        )
        fired = np.concatenate(
            [
                fired_comp[hit],
                pm.base_lost + 2 * np.flatnonzero(lost_x),
                pm.base_lost + 2 * np.flatnonzero(lost_z) + 1,
            ]
        ).astype(np.int64)
        active = np.flatnonzero(dropped).astype(np.int64)
        got = port_eval(
            active, fired, gauge_val, p.num_outputs, p.slot_bits, pm.maps, pm.bases, pm.free_gauge
        )
        bad += not np.array_equal(want, got)
    return bad


# ------------------------------------------------------------------------------------------------
# DEM equivalence
# ------------------------------------------------------------------------------------------------


class _Span:
    """GF(2) row space with fully reduced representatives; vectors are Python ints."""

    def __init__(self) -> None:
        self.pivots: dict[int, int] = {}  # leading bit -> basis vector

    @property
    def rank(self) -> int:
        return len(self.pivots)

    def reduce(self, v: int) -> int:
        r = 0
        while v:
            h = v.bit_length() - 1
            if h in self.pivots:
                v ^= self.pivots[h]
            else:
                r |= 1 << h
                v ^= 1 << h
        return r

    def add(self, v: int) -> None:
        v = self.reduce(v)
        if v:
            self.pivots[v.bit_length() - 1] = v


type _Mechanisms = list[tuple[int, float]]  # (signature, independent probability)


def _merge_mechanisms(mechanisms: _Mechanisms, span: _Span) -> dict[int, float]:
    """Mechanisms reduced modulo ``span``, equal signatures XOR-combined, empty ones dropped."""
    out: dict[int, float] = {}
    for sig, p in mechanisms:
        r = span.reduce(sig)
        if r and p:
            q = out.get(r, 0.0)
            out[r] = q * (1 - p) + p * (1 - q)
    return out


@dataclass(frozen=True, slots=True)
class DemComparison:
    """Result of ``dem_equivalence_check`` for one loss pattern."""

    events: tuple[int, ...]
    same_gauge_span: bool
    same_mechanisms: bool
    max_rel_diff: float  # over the merged probabilities of common signatures
    gauge_rank: int  # of the port side's gauge span
    num_mechanisms: int  # merged port-side mechanisms compared (0: nothing to compare)

    @property
    def ok(self) -> bool:
        return self.same_gauge_span and self.same_mechanisms and self.max_rel_diff < REL_TOLERANCE


def _component_probabilities(p: FrameProgram) -> np.ndarray:
    """float64 [n_comp]: probability of every component as an independent DEM mechanism."""
    channel = np.repeat(p.site_channel, np.diff(p.site_ptr))
    total = np.repeat(p.site_prob, np.diff(p.site_ptr))
    out = p.comp_prob.copy()
    dep1 = channel == CH_DEPOLARIZE1
    out[dep1] = (1 - np.sqrt(1 - 4 * total[dep1] / 3)) / 2
    dep2 = channel == CH_DEPOLARIZE2
    out[dep2] = (1 - (1 - 16 * total[dep2] / 15) ** 0.125) / 2
    known = dep1 | dep2 | (channel == CH_PAULI) | (channel == CH_FLIP)
    if not known.all():
        raise ValueError(
            "the DEM check supports X/Y/Z_ERROR, DEPOLARIZE1, DEPOLARIZE2 and measurement flips"
        )
    return out


def _to_ints(rows: np.ndarray) -> list[int]:
    """uint64 bit rows -> Python ints (bit k of a row = output k)."""
    data = rows.astype("<u8", copy=False)
    return [int.from_bytes(row.tobytes(), "little") for row in data]


def _port_mechanisms(
    p: FrameProgram, pm: PortModel, events: np.ndarray, comp_q: np.ndarray
) -> tuple[_Span, _Mechanisms]:
    active = np.unique(p.loss_slot.take(events))
    lost = np.unique(p.loss_meas.take(events))
    bits = np.concatenate([2 * active, 2 * active + 1])
    gauges = np.union1d(pm.port_gauge.take(bits), pm.free_gauge).astype(np.int64)
    sources = np.concatenate(
        [
            np.arange(p.num_components, dtype=np.int64),
            pm.base_lost + 2 * lost,
            pm.base_lost + 2 * lost + 1,
        ]
    ).astype(np.int64)
    units = len(sources) + len(gauges)
    signatures: list[int] = []
    for lo in range(0, units, SIGNATURE_CHUNK):
        hi = min(units, lo + SIGNATURE_CHUNK)
        src = sources[lo : min(hi, len(sources))]
        gau = gauges[max(0, lo - len(sources)) : max(0, hi - len(sources))]
        rows = port_signatures(
            active.astype(np.int64), src, gau, p.num_outputs, p.slot_bits, pm.maps, pm.bases
        )
        signatures += _to_ints(rows)
    span = _Span()
    for v in signatures[p.num_components :]:  # lost-measurement flips and gauge bits
        span.add(v)
    mechanisms: _Mechanisms = []
    for sig, q in zip(signatures[: p.num_components], comp_q.tolist(), strict=True):
        if abs(q - 0.5) < 1e-12:  # as random as a gauge bit (stim: error(0.5))
            span.add(sig)
        else:
            mechanisms.append((sig, q))
    return span, mechanisms


def _dem_mechanisms(circuit: stim.Circuit, num_detectors: int) -> tuple[_Span, _Mechanisms]:
    span = _Span()
    mechanisms: _Mechanisms = []
    for inst in gauge_tolerant_dem(circuit):
        if not isinstance(inst, stim.DemInstruction) or inst.type != "error":
            continue
        v = 0
        for t in inst.targets_copy():
            if not isinstance(t, stim.DemTarget):
                continue
            if t.is_relative_detector_id():
                v ^= 1 << t.val
            elif t.is_logical_observable_id():
                v ^= 1 << (num_detectors + t.val)
        (prob,) = inst.args_copy()
        if abs(prob - 0.5) < 1e-12:
            span.add(v)
        elif prob > 0:
            mechanisms.append((v, prob))
    return span, mechanisms


def dem_equivalence_check(
    circuit: stim.Circuit | LossModel, patterns: Iterable[Iterable[int]]
) -> list[DemComparison]:
    """Compare the port model with stim's DEM of the regenerated circuit for each pattern (a
    collection of loss ids); see the module docstring."""
    model = _model(circuit)
    p = compile_program(model)
    pm = PortModel.build(p)
    comp_q = _component_probabilities(p)
    results = []
    for pattern in patterns:
        events = np.unique(np.fromiter((int(e) for e in pattern), dtype=np.int64))
        port_span, port_mechs = _port_mechanisms(p, pm, events, comp_q)
        stim_span, stim_mechs = _dem_mechanisms(
            circuit_from_loss_events(model, events), p.num_detectors
        )
        joint = _Span()
        for v in [*port_span.pivots.values(), *stim_span.pivots.values()]:
            joint.add(v)
        same_span = port_span.rank == stim_span.rank == joint.rank
        ours, theirs = (
            _merge_mechanisms(port_mechs, port_span),
            _merge_mechanisms(stim_mechs, port_span),
        )
        common = set(ours) & set(theirs)
        diff = max((abs(ours[k] - theirs[k]) / ours[k] for k in common), default=0.0)
        results.append(
            DemComparison(
                events=tuple(events.tolist()),
                same_gauge_span=same_span,
                same_mechanisms=set(ours) == set(theirs),
                max_rel_diff=float(diff),
                gauge_rank=port_span.rank,
                num_mechanisms=len(ours),
            )
        )
    return results
