"""build_circuit: CircuitSpec + distance + absolute noise -> CircuitBundle.

Pipeline: experiment plan (logical ops) -> observable backpropagation (detector tags) ->
physical schedule -> execution on the patch layout through the noise/loss emitter.
"""

from __future__ import annotations

from collections.abc import Sequence

from atomloss.circuits.bundle import CircuitBundle
from atomloss.circuits.emit import Emitter
from atomloss.circuits.experiments import EXPERIMENTS
from atomloss.circuits.layout import Layout, Role, Sel
from atomloss.circuits.schedule import (
    Cnot,
    Detectors,
    IdealBegin,
    IdealEnd,
    Measure,
    MeasureData,
    PhysOp,
    Reset,
    ShiftRecords,
    Shuttle,
    Tick,
    TransversalCnot,
    TransversalShuttle,
    physical_schedule,
)
from atomloss.circuits.spec import CircuitSpec, NoiseRates
from atomloss.circuits.tags import backpropagate
from atomloss.circuits.variants import VARIANTS
from atomloss.config.enums import Basis

_RESET = {Basis.Z: "R", Basis.X: "RX"}
_MEASURE = {Basis.Z: "M", Basis.X: "MX"}
_CHECK = {Basis.Z: Role.Z, Basis.X: Role.X}


class _Runner:
    """Executes physical operations: qubit resolution, idle accounting, detector bookkeeping."""

    def __init__(self, layout: Layout, em: Emitter) -> None:
        self.layout = layout
        self.em = em
        self.active_qubits: set[int] = set()
        self.active_patches: set[int] = set()
        self.t = 0  # detector time coordinate
        # Final-measurement detector records by (x, y, patch), for compare_prev.
        self.prev_detectors: dict[tuple[int, int, int], list[int]] = {}

    def run(self, ops: Sequence[PhysOp]) -> None:
        lay, em = self.layout, self.em
        for op in ops:
            match op:
                case Reset(basis=b, sels=sels, patches=ps):
                    em.reset(_RESET[b], lay.qubits(sels, ps))
                case Measure(basis=b, sels=sels, patches=ps):
                    em.measure(_MEASURE[b], lay.qubits(sels, ps))
                case Cnot(anc=sel, offset=o, data_control=dc, patches=ps, tracked=tracked):
                    pairs = lay.pairs(sel, o, dc, ps)
                    em.cx(pairs)
                    if tracked:
                        self.active_qubits.update(pairs)
                        self.active_patches.update(ps)
                case Shuttle(anc=sel, offset=o, patches=ps):
                    pairs = lay.pairs(sel, o, True, ps)
                    if pairs:
                        em.shuttle(pairs)
                case Tick():
                    self._idle()
                    em.tick()
                    self.active_qubits.clear()
                    self.active_patches.clear()
                case IdealBegin():
                    em.begin_ideal()
                case IdealEnd():
                    em.end_ideal()
                case ShiftRecords(sels=sels, patches=ps):
                    em.shift_records(lay.qubits(sels, ps))
                case Detectors():
                    self._round_detectors(op)
                case TransversalCnot(control=c, target=t, ideal=ideal):
                    pairs = [q for pair in zip(lay.data(c), lay.data(t), strict=True) for q in pair]
                    if ideal:
                        em.begin_ideal()
                    em.cx(pairs)
                    if ideal:
                        em.end_ideal()
                    self.active_qubits.update(pairs)
                    self.active_patches.update((c, t))
                case TransversalShuttle(a=a, b=b):
                    em.shuttle(
                        [q for pair in zip(lay.data(a), lay.data(b), strict=True) for q in pair]
                    )
                case MeasureData():
                    self._measure_data(op)
                case _:
                    raise TypeError(f"unknown physical operation {op!r}")

    def _idle(self) -> None:
        """Idle noise on data qubits of patches with tracked CNOTs that sat out this time step."""
        idle = [
            q
            for p in sorted(self.active_patches)
            for q in self.layout.data(p)
            if q not in self.active_qubits
        ]
        if idle:
            self.em.idle(idle)

    def _round_detectors(self, op: Detectors) -> None:
        lay, em = self.layout, self.em
        geom = lay.patch
        coords = geom.coords
        cur, prev = em.cur, em.prev
        shifted: list[int] = []
        for i, p in enumerate(op.patches):
            for role, sources, tag in (
                (Role.Z, op.z_sources[i], op.z_tags[i]),
                (Role.X, op.x_sources[i], op.x_tags[i]),
            ):
                for a in geom.select(Sel(role)):
                    q = lay.glob(p, a)
                    shifted.append(q)
                    records = [cur[q], *(prev[lay.glob(s, a)] for s in sources)]
                    x, y = coords[a]
                    em.detector(records, (x, y, self.t, p, 0), tag)
        em.shift_records(shifted)
        self.t += 1
        em.tick()

    def _measure_data(self, op: MeasureData) -> None:
        lay, em = self.layout, self.em
        geom = lay.patch
        pending: list[tuple[list[int], tuple[int, int, int], str]] = []
        measured: list[int] = []
        for i, (p, basis) in enumerate(zip(op.patches, op.bases, strict=True)):
            data = lay.data(p)
            measured += data
            em.measure(_MEASURE[basis], data)
            extra = op.x_from[i] if basis is Basis.X else op.z_from[i]
            for a in geom.select(Sel(_CHECK[basis])):
                det = [em.prev[lay.glob(p, a)]]
                det += [em.cur[lay.glob(p, q)] for q in geom.supported(a)]
                det += [em.prev[lay.glob(s, a)] for s in extra]
                x, y = geom.coords[a]
                key = (x, y, p)
                own = list(det)
                if op.compare_prev and key in self.prev_detectors:
                    det += self.prev_detectors[key]
                self.prev_detectors[key] = own
                pending.append((det, key, op.tags[i]))
        for det, (x, y, p), tag in pending:
            em.detector(det, (x, y, self.t, p, 0), tag)
        em.shift_records(measured)
        self.t += 1
        em.tick()
        if op.include_observable:
            for p, basis, tag in zip(op.patches, op.bases, op.tags, strict=True):
                em.observable([em.prev[q] for q in lay.logical(p, basis)], tag)
            em.tick()


def build_circuit(
    spec: CircuitSpec, d: int, noise: NoiseRates, *, rounds: int | None = None
) -> CircuitBundle:
    """Build the noisy loss circuit of ``spec`` at distance ``d``.

    ``rounds`` overrides the number of syndrome-extraction rounds (TELEPORTATION: cycles), which
    defaults to ``rounds_per_distance * d`` (TELEPORTATION: ``d``).
    """
    vs = VARIANTS[spec.variant]
    exp = EXPERIMENTS[spec.experiment]
    n_rounds = exp.rounds(spec, d) if rounds is None else rounds
    if n_rounds < 1:
        raise ValueError(f"need at least one round, got {n_rounds}")
    bases = exp.bases(spec)
    logical = exp.plan(spec, d, n_rounds)
    phys = physical_schedule(logical, vs, backpropagate(logical))

    layout = Layout(vs.geometry(d, spec.x_order, spec.z_order), len(bases))
    mask = layout.loss_mask(
        loss_on_data=spec.loss_on_data,
        loss_on_ancilla=spec.loss_on_ancilla,
        excluded=frozenset(spec.exclude_boundary_loss),
    )
    em = Emitter(layout.coords(), noise, mask, x_error=spec.x_error_instead_of_depolarize)
    _Runner(layout, em).run(phys)
    return CircuitBundle(
        circuit=em.finish(),
        spec=spec,
        d=d,
        noise=noise,
        rounds=n_rounds,
        num_patches=len(bases),
        detector_tags=tuple(em.detector_tags),
        observable_tags=tuple(em.observable_tags),
    )
