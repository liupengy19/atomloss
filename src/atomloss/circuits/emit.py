"""Noise and loss emitter: writes the noisy loss circuit as stim program text.

Noise model (absolute rates from ``NoiseRates``), applied unless inside an ideal section:

- reset ``R``/``RX``: ``DEPOLARIZE1(reset * 3 / 2)`` (flip probability ``reset``), then loss;
- ``CX``: ``DEPOLARIZE2(gate2)``, then loss on both qubits;
- measurement: ``DEPOLARIZE1(1.5 * measure)`` before ``M``/``MX[LOSS_RESOLVING_READOUT](0)``
  (ideal readout is an untagged ``M(0)``); no loss after a measurement;
- idle data: ``DEPOLARIZE1(idle_pauli)`` and ``I_ERROR[loss](idle_loss)`` (only when > 0);
- loss: ``I_ERROR[loss](loss)`` on the qubits allowed by the ablation mask (only when > 0);
- shuttling swaps ``SWAP[SHUTTLING_SWAP]`` are always noiseless.

``x_error`` replaces the gate/reset/idle depolarizing channels by ``X_ERROR`` with the same
argument (measurement noise stays depolarizing). Ideal sections nest.

Every emitted instruction is one text line (an instruction without targets is still written).
The program is parsed once at the end; stim's parser fuses adjacent instructions exactly like
``Circuit.append`` and maps ``repr(float)`` arguments back to the identical doubles, so the result
equals the circuit built by the same sequence of ``append`` calls while avoiding stim 1.16's
per-target cost of ``Circuit.append`` (about 8 us per target).
"""

from __future__ import annotations

from collections.abc import Sequence

import stim

from atomloss.circuits.spec import NoiseRates
from atomloss.circuits.tags import LOSS_RESOLVING_READOUT_TAG, LOSS_TAG, SHUTTLING_SWAP_TAG


def _args(args: Sequence[float]) -> str:
    return "(" + ", ".join(repr(float(a)) for a in args) + ")"


class Emitter:
    """Stateful circuit writer: noise, loss, measurement records, detectors and observables."""

    def __init__(
        self,
        coords: Sequence[tuple[int, int, int, int]],
        noise: NoiseRates,
        loss_mask: Sequence[bool],
        *,
        x_error: bool = False,
    ) -> None:
        if len(loss_mask) != len(coords):
            raise ValueError("loss mask and qubit coordinates differ in length")
        self.noise = noise
        self._mask = list(loss_mask)
        self._pauli1 = "X_ERROR" if x_error else "DEPOLARIZE1"
        self._pauli2 = "X_ERROR" if x_error else "DEPOLARIZE2"
        self._reset_arg = _args([noise.reset * 3 / 2])
        self._gate2_arg = _args([noise.gate2])
        self._measure_arg = _args([1.5 * noise.measure])
        self._ideal_depth = 0
        n = len(coords)
        self.cur = [-1] * n  # absolute record of each qubit's current measurement
        self.prev = [-1] * n  # ... and of its previous one (after a record shift)
        self.num_measurements = 0
        self.detector_tags: list[tuple[str, ...]] = []
        self.observable_tags: list[str] = []
        self._lines = [f"QUBIT_COORDS{_args(c)} {q}" for q, c in enumerate(coords)]

    def _emit(self, head: str, targets: Sequence[int | str]) -> None:
        """One instruction; ``head`` is ``NAME[tag](args)``."""
        if targets:
            self._lines.append(head + " " + " ".join(map(str, targets)))
        else:
            self._lines.append(head)

    def finish(self) -> stim.Circuit:
        if self._ideal_depth:
            raise RuntimeError("unbalanced ideal section")
        return stim.Circuit("\n".join(self._lines))

    # -- ideal sections --------------------------------------------------------------------
    @property
    def noisy(self) -> bool:
        return self._ideal_depth == 0

    def begin_ideal(self) -> None:
        self._ideal_depth += 1

    def end_ideal(self) -> None:
        if self._ideal_depth == 0:
            raise RuntimeError("unbalanced ideal section")
        self._ideal_depth -= 1

    # -- operations ------------------------------------------------------------------------
    def _loss(self, qubits: Sequence[int], p: float) -> None:
        if p > 0:
            kept = [q for q in qubits if self._mask[q]]
            if kept:
                self._emit(f"I_ERROR[{LOSS_TAG}]{_args([p])}", kept)

    def reset(self, name: str, qubits: Sequence[int]) -> None:
        """``name`` is ``"R"`` or ``"RX"``; nothing is emitted for an empty target list."""
        if not qubits:
            return
        self._emit(name, qubits)
        if self.noisy:
            self._emit(self._pauli1 + self._reset_arg, qubits)
            self._loss(qubits, self.noise.loss)

    def cx(self, pairs: Sequence[int]) -> None:
        self._emit("CX", pairs)
        if self.noisy:
            self._emit(self._pauli2 + self._gate2_arg, pairs)
            self._loss(pairs, self.noise.loss)

    def shuttle(self, pairs: Sequence[int]) -> None:
        self._emit(f"SWAP[{SHUTTLING_SWAP_TAG}]", pairs)

    def measure(self, name: str, qubits: Sequence[int]) -> None:
        """``name`` is ``"M"`` or ``"MX"``."""
        if self.noisy:
            self._emit("DEPOLARIZE1" + self._measure_arg, qubits)
            self._emit(f"{name}[{LOSS_RESOLVING_READOUT_TAG}](0)", qubits)
        else:
            self._emit(f"{name}(0)", qubits)
        for q in qubits:
            self.cur[q] = self.num_measurements
            self.num_measurements += 1

    def idle(self, qubits: Sequence[int]) -> None:
        if not qubits or not self.noisy:
            return
        if self.noise.idle_pauli > 0:
            self._emit(self._pauli1 + _args([self.noise.idle_pauli]), qubits)
        self._loss(qubits, self.noise.idle_loss)

    def tick(self) -> None:
        self._lines.append("TICK")

    def shift_records(self, qubits: Sequence[int]) -> None:
        for q in qubits:
            self.prev[q] = self.cur[q]
            self.cur[q] = -1

    def detector(self, records: Sequence[int], coords: Sequence[int], tag: str) -> None:
        """Detector over absolute measurement ``records``; negative (missing) ones are dropped."""
        n = self.num_measurements
        self._emit(f"DETECTOR[{tag}]{_args(coords)}", [f"rec[{r - n}]" for r in records if r >= 0])
        self.detector_tags.append(tuple(tag.split(",")))

    def observable(self, records: Sequence[int], tag: str) -> None:
        n = self.num_measurements
        k = len(self.observable_tags)
        self._emit(f"OBSERVABLE_INCLUDE[{tag}]({k})", [f"rec[{r - n}]" for r in records if r >= 0])
        self.observable_tags.append(tag)
