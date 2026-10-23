"""CircuitBundle: a built circuit together with its detector/observable tag tables."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import stim

from atomloss.circuits.spec import CircuitSpec, NoiseRates


def _split_tag(tag: str) -> list[str]:
    return tag.split(",") if tag else []


def _tag_set(tags: Sequence[str]) -> set[str]:
    # A bare str is a Sequence[str] of characters and would silently select nothing.
    if isinstance(tags, str):
        raise TypeError(f"expected a sequence of tags, got the string {tags!r}")
    return set(tags)


def _target_text(t: stim.GateTarget) -> str:
    if t.is_combiner:
        return "*"
    if t.is_measurement_record_target:
        return f"rec[{t.value}]"
    if t.is_sweep_bit_target:
        return f"sweep[{t.value}]"
    text = str(t.value)
    if t.is_x_target:
        text = "X" + text
    elif t.is_y_target:
        text = "Y" + text
    elif t.is_z_target:
        text = "Z" + text
    return "!" + text if t.is_inverted_result_target else text


def exact_text(circuit: stim.Circuit) -> str:
    """Program text of a flat circuit with full-precision arguments.

    ``str(circuit)`` prints arguments with 6 significant digits (and ``pickle`` goes through it),
    so it does not identify the probabilities exactly; ``stim.Circuit(exact_text(c)) == c``.
    """
    lines: list[str] = []
    for inst in circuit:
        if not isinstance(inst, stim.CircuitInstruction):
            raise ValueError("exact_text expects a flat circuit")
        head = inst.name + (f"[{inst.tag}]" if inst.tag else "")
        args = inst.gate_args_copy()
        if args:
            head += "(" + ", ".join(repr(a) for a in args) + ")"
        targets = inst.targets_copy()
        lines.append(" ".join([head, *map(_target_text, targets)]) if targets else head)
    return "\n".join(lines)


def filter_circuit(
    circuit: stim.Circuit, detectors: Sequence[str], observable: str
) -> stim.Circuit:
    """Drop DETECTORs whose tags miss ``detectors`` (keep all if empty) and OBSERVABLE_INCLUDEs
    not tagged ``observable`` (keep all if ""). Observable indices are not renumbered.
    """
    wanted = _tag_set(detectors)

    def keep(inst: stim.CircuitInstruction) -> bool:
        if inst.name == "DETECTOR":
            return not wanted or not wanted.isdisjoint(_split_tag(inst.tag))
        if inst.name == "OBSERVABLE_INCLUDE":
            return not observable or observable in _split_tag(inst.tag)
        return True

    out = stim.Circuit()
    for inst in circuit:
        if not isinstance(inst, stim.CircuitInstruction):
            raise ValueError("filter_circuit expects a flat circuit")
        if keep(inst):
            out.append(inst)
    return out


@dataclass(frozen=True, slots=True)
class CircuitBundle:
    circuit: stim.Circuit  # flat noisy circuit with loss instructions, all detectors/observables
    spec: CircuitSpec
    d: int
    noise: NoiseRates
    rounds: int  # syndrome-extraction rounds (TELEPORTATION: cycles)
    num_patches: int
    detector_tags: tuple[tuple[str, ...], ...]  # per detector id: comma-split DETECTOR tag
    observable_tags: tuple[str, ...]  # per observable id

    @property
    def sha256(self) -> str:
        """sha256 hex digest of ``str(circuit)``."""
        return hashlib.sha256(str(self.circuit).encode()).hexdigest()

    @property
    def num_detectors(self) -> int:
        return len(self.detector_tags)

    @property
    def num_observables(self) -> int:
        return len(self.observable_tags)

    def detector_columns(self, tags: Sequence[str]) -> np.ndarray:
        """int64 ids of the detectors whose tag set intersects ``tags`` (all if ``tags`` empty)."""
        wanted = _tag_set(tags)
        if not wanted:
            return np.arange(self.num_detectors, dtype=np.int64)
        ids = [i for i, t in enumerate(self.detector_tags) if not wanted.isdisjoint(t)]
        return np.asarray(ids, dtype=np.int64)

    def observable_index(self, tag: str) -> int:
        """Index of the observable tagged ``tag``; ``""`` selects the only observable."""
        if not tag:
            if self.num_observables != 1:
                raise ValueError(
                    f"circuit has {self.num_observables} observables {list(self.observable_tags)}; "
                    "name one"
                )
            return 0
        hits = [i for i, t in enumerate(self.observable_tags) if tag in _split_tag(t)]
        if len(hits) != 1:
            raise ValueError(
                f"observable tag {tag!r} matches {len(hits)} of {list(self.observable_tags)}"
            )
        return hits[0]

    def filtered(self, detectors: Sequence[str], observable: str) -> stim.Circuit:
        """The circuit restricted to ``detectors`` / ``observable`` (see ``filter_circuit``)."""
        return filter_circuit(self.circuit, detectors, observable)

    def __reduce__(self) -> tuple[object, ...]:
        # stim pickles circuits through their 6-digit text; keep the probabilities exact.
        fields = (
            self.spec,
            self.d,
            self.noise,
            self.rounds,
            self.num_patches,
            self.detector_tags,
            self.observable_tags,
        )
        return (_restore, (exact_text(self.circuit), *fields))


def _restore(text: str, *fields: object) -> CircuitBundle:
    return CircuitBundle(stim.Circuit(text), *fields)  # type: ignore[arg-type]
