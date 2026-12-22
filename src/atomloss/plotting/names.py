"""Paper display names and the fixed visual identity of decoders and codes (stdlib only).

One colour per decoder type and one marker per code, the same in every figure:

- decoders (colour; a line style per decoder family as the second channel, solid for the MILP
  decoders, dashed for the matching decoders, dotted for the baseline, dash-dotted for
  Envelope-BP, belief propagation followed by matching): Envelope-MLE blue, Average-MLE red,
  Envelope-Matching green, Marginal-Matching plum, Naive Matching grey, Envelope-BP teal. The
  four hues pass the colour-vision checks pairwise (OKLab ΔE ≥ 15 for normal vision; ≥ 6 under
  simulated protanopia / deuteranopia, red–green being the closest pair, hence the line styles);
  the teal of Envelope-BP (not a decoder of the paper) keeps ΔE ≥ 15 to all five under normal
  vision;
- codes (marker): the memory variants Swap, Mid-SWAP, Meteor, Meteor-Swap, Toric Mid-SWAP and
  Rotated, and the experiments drawn as codes of their own: Teleportation (with and without
  idling noise) and the Mid-SWAP transversal CNOT;
- codes (colour) in figures of a single decoder, where colour is free to show the code: Mid-SWAP
  blue, Swap red, Rotated green (the decoder hues; :func:`code_color`).

A *code key* (:func:`code_key`) is the variant for memory experiments and the experiment
otherwise (``TELEPORTATION_NO_IDLING`` when both idle multipliers are zero).

Compositions ``pX_lY`` (Pauli share X, loss share Y = 1 − X, the "loss contribution" of the
figures) are parsed by :func:`parse_composition`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Final

__all__ = [
    "CODE_COLORS",
    "CODE_DIRS",
    "CODE_MARKERS",
    "CODE_NAMES",
    "DECODER_COLORS",
    "DECODER_LINESTYLES",
    "DECODER_NAMES",
    "DECODER_ORDER",
    "DISTANCE_CMAPS",
    "ENVELOPE_COLORS",
    "ENVELOPE_NAMES",
    "EXPERIMENT_NAMES",
    "INK",
    "VARIANT_NAMES",
    "code_color",
    "code_dir",
    "code_key",
    "code_marker",
    "code_name",
    "composition_label",
    "composition_name",
    "decoder_color",
    "decoder_linestyle",
    "decoder_name",
    "loss_contribution",
    "parse_composition",
    "pauli_loss_composition",
]

DECODER_ORDER: Final = (
    "envelope_mle",
    "average_mle",
    "envelope_matching",
    "marginal_matching",
    "envelope_bp",
    "naive_matching",
)
DECODER_NAMES: Final = {
    "envelope_mle": "Envelope-MLE",
    "average_mle": "Average-MLE",
    "envelope_matching": "Envelope-Matching",
    "marginal_matching": "Marginal-Matching",
    "naive_matching": "Naive Matching",
    "envelope_bp": "Envelope-BP",
}
DECODER_COLORS: Final = {
    "envelope_mle": "#2a78d6",
    "average_mle": "#e34948",
    "envelope_matching": "#008300",
    "marginal_matching": "#7d286e",
    "naive_matching": "#6f6e69",
    "envelope_bp": "#0aa5a5",
}
DECODER_LINESTYLES: Final = {
    "envelope_mle": "-",
    "average_mle": "-",
    "envelope_matching": "--",
    "marginal_matching": "--",
    "naive_matching": ":",
    "envelope_bp": "-.",
}
# Single-hue matplotlib colormaps of the decoder hues: lightness encodes the code distance.
DISTANCE_CMAPS: Final = {
    "envelope_mle": "Blues",
    "average_mle": "Reds",
    "envelope_matching": "Greens",
    "marginal_matching": "RdPu",
    "naive_matching": "Greys",
    "envelope_bp": "PuBuGn",
}
ENVELOPE_NAMES: Final = {"pauli": "Pauli Envelope", "remove_gates": "Remove Gates"}
ENVELOPE_COLORS: Final = {"pauli": "#2a78d6", "remove_gates": "#e34948"}

VARIANT_NAMES: Final = {
    "SWAP": "Swap",
    "MIDSWAP": "Mid-SWAP",
    "METEOR": "Meteor",
    "METEORSWAP": "Meteor-Swap",
    "TORIC_MIDSWAP": "Toric Mid-SWAP",
    "ROTATED": "Rotated",
}
EXPERIMENT_NAMES: Final = {
    "MEMORY": "Memory",
    "TRANSVERSAL_CNOT": "Transversal CNOT",
    "TELEPORTATION": "Teleportation",
}
CODE_NAMES: Final = {
    **VARIANT_NAMES,
    "TELEPORTATION": "Teleportation",
    "TELEPORTATION_NO_IDLING": "Teleportation (no idling)",
    "TRANSVERSAL_CNOT": "Transversal CNOT",
}
CODE_MARKERS: Final = {
    "SWAP": "o",
    "MIDSWAP": "x",
    "METEOR": "^",
    "METEORSWAP": "v",
    "TORIC_MIDSWAP": "P",
    "ROTATED": "h",
    "TELEPORTATION": "s",
    "TELEPORTATION_NO_IDLING": "d",
    "TRANSVERSAL_CNOT": "*",
}
# Colour per code for figures of one decoder (colour then shows the code, marker as well).
CODE_COLORS: Final = {"MIDSWAP": "#2a78d6", "SWAP": "#e34948", "ROTATED": "#008300"}
# Config/result directory names of the codes (also the code level of threshold tables).
CODE_DIRS: Final = {
    "SWAP": "swap",
    "MIDSWAP": "mid_swap",
    "METEOR": "meteor",
    "METEORSWAP": "meteor_swap",
    "TORIC_MIDSWAP": "toric_midswap",
    "ROTATED": "rotated",
    "TELEPORTATION": "teleportation",
    "TELEPORTATION_NO_IDLING": "teleportation_no_idling",
    "TRANSVERSAL_CNOT": "transversal",
}
INK: Final = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781"}

_FALLBACK_COLOR: Final = "#52514e"
_FALLBACK_MARKER: Final = "o"
_COMPOSITION: Final = re.compile(r"^p(\d+(?:\.\d*)?)_l(\d+(?:\.\d*)?)$")
_IDLE_PAULI, _IDLE_LOSS = 4, 6  # indices into the eight [noise] multipliers


def decoder_name(
    decoder_type: str | None, envelope: str | None = None, label: str | None = None
) -> str:
    """Paper name of a decoder: ``Envelope-MLE``; a non-default envelope is appended
    (``Envelope-MLE (Remove Gates)``), and so is a label that is not the type name."""
    if decoder_type is None:
        return label or "?"
    name = DECODER_NAMES.get(decoder_type, decoder_type)
    if envelope == "remove_gates":
        name += f" ({ENVELOPE_NAMES['remove_gates']})"
    if label and label != decoder_type:
        name += f" [{label}]"
    return name


def decoder_color(decoder_type: str | None) -> str:
    return DECODER_COLORS.get(decoder_type or "", _FALLBACK_COLOR)


def decoder_linestyle(decoder_type: str | None) -> str:
    return DECODER_LINESTYLES.get(decoder_type or "", "-")


def code_key(variant: str, experiment: str, noise: Sequence[float] | None = None) -> str:
    """Display key of a code: the variant for memory experiments, else the experiment
    (``TELEPORTATION_NO_IDLING`` when ``noise`` has both idle multipliers at zero)."""
    if experiment in ("", "MEMORY"):
        return variant
    if (
        experiment == "TELEPORTATION"
        and noise is not None
        and len(noise) > _IDLE_LOSS
        and noise[_IDLE_PAULI] == 0.0
        and noise[_IDLE_LOSS] == 0.0
    ):
        return "TELEPORTATION_NO_IDLING"
    return experiment


def code_name(key: str) -> str:
    return CODE_NAMES.get(key, key)


def code_marker(key: str) -> str:
    return CODE_MARKERS.get(key, _FALLBACK_MARKER)


def code_color(key: str) -> str:
    """Colour of a code key in single-decoder figures (:data:`CODE_COLORS`)."""
    return CODE_COLORS.get(key, _FALLBACK_COLOR)


def code_dir(key: str) -> str:
    """Directory name of a code key (``MIDSWAP`` -> ``mid_swap``)."""
    return CODE_DIRS.get(key, key.lower())


def parse_composition(name: str | None) -> tuple[float, float] | None:
    """``"p0.3_l0.7"`` -> ``(0.3, 0.7)`` (Pauli share, loss share); None if not of that form."""
    if not name:
        return None
    match = _COMPOSITION.match(name)
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def composition_name(pauli: float, loss: float) -> str:
    """Inverse of :func:`parse_composition` for one-decimal shares (``p0.3_l0.7``)."""
    return f"p{_short(pauli)}_l{_short(loss)}"


def _short(x: float) -> str:
    text = f"{x:.6g}"
    return text if "." in text or "e" in text else f"{text}.0"


def loss_contribution(composition: str | None) -> float | None:
    """Loss share ``Y`` of a composition name (the "loss contribution" of the figures)."""
    parsed = parse_composition(composition)
    return parsed[1] if parsed is not None else None


def composition_label(composition: str | None, *, math_text: bool = True) -> str:
    """Short label of a composition: ``η = 0.7`` (the loss share)."""
    loss = loss_contribution(composition)
    if loss is None:
        return composition or ""
    value = f"{loss:g}"
    return rf"$\eta={value}$" if math_text else f"η = {value}"


def pauli_loss_composition(noise: Sequence[float]) -> str | None:
    """Composition of ``[noise]`` multipliers that follow the ``pauli_loss_mix`` convention
    (Pauli fields X, with 1e-8 for X = 0; loss, idle-loss and herald fields Y/2; X + Y = 1),
    else None."""
    if len(noise) != 8:
        return None
    pauli = [noise[i] for i in (0, 1, 2, 3)]
    if any(not math.isclose(v, pauli[0], rel_tol=1e-9) for v in pauli):
        return None
    x = 0.0 if pauli[0] <= 1e-6 else pauli[0]
    y = 1.0 - x
    loss_fields = (noise[5], noise[7])
    if any(not math.isclose(v, y / 2.0, rel_tol=1e-6, abs_tol=1e-12) for v in loss_fields):
        return None
    return composition_name(round(x, 6), round(y, 6))
