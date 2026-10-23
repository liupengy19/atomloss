"""atomloss.circuits: surface-code loss circuits.

``atomloss.circuits.spec`` stays importable without numpy/stim (it is used by ``atomloss.config``);
the heavy entry points are loaded lazily.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# atomloss.config (stdlib only) imports atomloss.circuits.spec, which imports atomloss.config.enums:
# load the config package first so that importing circuits.spec on its own cannot hit the cycle.
import atomloss.config  # noqa: F401

if TYPE_CHECKING:
    from atomloss.circuits.build import build_circuit
    from atomloss.circuits.bundle import CircuitBundle, exact_text, filter_circuit
    from atomloss.circuits.spec import CircuitSpec, NoiseRates

__all__ = [
    "CircuitBundle",
    "CircuitSpec",
    "NoiseRates",
    "build_circuit",
    "exact_text",
    "filter_circuit",
]

_LAZY = {
    "build_circuit": "atomloss.circuits.build",
    "CircuitBundle": "atomloss.circuits.bundle",
    "filter_circuit": "atomloss.circuits.bundle",
    "exact_text": "atomloss.circuits.bundle",
    "CircuitSpec": "atomloss.circuits.spec",
    "NoiseRates": "atomloss.circuits.spec",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
