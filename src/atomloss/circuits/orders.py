"""Stabilizer CNOT orders: per-round selection and swap-layer offsets.

Round ``r`` uses ``x_order[r % len(x_order)]`` and ``z_order[r % len(z_order)]``; the
initialization block always uses ``[0]``. Layer ``k`` of an order pairs each ancilla with the data
qubit at ``ancilla + order.offsets[k]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import lcm

from atomloss.circuits.layout import Offset
from atomloss.config.enums import Order


def round_orders(x_order: Sequence[Order], z_order: Sequence[Order], r: int) -> tuple[Order, Order]:
    """(X order, Z order) of syndrome-extraction round ``r``."""
    if not x_order or not z_order:
        raise ValueError("x_order and z_order must be non-empty")
    return x_order[r % len(x_order)], z_order[r % len(z_order)]


def order_cycle(
    x_order: Sequence[Order], z_order: Sequence[Order]
) -> tuple[tuple[Order, Order], ...]:
    """All distinct (X, Z) order pairs of one period of the round schedule."""
    if not x_order or not z_order:
        raise ValueError("x_order and z_order must be non-empty")
    n = lcm(len(x_order), len(z_order))
    return tuple(dict.fromkeys(round_orders(x_order, z_order, r) for r in range(n)))


def layer_offset(x: Order, z: Order, layer: int) -> Offset:
    """The common data offset of X and Z ancillas in ``layer``.

    Boundary teleportation (METEOR variants) pairs the data qubits that no ordinary ancilla touches
    in the swap layer; that set is only well defined when both orders use the same offset there.
    """
    ox, oz = x.offsets[layer], z.offsets[layer]
    if ox != oz:
        raise ValueError(
            f"orders {x.name}/{z.name} use different offsets in layer {layer} ({ox} vs {oz}); "
            "boundary teleportation needs a common swap-layer offset"
        )
    return ox
