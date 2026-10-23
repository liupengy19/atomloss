"""Surface-code variants as data.

Every variant runs four CNOT layers per syndrome-extraction round. They differ only in

- the lattice (planar or toric),
- where the shuttling swap sits: none (ROTATED), right after layer 0 (mid-swap: the ancilla and
  its layer-0 partner are in a swap-symmetric state, so the swap is logically trivial), or in
  layer 3 (end swap: the layer-3 CNOT is reversed, the atoms are swapped, the old data atom is
  measured and an ideal reversed CNOT applies the Pauli-frame correction),
- whether unpaired data qubits of the swap layer are refreshed by boundary teleportation onto
  extra R ancillas (METEOR family).

The round template that turns this data into physical operations is in ``schedule.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from atomloss.circuits.layout import Lattice, Offset, PatchGeometry, patch_geometry
from atomloss.circuits.orders import layer_offset, order_cycle
from atomloss.config.enums import Order, Variant


@dataclass(frozen=True, slots=True)
class VariantSpec:
    variant: Variant
    lattice: Lattice
    swap_layer: int | None  # None: no shuttling; 0: mid-swap; 3: end swap
    boundary_teleport: bool  # METEOR family

    def __post_init__(self) -> None:
        if self.swap_layer not in (None, 0, 3):
            raise ValueError(f"unsupported swap layer {self.swap_layer}")
        if self.boundary_teleport and self.swap_layer is None:
            raise ValueError("boundary teleportation needs a swap layer")

    def r_offset(self, x: Order, z: Order) -> Offset | None:
        """Swap-layer offset of a round with orders (x, z) when R ancillas are used, else None."""
        if not self.boundary_teleport:
            return None
        assert self.swap_layer is not None
        return layer_offset(x, z, self.swap_layer)

    def geometry(self, d: int, x_order: Sequence[Order], z_order: Sequence[Order]) -> PatchGeometry:
        """Patch geometry with the R ancillas needed by every order pair of the round cycle."""
        offsets = {self.r_offset(x, z) for x, z in order_cycle(x_order, z_order)}
        return patch_geometry(d, self.lattice, (o for o in offsets if o is not None))


VARIANTS: dict[Variant, VariantSpec] = {
    Variant.ROTATED: VariantSpec(Variant.ROTATED, Lattice.PLANAR, None, False),
    Variant.SWAP: VariantSpec(Variant.SWAP, Lattice.PLANAR, 3, False),
    Variant.MIDSWAP: VariantSpec(Variant.MIDSWAP, Lattice.PLANAR, 0, False),
    Variant.METEOR: VariantSpec(Variant.METEOR, Lattice.PLANAR, 0, True),
    Variant.METEORSWAP: VariantSpec(Variant.METEORSWAP, Lattice.PLANAR, 3, True),
    Variant.TORIC_MIDSWAP: VariantSpec(Variant.TORIC_MIDSWAP, Lattice.TORIC, 0, False),
}
