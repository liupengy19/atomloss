"""Static qubit layout of surface-code patches.

Coordinates (y grows downwards, unit spacing):

- data qubits at ``(2i+1, 2j+1)``, ``i, j in [0, d)``, row-major (y outer, x inner);
- planar Z ancillas at ``(2i, 2j)`` for ``j in [0, d]``, ``i in [1, d-1]``, ``i+j`` odd (weight-2 Z
  checks on the top and bottom edges), then X ancillas for ``j in [1, d-1]``, ``i in [0, d]``,
  ``i+j`` even (weight-2 X checks on the left and right edges);
- toric Z/X ancillas on the full ``d x d`` grid ``(2i, 2j)``; data offsets wrap modulo ``2d``;
- METEOR "R" ancillas (boundary teleportation targets) after the X ancillas, sorted by ``(x, y)``.

A patch's local qubit order is data, Z, X, R. Patch ``p`` occupies global indices
``[p * n, (p + 1) * n)`` and its qubits carry the coordinates ``(x, y, p, 0)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType

from atomloss.config.enums import (
    BOTTOM_LEFT,
    BOTTOM_RIGHT,
    TOP_LEFT,
    TOP_RIGHT,
    Basis,
    Side,
)

type Coord = tuple[int, int]
type Offset = tuple[int, int]

# Support order of a stabilizer (and of final-round detectors): TL, TR, BL, BR.
SUPPORT_ORDER: tuple[Offset, ...] = (TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT)


class Lattice(Enum):
    PLANAR = "planar"
    TORIC = "toric"


class Role(Enum):
    """Qubit role inside a patch. RZ/RX are METEOR R ancillas (Z-/X-type boundary teleporters)."""

    DATA = "data"
    Z = "z"
    X = "x"
    RZ = "rz"
    RX = "rx"

    @property
    def is_r(self) -> bool:
        return self is Role.RZ or self is Role.RX


@dataclass(frozen=True, slots=True)
class Sel:
    """A qubit selection inside a patch: a role, plus the swap-layer offset for R ancillas."""

    role: Role
    offset: Offset | None = None

    def __post_init__(self) -> None:
        if self.role.is_r != (self.offset is not None):
            raise ValueError(f"{self.role} selection needs an offset iff it is an R role")


def is_z_colored(coord: Coord) -> bool:
    """Checkerboard colour of an ancilla position: Z checks where ``x/2 + y/2`` is odd."""
    return ((coord[0] // 2) + (coord[1] // 2)) % 2 == 1


@dataclass(frozen=True, slots=True, eq=False)
class PatchGeometry:
    """Immutable lookup tables of one patch (local qubit indices)."""

    d: int
    lattice: Lattice
    coords: tuple[Coord, ...]  # local index -> (x, y)
    roles: tuple[Role, ...]  # local index -> role
    data: tuple[int, ...]
    z: tuple[int, ...]
    x: tuple[int, ...]
    r: tuple[int, ...]  # all R ancillas, sorted by coordinate
    r_by_offset: Mapping[Offset, tuple[int, ...]]  # R ancillas used with a swap-layer offset
    index: Mapping[Coord, int]  # (x, y) -> local index
    boundaries: tuple[frozenset[Side], ...]  # local index -> boundary sides (data qubits only)

    @property
    def num_qubits(self) -> int:
        return len(self.coords)

    def partner(self, anc: int, offset: Offset) -> int:
        """Local index of the data qubit at ``anc + offset`` (wrapped on a torus), or -1."""
        x, y = self.coords[anc]
        return self._data_at(x + offset[0], y + offset[1])

    def _data_at(self, x: int, y: int) -> int:
        if self.lattice is Lattice.TORIC:
            n = 2 * self.d
            x, y = x % n, y % n
        q = self.index.get((x, y), -1)
        return q if q >= 0 and self.roles[q] is Role.DATA else -1

    def supported(self, anc: int) -> tuple[int, ...]:
        """Data qubits of the stabilizer at ``anc`` in TL, TR, BL, BR order."""
        found = (self.partner(anc, o) for o in SUPPORT_ORDER)
        return tuple(q for q in found if q >= 0)

    def logical(self, basis: Basis) -> tuple[int, ...]:
        """Logical representative: X along the top data row, Z along the left data column."""
        d = self.d
        if basis is Basis.X:
            return tuple(self.data[i] for i in range(d))
        return tuple(self.data[i * d] for i in range(d))

    def select(self, sel: Sel) -> tuple[int, ...]:
        match sel.role:
            case Role.DATA:
                return self.data
            case Role.Z:
                return self.z
            case Role.X:
                return self.x
            case _:
                assert sel.offset is not None
                kind = sel.role
                return tuple(q for q in self.r_by_offset[sel.offset] if self.roles[q] is kind)

    def pairs(self, sel: Sel, offset: Offset, data_control: bool) -> tuple[int, ...]:
        """Flat local CX/SWAP targets ``[c0, t0, c1, t1, ...]`` between ``sel`` and its data partners.

        Planar Z/X ancillas without a partner at ``offset`` (weight-2 boundary checks) are skipped.
        Every other ancilla must have one; an unmatched partner is an error.
        """
        if sel.role is Role.DATA:
            raise ValueError("pairs() selects ancillas, not data qubits")
        if sel.role.is_r and offset != sel.offset:
            raise ValueError(f"R ancillas placed for offset {sel.offset} used with offset {offset}")
        out: list[int] = []
        for anc in self.select(sel):
            data = self.partner(anc, offset)
            if data < 0:
                if sel.role.is_r or self.lattice is Lattice.TORIC:
                    raise ValueError(
                        f"ancilla {self.coords[anc]} ({sel.role.value}) has no data partner at "
                        f"offset {offset}"
                    )
                continue
            out.extend((data, anc) if data_control else (anc, data))
        return tuple(out)


def _planar_ancillas(d: int) -> tuple[list[Coord], list[Coord]]:
    z = [(2 * i, 2 * j) for j in range(d + 1) for i in range(1, d) if (i + j) % 2 == 1]
    x = [(2 * i, 2 * j) for j in range(1, d) for i in range(d + 1) if (i + j) % 2 == 0]
    return z, x


def _toric_ancillas(d: int) -> tuple[list[Coord], list[Coord]]:
    z = [(2 * i, 2 * j) for j in range(d) for i in range(d) if (i + j) % 2 == 1]
    x = [(2 * i, 2 * j) for j in range(d) for i in range(d) if (i + j) % 2 == 0]
    return z, x


@lru_cache(maxsize=256)
def _geometry(d: int, lattice: Lattice, r_offsets: tuple[Offset, ...]) -> PatchGeometry:
    if lattice is Lattice.TORIC:
        if d < 2 or d % 2:
            raise ValueError(f"the rotated toric code needs an even distance d >= 2, got d={d}")
        if r_offsets:
            raise ValueError("toric patches have no boundary (R) ancillas")
        z_coords, x_coords = _toric_ancillas(d)
    else:
        if d < 3:
            raise ValueError(f"planar patches need distance d >= 3, got d={d}")
        z_coords, x_coords = _planar_ancillas(d)
    data_coords = [(2 * i + 1, 2 * j + 1) for j in range(d) for i in range(d)]

    # R ancillas: for each swap-layer offset o, every data qubit q without an X/Z ancilla at q - o
    # gets an R ancilla there (it is the data partner of no ordinary ancilla in that layer).
    existing = set(z_coords) | set(x_coords)
    r_sets: dict[Offset, set[Coord]] = {}
    for o in r_offsets:
        r_sets[o] = {
            (qx - o[0], qy - o[1])
            for qx, qy in data_coords
            if (qx - o[0], qy - o[1]) not in existing
        }
    r_coords = sorted(set().union(*r_sets.values())) if r_sets else []

    coords = (*data_coords, *z_coords, *x_coords, *r_coords)
    roles = (
        *(Role.DATA for _ in data_coords),
        *(Role.Z for _ in z_coords),
        *(Role.X for _ in x_coords),
        *(Role.RZ if is_z_colored(c) else Role.RX for c in r_coords),
    )
    index = {c: i for i, c in enumerate(coords)}
    if len(index) != len(coords):
        raise AssertionError("duplicate qubit coordinates")
    n_data, n_z, n_x = len(data_coords), len(z_coords), len(x_coords)
    offset_r = n_data + n_z + n_x
    r_by_offset = {o: tuple(sorted(index[c] for c in cs)) for o, cs in r_sets.items()}

    boundaries: list[frozenset[Side]] = []
    for c, role in zip(coords, roles, strict=True):
        if role is not Role.DATA or lattice is Lattice.TORIC:
            boundaries.append(frozenset())
            continue
        x, y = c
        sides = set()
        if y == 1:
            sides.add(Side.UP)
        if y == 2 * d - 1:
            sides.add(Side.DOWN)
        if x == 1:
            sides.add(Side.LEFT)
        if x == 2 * d - 1:
            sides.add(Side.RIGHT)
        boundaries.append(frozenset(sides))

    geom = PatchGeometry(
        d=d,
        lattice=lattice,
        coords=coords,
        roles=roles,
        data=tuple(range(n_data)),
        z=tuple(range(n_data, n_data + n_z)),
        x=tuple(range(n_data + n_z, offset_r)),
        r=tuple(range(offset_r, len(coords))),
        r_by_offset=MappingProxyType(r_by_offset),
        index=MappingProxyType(index),
        boundaries=tuple(boundaries),
    )
    if lattice is Lattice.TORIC and any(len(geom.supported(a)) != 4 for a in geom.z + geom.x):
        raise AssertionError("toric stabilizers must have weight 4")
    return geom


def patch_geometry(d: int, lattice: Lattice, r_offsets: Iterable[Offset] = ()) -> PatchGeometry:
    """Geometry of one patch; ``r_offsets`` are the swap-layer offsets that need R ancillas."""
    return _geometry(d, lattice, tuple(sorted(set(r_offsets))))


@dataclass(frozen=True, slots=True, eq=False)
class Layout:
    """``num_patches`` identical patches placed side by side (global index = p * n + local)."""

    patch: PatchGeometry
    num_patches: int

    @property
    def num_qubits(self) -> int:
        return self.num_patches * self.patch.num_qubits

    def coords(self) -> list[tuple[int, int, int, int]]:
        """``(x, y, px, py)`` of every qubit in index order."""
        return [(x, y, p, 0) for p in range(self.num_patches) for x, y in self.patch.coords]

    def glob(self, patch: int, local: int) -> int:
        return patch * self.patch.num_qubits + local

    def _lift(self, patch: int, local: Sequence[int]) -> list[int]:
        base = patch * self.patch.num_qubits
        return [base + q for q in local]

    def qubits(self, sels: Sequence[Sel], patches: Sequence[int]) -> list[int]:
        """Qubits of ``sels`` in each patch (patch outer, selection inner)."""
        out: list[int] = []
        for p in patches:
            for sel in sels:
                out.extend(self._lift(p, self.patch.select(sel)))
        return out

    def pairs(
        self, sel: Sel, offset: Offset, data_control: bool, patches: Sequence[int]
    ) -> list[int]:
        out: list[int] = []
        for p in patches:
            out.extend(self._lift(p, self.patch.pairs(sel, offset, data_control)))
        return out

    def data(self, patch: int) -> list[int]:
        return self._lift(patch, self.patch.data)

    def logical(self, patch: int, basis: Basis) -> list[int]:
        return self._lift(patch, self.patch.logical(basis))

    def loss_mask(
        self, *, loss_on_data: bool, loss_on_ancilla: bool, excluded: frozenset[Side]
    ) -> list[bool]:
        """Per qubit: may ``I_ERROR[loss]`` be applied to it (ablation filters)."""
        local = [
            not (b & excluded) and (loss_on_data if role is Role.DATA else loss_on_ancilla)
            for role, b in zip(self.patch.roles, self.patch.boundaries, strict=True)
        ]
        return local * self.num_patches
