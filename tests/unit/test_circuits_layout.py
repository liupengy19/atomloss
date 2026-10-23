"""Patch geometry, orders and the variant registry."""

from __future__ import annotations

import pytest

from atomloss.circuits.layout import Lattice, Layout, Role, Sel, is_z_colored, patch_geometry
from atomloss.circuits.orders import layer_offset, order_cycle, round_orders
from atomloss.circuits.variants import VARIANTS
from atomloss.config.enums import (
    BOTTOM_RIGHT,
    TOP_LEFT,
    TOP_RIGHT,
    Basis,
    Order,
    Side,
    Variant,
)

N0, N3, Z0, Z3 = Order.N0, Order.N3, Order.Z0, Order.Z3


def coords(geom, idx):
    return [geom.coords[q] for q in idx]


def test_planar_d3_indexing():
    g = patch_geometry(3, Lattice.PLANAR)
    assert g.num_qubits == 17
    assert coords(g, g.data) == [
        (1, 1),
        (3, 1),
        (5, 1),
        (1, 3),
        (3, 3),
        (5, 3),
        (1, 5),
        (3, 5),
        (5, 5),
    ]
    assert coords(g, g.z) == [(2, 0), (4, 2), (2, 4), (4, 6)]
    assert coords(g, g.x) == [(2, 2), (6, 2), (0, 4), (4, 4)]
    assert g.z == (9, 10, 11, 12)
    assert g.x == (13, 14, 15, 16)
    assert g.r == ()


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_planar_counts_and_supports(d):
    g = patch_geometry(d, Lattice.PLANAR)
    assert len(g.data) == d * d
    assert len(g.z) == len(g.x) == (d * d - 1) // 2
    weights = sorted(len(g.supported(a)) for a in g.z + g.x)
    assert weights.count(2) == 2 * (d - 1)
    assert weights.count(4) == (d - 1) ** 2
    # Weight-2 Z checks on top/bottom, weight-2 X checks on left/right.
    for a in g.z:
        if len(g.supported(a)) == 2:
            assert g.coords[a][1] in (0, 2 * d)
    for a in g.x:
        if len(g.supported(a)) == 2:
            assert g.coords[a][0] in (0, 2 * d)


def test_supported_order_and_logicals():
    g = patch_geometry(3, Lattice.PLANAR)
    a = g.index[(4, 2)]  # bulk Z check
    assert coords(g, g.supported(a)) == [(3, 1), (5, 1), (3, 3), (5, 3)]
    assert coords(g, g.supported(g.index[(2, 0)])) == [(1, 1), (3, 1)]
    assert coords(g, g.logical(Basis.X)) == [(1, 1), (3, 1), (5, 1)]
    assert coords(g, g.logical(Basis.Z)) == [(1, 1), (1, 3), (1, 5)]


def test_boundaries():
    g = patch_geometry(3, Lattice.PLANAR)
    b = {g.coords[q]: g.boundaries[q] for q in g.data}
    assert b[(1, 1)] == {Side.UP, Side.LEFT}
    assert b[(3, 3)] == frozenset()
    assert b[(5, 5)] == {Side.DOWN, Side.RIGHT}
    assert b[(3, 5)] == {Side.DOWN}
    assert all(g.boundaries[a] == frozenset() for a in g.z + g.x)


def test_toric_geometry():
    g = patch_geometry(4, Lattice.TORIC)
    assert len(g.data) == 16 and len(g.z) + len(g.x) == 16
    assert all(len(g.supported(a)) == 4 for a in g.z + g.x)
    assert all(g.boundaries[q] == frozenset() for q in g.data)
    a = g.index[(0, 0)]
    assert coords(g, g.supported(a)) == [(7, 7), (1, 7), (7, 1), (1, 1)]
    with pytest.raises(ValueError, match="even distance"):
        patch_geometry(3, Lattice.TORIC)


def test_meteor_r_ancillas():
    # METEOR (layer-0 offset TL): R at data + (1, 1), bottom row and right column.
    g = patch_geometry(3, Lattice.PLANAR, [TOP_LEFT])
    assert g.num_qubits == 20
    assert coords(g, g.r) == [(2, 6), (6, 4), (6, 6)]
    assert [g.roles[q] for q in g.r] == [Role.RX, Role.RZ, Role.RX]
    g5 = patch_geometry(5, Lattice.PLANAR, [TOP_LEFT])
    rz = {g5.coords[q] for q in g5.r if g5.roles[q] is Role.RZ}
    rx = {g5.coords[q] for q in g5.r if g5.roles[q] is Role.RX}
    assert rx == {(2, 10), (6, 10), (10, 10)}
    assert rz == {(10, 4), (10, 8)}
    # METEORSWAP (layer-3 offset BR): R at data - (1, 1), top row and left column.
    gs = patch_geometry(3, Lattice.PLANAR, [BOTTOM_RIGHT])
    assert coords(gs, gs.r) == [(0, 0), (0, 2), (4, 0)]
    assert [gs.roles[q] for q in gs.r] == [Role.RX, Role.RZ, Role.RX]


@pytest.mark.parametrize("d", [3, 5, 7])
@pytest.mark.parametrize("offset", [TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT])
def test_r_ancillas_cover_unpaired_data(d, offset):
    """Every data qubit is touched exactly once in the swap layer: by an X/Z or an R ancilla."""
    g = patch_geometry(d, Lattice.PLANAR, [offset])
    touched: list[int] = []
    for role in (Role.Z, Role.X):
        touched += g.pairs(Sel(role), offset, True)[0::2]
    for role in (Role.RZ, Role.RX):
        touched += g.pairs(Sel(role, offset), offset, True)[0::2]
    assert sorted(touched) == list(g.data)
    assert len(g.r_by_offset[offset]) == d
    for q in g.r:
        assert (g.roles[q] is Role.RZ) == is_z_colored(g.coords[q])


def test_r_union_for_alternating_offsets():
    g = patch_geometry(3, Lattice.PLANAR, [TOP_LEFT, BOTTOM_RIGHT])
    assert len(g.r) == 6
    assert coords(g, g.r) == sorted(coords(g, g.r))
    assert set(g.r_by_offset[TOP_LEFT]).isdisjoint(g.r_by_offset[BOTTOM_RIGHT])


def test_unmatched_partner_raises():
    g = patch_geometry(3, Lattice.PLANAR, [TOP_LEFT])
    with pytest.raises(ValueError, match="used with offset"):
        g.pairs(Sel(Role.RX, TOP_LEFT), BOTTOM_RIGHT, False)
    with pytest.raises(ValueError):
        Sel(Role.RX)
    with pytest.raises(ValueError):
        Sel(Role.Z, TOP_LEFT)


def test_pairs_direction_and_boundary_skip():
    g = patch_geometry(3, Lattice.PLANAR)
    # Z ancillas, data control, layer TL: (2,0) has no TL partner and is skipped.
    pairs = g.pairs(Sel(Role.Z), TOP_LEFT, True)
    assert [(g.coords[c], g.coords[t]) for c, t in zip(pairs[0::2], pairs[1::2], strict=True)] == [
        ((3, 1), (4, 2)),
        ((1, 3), (2, 4)),
        ((3, 5), (4, 6)),
    ]
    xp = g.pairs(Sel(Role.X), TOP_LEFT, False)
    assert g.roles[xp[0]] is Role.X and g.roles[xp[1]] is Role.DATA


def test_layout_global_indices_and_loss_mask():
    lay = Layout(patch_geometry(3, Lattice.PLANAR), 2)
    assert lay.num_qubits == 34
    assert lay.coords()[17] == (1, 1, 1, 0)
    assert lay.data(1)[0] == 17
    assert lay.qubits([Sel(Role.Z), Sel(Role.X)], [0, 1])[:5] == [9, 10, 11, 12, 13]
    mask = lay.loss_mask(loss_on_data=False, loss_on_ancilla=True, excluded=frozenset())
    assert mask[:9] == [False] * 9 and all(mask[9:17]) and mask[17:26] == [False] * 9
    mask = lay.loss_mask(loss_on_data=True, loss_on_ancilla=True, excluded=frozenset({Side.UP}))
    assert mask[:3] == [False] * 3 and all(mask[3:17])


def test_round_orders_and_cycle():
    assert round_orders([N0, N3], [Z0], 3) == (N3, Z0)
    assert order_cycle([N0, N3], [Z0, Z3]) == ((N0, Z0), (N3, Z3))
    assert len(order_cycle([N0, N3, Order.N1], [Z0, Z3])) == 6
    with pytest.raises(ValueError):
        round_orders([], [Z0], 0)


def test_layer_offset():
    assert layer_offset(N0, Z0, 0) == TOP_LEFT
    assert layer_offset(N0, Z0, 3) == BOTTOM_RIGHT
    assert layer_offset(N3, Z3, 0) == BOTTOM_RIGHT
    with pytest.raises(ValueError, match="different offsets"):
        layer_offset(Order.N1, Z0, 0)


def test_order_reversal_property():
    assert N3.offsets == tuple(reversed(N0.offsets))
    assert Z3.offsets == tuple(reversed(Z0.offsets))


def test_variant_registry():
    assert set(VARIANTS) == set(Variant)
    swap_layers = {v: s.swap_layer for v, s in VARIANTS.items()}
    assert swap_layers == {
        Variant.ROTATED: None,
        Variant.SWAP: 3,
        Variant.MIDSWAP: 0,
        Variant.METEOR: 0,
        Variant.METEORSWAP: 3,
        Variant.TORIC_MIDSWAP: 0,
    }
    assert {v for v, s in VARIANTS.items() if s.boundary_teleport} == {
        Variant.METEOR,
        Variant.METEORSWAP,
    }
    assert VARIANTS[Variant.TORIC_MIDSWAP].lattice is Lattice.TORIC


def test_variant_geometry_r_sets():
    meteor, mswap = VARIANTS[Variant.METEOR], VARIANTS[Variant.METEORSWAP]
    assert len(meteor.geometry(3, [N0], [Z0]).r) == 3
    assert len(meteor.geometry(3, [N0, N3], [Z0, Z3]).r) == 6
    assert len(mswap.geometry(5, [N0], [Z0]).r) == 5
    assert VARIANTS[Variant.MIDSWAP].geometry(3, [N0, N3], [Z0, Z3]).r == ()
    with pytest.raises(ValueError, match="different offsets"):
        meteor.geometry(3, [Order.N1], [Z0])
