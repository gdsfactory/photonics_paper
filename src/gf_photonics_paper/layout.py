"""Layout helpers used by the paper that are not (yet) part of gdsfactory.

* :func:`collisions` finds waveguides of different instances that overlap.
* :func:`place_free` packs cells into the free space around existing structures
  (``gf.pack`` only opens new bins).
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import gdsfactory as gf
from klayout import db as kdb

__all__ = ["collisions", "place_free"]


def collisions(c: gf.Component, layer: str = "WG", skip: Iterable[str] = ()) -> kdb.Region:
    """Overlaps between sibling instances (and the own shapes) of every cell below ``c``.

    The result is in the coordinates of ``c``. Designed couplers keep a gap and
    therefore pass; ports may touch. Cells whose function name is in ``skip``
    are not checked inside (e.g. alignment marks that overlap by design).
    """
    skip = tuple(skip)
    li = gf.get_layer(layer)
    parts = [kdb.Region(c.shapes(li))] + [
        kdb.Region(i.cell.begin_shapes_rec(li)).transformed(i.cplx_trans) for i in c.insts
    ]
    errors = kdb.Region()
    for a, b in combinations(parts, 2):
        if a.bbox().overlaps(b.bbox()):
            errors += a & b
    for i in c.insts:  # recurse into the children
        if i.cell.function_name not in skip:
            errors += collisions(i.cell, layer, skip).transformed(i.cplx_trans)
    return errors.merged()


def place_free(c: gf.Component, cells: Iterable[gf.Component], spacing: float = 20,
               closing: float = 100) -> None:
    """Place ``cells``, largest first, at the lowest free spot between the structures of ``c``.

    The occupied space is the union of all shapes of ``c``, grown by 1 µm (so
    that thin waveguides survive the smoothing) and closed by ``closing``, so
    that gaps narrower than ``2 * closing`` (e.g. within a circuit) count as
    occupied. The possible centers of a cell are the free space minus the
    Minkowski sum of the occupied space with the cell box.
    """
    dbu = c.kcl.dbu
    s, d = round(spacing / dbu), round(closing / dbu)
    taken = kdb.Region()
    for layer in c.kcl.layer_indexes():
        taken += kdb.Region(c.begin_shapes_rec(layer))
    taken = taken.sized(round(1 / dbu)).smoothed(round(0.5 / dbu))
    taken = taken.sized(d).sized(-d)  # closing
    free = kdb.Region(c.ibbox()) - taken.sized(s)
    taken = kdb.Region(c.ibbox().enlarged(c.ibbox().width())) - free
    for cell in sorted(cells, key=lambda x: -x.ibbox().area()):
        w, h = cell.ibbox().width(), cell.ibbox().height()
        box = kdb.Box(-w // 2, -h // 2, w - w // 2, h - h // 2)
        spots = free - taken.minkowski_sum(box)  # possible centers
        p = min((p for poly in spots.each() for p in poly.each_point_hull()),
                key=lambda p: (p.y, p.x))
        ref = c << cell
        ref.center = (p.x * dbu, p.y * dbu)
        taken += kdb.Region(ref.ibbox()).sized(s)
