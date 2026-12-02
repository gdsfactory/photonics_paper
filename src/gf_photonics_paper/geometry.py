"""Turn a gdsfactory cross-section into 2D polygons for FEM solvers.

The lateral geometry (widths, offsets) comes from the ``CrossSection``; the
vertical geometry (z-position, thickness, material) comes from the PDK's
``LayerStack``. This is a small, dependency-free version of what
``gplugins.meshwell`` does for full components.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any

import gdsfactory as gf
import shapely
from gdsfactory.technology import LayerStack

__all__ = ["assign", "fem_basis", "xs_to_polygons"]


def _base_layer_name(level_layer: object) -> str:
    """'((WG - DEEP_ETCH) - SHALLOW_ETCH)' -> 'WG'."""
    return re.findall(r"[A-Za-z0-9_]+", str(level_layer))[0]


def xs_to_polygons(
    cross_section: gf.CrossSection | str,
    layer_stack: LayerStack,
    xspan: float = 4.0,
    zspan: tuple[float, float] = (-1.0, 1.5),
    box: str = "sio2",
    clad: str = "sio2",
) -> tuple[OrderedDict[str, shapely.Polygon], dict[str, str]]:
    """Return ``(polygons, materials)`` of a waveguide cross-section.

    Polygons are ordered by priority (first wins where they overlap), as
    expected by ``femwell.mesh.mesh_from_OrderedDict``.

    Args:
        cross_section: the cross-section (or its name in the active PDK).
        layer_stack: provides z-position, thickness and material per layer.
        xspan: width of the simulation domain in µm.
        zspan: (bottom, top) of the simulation domain in µm.
        box: material below z=0 (buried oxide).
        clad: material above z=0 (cladding).
    """
    xs = gf.get_cross_section(cross_section)
    levels = {}
    for name, level in layer_stack.layers.items():
        if level.thickness > 0:
            levels.setdefault(_base_layer_name(level.layer), (name, level))

    polygons: OrderedDict[str, shapely.Polygon] = OrderedDict()
    materials: dict[str, str] = {}
    config = xs.kcl.get_extrude_config(xs)
    hidden = config.hidden if config else ()  # e.g. a port-only core
    for i, section in enumerate(xs.get_sections()):  # absolute bounds
        if i in hidden:
            continue
        layer_name = section.layer.name  # a kdb.LayerInfo
        if layer_name not in levels:
            continue
        level_name, level = levels[layer_name]
        x0, x1 = section.section_min, section.section_max
        z0 = level.zmin
        key = f"{level_name}_{i}"
        polygons[key] = shapely.box(x0, z0, x1, z0 + level.thickness)
        materials[key] = level.material or "unknown"

    # thicker (core) layers first so that thin slabs do not override them
    order = sorted(polygons, key=lambda k: -polygons[k].bounds[3])
    polygons = OrderedDict((k, polygons[k]) for k in order)
    polygons["clad"] = shapely.box(-xspan / 2, 0, xspan / 2, zspan[1])
    polygons["box"] = shapely.box(-xspan / 2, zspan[0], xspan / 2, 0)
    materials.update(clad=clad, box=box)
    return polygons, materials


def fem_basis(shapes: dict, fine: str | None = "core", res: float = 0.01,
              dist: float = 0.4, max_res: float = 0.3) -> Any:
    """Mesh ``shapes`` with femwell/gmsh and return a piecewise-constant basis.

    Regions whose name starts with ``fine`` are meshed with ``res`` (µm) up to a
    distance ``dist`` from their boundary; elsewhere the mesh grows to ``max_res``.
    """
    from femwell.mesh import mesh_from_OrderedDict
    from skfem import Basis, ElementTriP0
    from skfem.io.meshio import from_meshio

    refine = {k: {"resolution": res, "distance": dist}
              for k in shapes if fine and k.startswith(fine)}
    mesh = from_meshio(mesh_from_OrderedDict(OrderedDict(shapes), refine,
                                             default_resolution_max=max_res))
    return Basis(mesh, ElementTriP0())


def assign(basis: Any, material: dict[str, str], values: dict[str, float]) -> Any:
    """A material property (e.g. permittivity) on ``basis``, region by region."""
    field = basis.zeros()
    for region, mat in material.items():
        field[basis.get_dofs(elements=region)] = values[mat]
    return field
