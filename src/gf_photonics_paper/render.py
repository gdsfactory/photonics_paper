"""Print-friendly rendering of gdsfactory components.

The paper shows every layout next to the code that produced it. For print we
want a white background, a tight crop around the geometry, semi-transparent
layers (so that overlapping layers stay visible), a scale bar and the
component's ports. This module draws a component with matplotlib using the
colours of the active PDK's layer views and registers the result as the
Jupyter representation of ``gf.Component`` (see :func:`use_paper_display`).
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from functools import cache
from typing import Any

import gdsfactory as gf
from klayout import db as kdb
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrow, PathPatch
from matplotlib.path import Path

__all__ = ["RenderSettings", "settings", "to_png", "show", "use_paper_display"]


@dataclass
class RenderSettings:
    """Global knobs for the paper renderer."""

    size: float | None = None
    """Image width in inches; ``None`` estimates the printed width (see below)."""
    pixels: int = 1600
    """Number of pixels along the image width."""
    margin: float = 0.05
    """Relative empty margin around the layout bounding box."""
    max_aspect: float = 3.2
    """Very elongated layouts are padded so they don't become slivers."""
    alpha: float = 0.55
    show_ports: bool = True
    max_ports: int = 6
    """Ports are only drawn for components with at most this many ports."""
    show_scale_bar: bool = True
    font_size: float = 6.5
    """Font size in points *as printed* (the image is sized to its print width)."""


settings = RenderSettings()


@cache
def _layer_styles(pdk_name: str) -> dict[tuple[int, int], tuple[Any, Any, int, bool]]:
    """Map (layer, datatype) -> (fill colour or None, edge colour, z-order, visible)."""
    from gdsfactory.technology import LayerViews

    pdk = gf.get_active_pdk()
    views = pdk.layer_views
    if not isinstance(views, LayerViews):
        views = LayerViews(filepath=views)
    styles: dict[tuple[int, int], tuple[Any, Any, int, bool]] = {}
    for z, view in enumerate(views.get_layer_views().values()):
        if view.layer is None:
            continue
        fill = _rgb(view.fill_color or view.frame_color)
        edge = _rgb(view.frame_color or view.fill_color)
        edge = tuple(0.65 * c for c in edge)  # darker outline reads better in print
        key = tuple(gf.get_layer_tuple(view.layer))
        hollow = str(view.hatch_pattern) == "hollow"
        styles[key] = (None if hollow else fill, edge, z, bool(view.visible))
    return styles


def _rgb(color: Any) -> tuple[float, float, float]:
    if color is None:
        return (0.5, 0.5, 0.5)
    if hasattr(color, "as_hex"):
        color = color.as_hex()
    return mcolors.to_rgb(str(color))


def _polygon_path(poly: Any, dbu: float) -> Path:
    verts: list[tuple[float, float]] = []
    codes: list[int] = []

    def ring(points: list[Any]) -> None:
        pts = [(p.x * dbu, p.y * dbu) for p in points]
        verts.extend(pts + [pts[0]])
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(pts) - 1) + [Path.CLOSEPOLY])

    ring(list(poly.each_point_hull()))
    for i in range(poly.holes()):
        ring(list(poly.each_point_hole(i)))
    return Path(verts, codes)


def _nice_length(span: float) -> float:
    """A 1-2-5 length of roughly a fifth of ``span``."""
    target = span / 5
    exp = 10 ** math.floor(math.log10(target))
    for m in (5, 2, 1):
        if m * exp <= target:
            return m * exp
    return exp


def _format_length(length: float) -> str:
    if length >= 1000:
        return f"{length / 1000:g} mm"
    if length < 1:
        return f"{length * 1000:g} nm"
    return f"{length:g} µm"


def _print_width(aspect: float) -> float:
    """Estimate how wide (in inches) the image will be printed in the paper.

    The Typst template (templates/gf-preprint/sbs.typ) shows images either next
    to their code (about 3 inches wide, at most about 3.3 inches tall) or, if
    they are very wide, below the code (full text width of 6.5 inches, at most
    5.5 cm tall). Sizing the figure to its print width keeps port labels and
    scale bars at the same printed font size in every figure.
    """
    if aspect >= 1.9:
        return min(6.4, 2.1 * aspect)
    return min(3.0, 3.3 * aspect)


def draw(component: gf.Component, ax: Any | None = None, **overrides: Any) -> Any:
    """Draw ``component`` into a matplotlib axes and return the figure."""
    s = RenderSettings(**{**settings.__dict__, **overrides})
    styles = _layer_styles(gf.get_active_pdk().name)
    dbu = component.kcl.dbu

    bbox = component.dbbox()
    x0, y0, x1, y1 = bbox.left, bbox.bottom, bbox.right, bbox.top
    w, h = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
    pad = s.margin * max(w, h)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    if s.show_scale_bar:  # leave room below the layout for the scale bar
        y0 -= 0.09 * (x1 - x0) if (x1 - x0) > (y1 - y0) else 0.06 * (y1 - y0)
    w, h = x1 - x0, y1 - y0
    # Pad elongated layouts so the aspect ratio stays within bounds.
    if w / h > s.max_aspect:
        extra = (w / s.max_aspect - h) / 2
        y0, y1 = y0 - extra, y1 + extra
    elif h / w > s.max_aspect:
        extra = (h / s.max_aspect - w) / 2
        x0, x1 = x0 - extra, x1 + extra
    w, h = x1 - x0, y1 - y0

    if ax is None:
        width = s.size or _print_width(w / h)
        fig = Figure(figsize=(width, width * h / w), dpi=s.pixels / width)
        ax = fig.add_axes((0, 0, 1, 1))
    else:
        fig = ax.figure
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")

    # Points per micrometre, used to scale line widths and arrows.
    fig_w_in = fig.get_size_inches()[0] * ax.get_position().width
    pt_per_um = fig_w_in * 72 / w

    polygons = {}
    layout = component.kcl.layout
    for index in layout.layer_indexes():
        info = layout.get_info(index)
        region = kdb.Region(component.kdb_cell.begin_shapes_rec(index))
        if not region.is_empty():
            polygons[(info.layer, info.datatype)] = list(region.merged().each())
    for layer, polys in sorted(polygons.items(), key=lambda kv: styles.get(kv[0], (0, 0, 999))[2]):
        fill, edge, z, visible = styles.get(tuple(layer), ("grey", "dimgrey", 999, True))
        if not visible or not polys:
            continue
        path = Path.make_compound_path(*[_polygon_path(p, dbu) for p in polys])
        ax.add_patch(
            PathPatch(path, facecolor="none" if fill is None else (*mcolors.to_rgb(fill), s.alpha),
                      edgecolor=edge,
                      linewidth=0.45, zorder=z)
        )

    span = max(w, h)
    centers = [p.center for p in component.ports]
    crowded = any(
        math.dist(a, b) < 0.08 * span for i, a in enumerate(centers) for b in centers[i + 1 :]
    )
    # ports collected by gf.grid / gf.pack are prefixed with an index ("0_o1");
    # they are internal to the arrangement and only clutter the picture
    collected = any(re.match(r"\d+_", p.name or "") for p in component.ports)
    if s.show_ports and len(component.ports) <= s.max_ports and not (crowded or collected):
        for port in component.ports:
            px, py = port.center
            angle = math.radians(port.orientation or 0)
            length = 9 / pt_per_um  # arrows are 9 pt long in print
            dx, dy = math.cos(angle) * length, math.sin(angle) * length
            color = "#b8860b" if port.port_type == "electrical" else "#1f4e9c"
            ax.add_patch(
                FancyArrow(px, py, dx, dy, width=0.18 * length, head_width=0.5 * length,
                           head_length=0.4 * length, length_includes_head=True,
                           color=color, zorder=10_000, linewidth=0, clip_on=False)
            )
            ha = "left" if dx > 1e-9 else "right" if dx < -1e-9 else "center"
            va = "bottom" if dy > 1e-9 else "top" if dy < -1e-9 else "center"
            off = 1.25
            ax.text(px + off * dx, py + off * dy, port.name, fontsize=s.font_size, ha=ha, va=va,
                    color=color, zorder=10_001, fontweight="bold", clip_on=False,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))

    if s.show_scale_bar:
        length = _nice_length(w)
        bx = x1 - 0.04 * w - length
        by = y0 + 0.04 * h
        ax.plot([bx, bx + length], [by, by], color="black", linewidth=1.2, solid_capstyle="butt",
                zorder=10_002)
        ax.text(bx + length / 2, by + 0.012 * h, _format_length(length), ha="center", va="bottom",
                fontsize=s.font_size, zorder=10_002)
    return fig


def to_png(component: gf.Component, **overrides: Any) -> bytes:
    """Render ``component`` to PNG bytes (keyword arguments override ``settings``)."""
    fig = draw(component, **overrides)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.dpi, facecolor="white", bbox_inches="tight",
                pad_inches=0.02)
    return buf.getvalue()


class _PNG:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def _repr_png_(self) -> bytes:
        return self.data


def show(component: gf.Component, **overrides: Any) -> _PNG:
    """Return a displayable image of ``component``."""
    return _PNG(to_png(component, **overrides))


def use_paper_display(**overrides: Any) -> None:
    """Display ``gf.Component`` objects with this renderer in Jupyter."""
    for key, value in overrides.items():
        setattr(settings, key, value)

    def _display(self: gf.Component) -> None:
        from IPython.display import Image, display

        display(Image(data=to_png(self)))

    gf.Component._ipython_display_ = _display  # type: ignore[method-assign]
