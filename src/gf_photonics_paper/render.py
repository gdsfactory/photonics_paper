"""Print-friendly rendering of gdsfactory components.

The paper shows every layout next to the code that produced it. For print we
want a white background, a tight crop around the geometry, semi-transparent
layers (so that overlapping layers stay visible), a scale bar and the
component's ports. This module draws a component with matplotlib using the
colours of the active PDK's layer views and registers the result as the
Jupyter representation of ``gf.Component`` (see :func:`use_paper_display`).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import gdsfactory as gf
from klayout import db as kdb
import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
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
    margin: float = 0.03
    """Relative empty margin around the layout bounding box."""
    max_aspect: float = 4.5
    """Very elongated layouts are padded so they don't become slivers."""
    alpha: float = 0.55
    show_ports: bool = True
    max_ports: int = 6
    """Ports are only drawn for components with at most this many ports."""
    show_scale_bar: bool = True
    font_size: float = 6.5
    """Font size in points *as printed* (the image is sized to its print width)."""
    rotate: dict[str, float] = field(default_factory=dict)
    """PCell function name -> angle (degrees). Long, flat cells are drawn rotated so that
    they fit next to their code instead of below it."""
    wide: tuple[str, ...] = ()
    """PCell function names whose layouts are placed below their code, at full width."""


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
    # error markers: yellow with a black outline, on top (high contrast on any layer)
    marker = tuple(gf.get_layer_tuple("DRC_MARKER"))
    styles[marker] = ((0.95, 0.72, 0.0), (0.0, 0.0, 0.0), 10_000, True)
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


def _print_width(aspect: float, wide: bool = False) -> float:
    """Estimate how wide (in inches) the image will be printed in the paper.

    The Typst template (templates/gf-preprint/sbs.typ) shows images next to
    their code (about 3 inches wide, at most about 3.3 inches tall) or, if
    marked ``wide``, below the code (full text width of 6.5 inches, at most
    6.5 cm tall). Sizing the figure to its print width keeps line widths the
    same in every figure.
    """
    if wide:
        return min(6.4, 2.5 * aspect)
    return min(3.0, 3.3 * aspect)


def draw(component: gf.Component, ax: Any | None = None, **overrides: Any) -> Any:
    """Draw ``component`` into a matplotlib axes and return the figure."""
    s = RenderSettings(**{**settings.__dict__, **overrides})
    name = component.function_name or component.name
    angle = s.rotate.get(name)
    wide = name in s.wide
    if angle:
        rotated = gf.Component()
        ref = rotated.add_ref(component)
        ref.rotate(angle)
        rotated.add_ports(ref.ports)
        component = rotated
    styles = _layer_styles(gf.get_active_pdk().name)
    dbu = component.kcl.dbu

    bbox = component.dbbox()
    x0, y0, x1, y1 = bbox.left, bbox.bottom, bbox.right, bbox.top
    w, h = max(x1 - x0, 1e-3), max(y1 - y0, 1e-3)
    pad = s.margin * max(w, h)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    strip = 0.0
    if s.show_scale_bar:  # leave about 16 pt (printed) below the layout for the bar
        width_in = s.size or _print_width((x1 - x0) / (y1 - y0), wide)
        strip = 16 * (x1 - x0) / (72 * width_in)
        y0 -= strip
    w, h = x1 - x0, y1 - y0
    # Pad elongated layouts so the aspect ratio stays within bounds.
    if w / h > s.max_aspect:
        extra = (w / s.max_aspect - h) / 2
        y0, y1 = y0 - extra, y1 + extra
    elif h / w > s.max_aspect:
        extra = (h / s.max_aspect - w) / 2
        x0, x1 = x0 - extra, x1 + extra
    w, h = x1 - x0, y1 - y0
    # For print, the image is cropped to the layout (without the space for the
    # scale bar), and the Typst template adds the room for the annotations.
    crop = (x0, y0 + strip, x1, y1)

    if ax is None:
        width = s.size or _print_width(w / h, wide)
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
                      linewidth=0.6, zorder=z)
        )

    # Port arrows, port names and the scale bar are drawn here for the notebook
    # view. For print they are left out of the PNG and typeset by the Typst
    # template at a fixed size instead (see figure_to_png).
    overlay = _Overlay(ax, crop)
    fig._gf_overlay = overlay  # type: ignore[attr-defined]
    fig._gf_wide = wide  # type: ignore[attr-defined]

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
            arrow = ax.add_patch(
                FancyArrow(px, py, dx, dy, width=0.18 * length, head_width=0.5 * length,
                           head_length=0.4 * length, length_includes_head=True,
                           color=color, zorder=10_000, linewidth=0, clip_on=False)
            )
            ha = "left" if dx > 1e-9 else "right" if dx < -1e-9 else "center"
            va = "bottom" if dy > 1e-9 else "top" if dy < -1e-9 else "center"
            off = 1.25
            text = ax.text(px + off * dx, py + off * dy, port.name, fontsize=s.font_size, ha=ha,
                           va=va, color=color, zorder=10_001, fontweight="bold", clip_on=False,
                           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
            overlay.artists += [arrow, text]
            overlay.ports.append({"name": port.name, "x": px, "y": py, "color": color,
                                  "dx": round(math.cos(angle), 6), "dy": round(math.sin(angle), 6)})

    if s.show_scale_bar:
        length = _nice_length(w)
        bx = x1 - 0.04 * w - length
        by = y0 + 0.02 * h
        (bar,) = ax.plot([bx, bx + length], [by, by], color="black", linewidth=1.2,
                         solid_capstyle="butt", zorder=9_000)
        label = ax.text(bx + length / 2, by + 0.012 * h, _format_length(length), ha="center",
                        va="bottom", fontsize=s.font_size, zorder=9_000,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        overlay.artists += [bar, label]
        overlay.scalebar = {"label": label.get_text(), "x0": bx, "x1": bx + length, "y": by}
    return fig


@dataclass
class _Overlay:
    """Annotations of a layout that the Typst template typesets for print."""

    ax: Any
    crop: tuple[float, float, float, float]
    """Part of the axes (data coordinates) that is shown in print."""
    artists: list[Any] = field(default_factory=list)
    ports: list[dict[str, Any]] = field(default_factory=list)
    scalebar: dict[str, Any] | None = None

    def meta(self, tight: Any, dpi: float) -> dict[str, Any]:
        """Positions as fractions of the cropped image (y from the top)."""

        def frac(x: float, y: float) -> tuple[float, float]:
            px, py = self.ax.transData.transform((x, y))
            return (round((px / dpi - tight.x0) / tight.width, 5),
                    round((tight.y1 - py / dpi) / tight.height, 5))

        meta: dict[str, Any] = {}
        if self.ports:
            meta["ports"] = []
            for p in self.ports:
                x, y = frac(p["x"], p["y"])
                meta["ports"].append({**p, "x": x, "y": y})
        if self.scalebar is not None:
            sb = self.scalebar
            x0, y = frac(sb["x0"], sb["y"])
            x1, _ = frac(sb["x1"], sb["y"])
            meta["scalebar"] = {"label": sb["label"], "x0": x0, "x1": x1, "y": y}
        return meta

    def bbox(self, dpi: float) -> Any:
        """The print crop in inches (for ``savefig(bbox_inches=...)``)."""
        x0, y0, x1, y1 = self.crop
        (a, b), (c, d) = self.ax.transData.transform([(x0, y0), (x1, y1)])
        return Bbox.from_extents(a / dpi, b / dpi, c / dpi, d / dpi)


def figure_to_png(fig: Any, kind: str = "layout", pad_inches: float = 0.02,
                  typeset: bool = True, wide: bool = False) -> bytes:
    """Save a matplotlib figure as a tightly cropped PNG with paper metadata.

    The PNG gets a ``gfmeta`` text chunk (JSON) with the figure ``kind``
    ("layout" or "plot"). With ``typeset=True``, port arrows, port names and
    the scale bar of a layout are left out of the image, the image is cropped
    to the layout, and the positions of the annotations (as fractions of the
    image, y from the top) are stored in the metadata instead. The Typst
    template typesets them at the same size in every figure.
    """
    canvas = FigureCanvasAgg(fig)
    canvas.draw()  # runs the (constrained) layout before measuring
    renderer = canvas.get_renderer()
    tight = fig.get_tightbbox(renderer).padded(pad_inches)  # including the annotations
    meta: dict[str, Any] = {"kind": kind}
    if wide or getattr(fig, "_gf_wide", False):  # placed below the code, full width
        meta["wide"] = True
    overlay = getattr(fig, "_gf_overlay", None)
    hidden = []
    if typeset and overlay is not None:
        tight = overlay.bbox(fig.dpi)
        meta.update(overlay.meta(tight, fig.dpi))
        hidden = [a for a in overlay.artists if a.get_visible()]
    for a in hidden:
        a.set_visible(False)
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=fig.dpi, facecolor="white", bbox_inches=tight)
    finally:
        for a in hidden:
            a.set_visible(True)
    # opaque RGB: an (unused) alpha channel shows as a grey tint in some PDF viewers
    from PIL import Image, PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("gfmeta", json.dumps(meta))
    out = io.BytesIO()
    buf.seek(0)
    img = Image.open(buf)
    img.convert("RGB").save(out, format="PNG", pnginfo=info, optimize=True,
                            dpi=img.info.get("dpi", (fig.dpi, fig.dpi)))
    return out.getvalue()


def to_png(component: gf.Component, typeset: bool = True, **overrides: Any) -> bytes:
    """Render ``component`` to PNG bytes (keyword arguments override ``settings``)."""
    return figure_to_png(draw(component, **overrides), kind="layout", typeset=typeset)


class PNG:
    """A PNG for print, optionally with an annotated version for the notebook.

    MyST prefers ``image/png`` for the PDF, while Jupyter shows ``text/html``
    if present. The notebook thus shows ``html`` (raster annotations) and the
    paper the PNG (annotations typeset by Typst).
    """

    def __init__(self, data: bytes, html: bytes | None = None) -> None:
        self.data = data
        self.html = html

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, Any]:
        bundle: dict[str, Any] = {"image/png": base64.b64encode(self.data).decode()}
        if self.html is not None:
            b64 = base64.b64encode(self.html).decode()
            bundle["text/html"] = f'<img src="data:image/png;base64,{b64}"/>'
        return bundle


def show(component: gf.Component, **overrides: Any) -> PNG:
    """Return a displayable image of ``component``."""
    fig = draw(component, **overrides)
    return PNG(figure_to_png(fig, typeset=True), figure_to_png(fig, typeset=False))


def show_zoom(component: gf.Component, center: tuple[float, float], size: float,
              inset: float = 0.22, width: float = 3.0) -> PNG:
    """Show ``component`` with a magnified square of ``size`` around ``center``.

    The magnified view is an inset in the top left corner, a fraction ``inset``
    of the image width wide, and is connected to the marked square. The image
    is sized to its print width (``width`` in inches), so the labels need not
    be typeset by the template.
    """
    x, y = center
    box = kdb.DBox(x - size / 2, y - size / 2, x + size / 2, y + size / 2)
    detail = gf.Component()
    layout = component.kcl.layout
    region = kdb.Region(box.to_itype(component.kcl.dbu))
    for index in layout.layer_indexes():
        shapes = kdb.Region(component.kdb_cell.begin_shapes_rec(index)) & region
        if not shapes.is_empty():
            detail.kdb_cell.shapes(index).insert(shapes)

    fig = draw(component, size=width, show_ports=False)
    ax = fig.axes[0]
    w_in, h_in = fig.get_size_inches()
    h = inset * w_in / h_in  # square inset, as a fraction of the height
    axins = ax.inset_axes((0, 1 - h, inset, h), zorder=50_000)  # above the layout
    draw(detail, ax=axins, show_ports=False, show_scale_bar=False, margin=0)
    axins.set_axis_on()
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_linewidth(0.6)
    ax.indicate_inset_zoom(axins, edgecolor="black", linewidth=0.6, alpha=1)
    return PNG(figure_to_png(fig, kind="layout", typeset=False))


def use_paper_display(**overrides: Any) -> None:
    """Display ``gf.Component`` objects with this renderer in Jupyter."""
    for key, value in overrides.items():
        setattr(settings, key, value)

    def _display(self: gf.Component) -> None:
        from IPython.display import display

        display(show(self))

    gf.Component._ipython_display_ = _display  # type: ignore[method-assign]
