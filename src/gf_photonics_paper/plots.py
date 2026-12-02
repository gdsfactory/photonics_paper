"""Plot helpers for the paper.

The code examples of the paper focus on the physics. Axis labels, colour bars,
outlines and the folding of eye diagrams are taken care of by the helpers in
this module. Every helper returns a displayable PNG with ``kind = "plot"`` in
its metadata (see :func:`gf_photonics_paper.render.figure_to_png`), so that the
Typst template typesets plots without a panel frame.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from .render import PNG, figure_to_png

__all__ = ["plot_eye", "plot_field", "plot_mode", "plot_spectra"]

FIGSIZE = (2.3, 1.7)  # inches, the printed size next to code (never enlarged)
DPI = 400
# Okabe-Ito colours (colour-blind safe): blue, orange, green, pink, black, ...
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#000000", "#D55E00", "#56B4E9"]
STYLE = {"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7,
         "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "axes.linewidth": 0.6, "lines.linewidth": 1.1, "grid.color": "#DDDDDD",
         "grid.linewidth": 0.5, "axes.prop_cycle": matplotlib.cycler(color=OKABE_ITO)}


def _styled(fn: Callable[..., PNG]) -> Callable[..., PNG]:
    """Run a plot helper with the print style of the paper."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> PNG:
        with matplotlib.rc_context(STYLE):
            return fn(*args, **kwargs)

    return wrapper


def _figure(size: tuple[float, float] = FIGSIZE) -> tuple[Figure, Any]:
    fig = Figure(figsize=size, dpi=DPI, layout="constrained")
    ax = fig.add_subplot()
    ax.grid(True)
    return fig, ax


def _done(fig: Figure) -> PNG:
    return PNG(figure_to_png(fig, kind="plot"))


def _colorbar(fig: Figure, ax: Any, mappable: Any, label: str) -> None:
    """Colour bar with exactly the height of the axes."""
    # an inset (in axes coordinates) keeps its place when savefig crops the figure
    cax = ax.inset_axes((1.04, 0, 0.04, 1))
    fig.colorbar(mappable, cax=cax, label=label)


def _outline(ax: Any, mesh: Any, parts: Iterable[str]) -> None:
    for part in parts:
        mesh.restrict(part).draw(ax=ax, boundaries_only=True, color="white", linewidth=0.6)


def _material_parts(mesh: Any) -> list[str]:
    """Mesh regions to outline: everything except background and boundaries."""
    skip = ("clad", "box", "sink", "gmsh")
    return [k for k in mesh.subdomains if not k.startswith(skip)]


@_styled
def plot_mode(mode: Any, *, xlim=(-0.8, 0.8), ylim=(-0.35, 0.55)) -> PNG:
    """|Ex| of a femwell mode, with the material outlines in white."""
    fig, ax = _figure((2.4, 1.75))
    mode.plot_component("E", "x", part="abs", ax=ax, boundaries=False)
    field = ax.collections[0]
    field.set_cmap("magma")
    _outline(ax, mode.basis.mesh, _material_parts(mode.basis.mesh))
    ax.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x (µm)", ylabel="z (µm)", title="")
    ax.grid(False)
    _colorbar(fig, ax, field, "|Ex| (a.u.)")
    return _done(fig)


@_styled
def plot_field(basis: Any, values: Any, label: str = "", *, width: float | None = None) -> PNG:
    """A scalar field (e.g. a temperature rise) on a scikit-fem basis."""
    fig, ax = _figure((2.4, 1.25))
    basis.plot(values, ax=ax, shading="gouraud", cmap="magma")
    field = ax.collections[0]
    _outline(ax, basis.mesh, _material_parts(basis.mesh))
    p = basis.mesh.p
    xlim = (-width / 2, width / 2) if width else (p[0].min(), p[0].max())
    ax.set(xlim=xlim, ylim=(p[1].min(), p[1].max()), aspect="equal",
           xlabel="x (µm)", ylabel="z (µm)")
    ax.grid(False)
    _colorbar(fig, ax, field, label)
    return _done(fig)


@_styled
def plot_spectra(wl: Any, curves: Mapping[str, Any], *, db: bool = False,
                 detuning: bool = False) -> PNG:
    """Transmission spectra over wavelength (or detuning) given in µm.

    ``db=True`` plots in dB, ``detuning=True`` labels the axis as detuning
    and centers the plot. A curve called "target" is drawn dotted.
    """
    fig, ax = _figure()
    x = np.asarray(wl) * 1e3  # nm
    for label, y in curves.items():
        y = np.asarray(y)
        y = 10 * np.log10(np.maximum(y, 1e-12)) if db else y
        ax.plot(x, y, "k:" if label == "target" else "-", label=label)
    ax.set(xlabel="detuning (nm)" if detuning else "wavelength (nm)",
           ylabel="transmission (dB)" if db else "transmission")
    if db:
        ax.set_ylim(-40, 1)
    if detuning:
        m = min(-x.min(), x.max())
        ax.set_xlim(-m, m)
    if len(curves) > 1:  # one row above the axes, clear of the curves
        fig.legend(ncols=len(curves), frameon=False, loc="outside upper center",
                   handlelength=1.2, handletextpad=0.4, columnspacing=0.9)
    return _done(fig)


@_styled
def plot_eye(v: Any, samples_per_ui: int, *, skip_ui: int = 16) -> PNG:
    """Fold a waveform into two-UI windows at the clock phase that opens the eye widest."""
    v = np.asarray(v)
    n = 2 * samples_per_ui + 1

    def fold(shift: int) -> np.ndarray:
        starts = range(skip_ui * samples_per_ui + shift, len(v) - n, samples_per_ui)
        return np.array([v[s:s + n] for s in starts])

    def opening(traces: np.ndarray) -> float:
        mid = traces[:, samples_per_ui]
        thr = 0.5 * (mid.min() + mid.max())
        return float(mid[mid > thr].min() - mid[mid <= thr].max())

    traces = fold(max(range(samples_per_ui), key=lambda s: opening(fold(s))))
    fig, ax = _figure()
    t = np.arange(n) / samples_per_ui
    ax.plot(t, traces.T, color="C0", alpha=0.12, lw=0.8)
    # eye height: arrow between the inner edges of the two levels at the centre
    mid = traces[:, samples_per_ui]
    thr = 0.5 * (mid.min() + mid.max())
    lo, hi = mid[mid <= thr].max(), mid[mid > thr].min()
    ax.annotate("", (1, lo), (1, hi), arrowprops=dict(arrowstyle="<->", lw=0.8, color="black",
                                                       shrinkA=0, shrinkB=0))
    ax.text(1.04, 0.5 * (lo + hi), f"{hi - lo:.1f} mV", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set(xlabel="time (UI)", ylabel="received voltage (mV)")
    return _done(fig)
