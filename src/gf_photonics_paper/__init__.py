"""Helpers for the GDSFactory paper: print-friendly rendering, plots and meshing."""

from .geometry import xs_to_polygons
from .plots import plot_eye, plot_field, plot_mode, plot_spectra
from .render import draw, settings, show, show_zoom, to_png, use_paper_display

__all__ = [
    "draw",
    "plot_eye",
    "plot_field",
    "plot_mode",
    "plot_spectra",
    "settings",
    "show",
    "show_zoom",
    "to_png",
    "use_paper_display",
    "xs_to_polygons",
]
