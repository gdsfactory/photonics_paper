"""Helpers for the GDSFactory paper: print-friendly rendering, plots, meshing and layout."""

from .geometry import assign, fem_basis, xs_to_polygons
from .layout import collisions, place_free
from .plots import plot_eye, plot_field, plot_mode, plot_spectra
from .render import draw, settings, show, show_zoom, to_png, use_paper_display

__all__ = [
    "assign",
    "collisions",
    "draw",
    "fem_basis",
    "place_free",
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
