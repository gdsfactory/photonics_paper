"""Helpers for the GDSFactory paper: print-friendly rendering and meshing."""

from .geometry import xs_to_polygons
from .render import draw, settings, show, to_png, use_paper_display

__all__ = ["draw", "settings", "show", "to_png", "use_paper_display", "xs_to_polygons"]
