# GDSFactory: a pedagogical introduction to photonic integrated circuit design in Python

This repository contains the paper introducing [GDSFactory](https://github.com/gdsfactory/gdsfactory)
to the integrated-photonics community. The paper is a tutorial: it designs a small WDM
transceiver chip step by step, and every code example is printed next to its result.

| File | Content |
| --- | --- |
| `paper.md` | The paper (MyST Markdown). |
| `notebooks/transceiver.ipynb` | All code examples. Cells tagged with `#| label: case-...` are embedded in the paper. `notebooks/transceiver.py` is the same notebook in jupytext "percent" format (paired). |
| `src/gf_photonics_paper/` | Small helpers: print-friendly rendering of components (`render.py`), plot helpers (`plots.py`), conversion of cross-sections + layer stack into polygons and meshes for FEM solvers (`geometry.py`) and layout helpers not (yet) in GDSFactory, `collisions` and `place_free` (`layout.py`). PNGs carry a `gfmeta` text chunk (figure kind, scale-bar label position) read by the Typst template. |
| `templates/gf-preprint/` | Typst template (based on LaPreprint). `sbs.typ` lays out the code/result figures. |
| `util/side_by_side.mjs` | MyST plugin providing the `side-by-side` directive. |
| `references.bib` | Bibliography. |

## Requirements

* [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and all Python dependencies, including `gdsfactory==10.0.0rc1`)
* Node.js ≥ 20 and MyST: `npm install -g mystmd@1.14.0`
* [Typst](https://typst.app) ≥ 0.13 for the PDF

## Build

```bash
uv sync
uv run myst build --pdf --execute   # PDF -> exports/paper.pdf
uv run myst start --execute         # web version with the executable notebook
```

The notebook executes in about two minutes on a laptop. To run only the notebook:

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/transceiver.ipynb --output /tmp/out.ipynb
```

After editing a `notebooks/*.py` file, re-sync the notebook with
`uv run jupytext --sync notebooks/<name>.py`. When running notebook code as a plain
script, set `MPLBACKEND=Agg` so that `plt.show()` does not open (blocking) windows;
the notebooks themselves use the inline backend.

## Writing code examples for the paper

* Keep code lines ≤ 58 characters and cells ≤ ~35 lines.
* A cell becomes a figure via `:::{side-by-side} #<label>` in `paper.md`; the figure label is `fig-<label>`.
* The Typst template places code and result side by side. The longest code line sets the
  width of the result column, so long lines shrink the result. Layouts listed in
  `use_paper_display(wide=...)` are placed below the code instead (see the comments in
  `templates/gf-preprint/sbs.typ`). No manual sizing is required.
* Components are displayed with the renderer in `src/gf_photonics_paper/render.py`
  (white background, ports as arrows, scale bar).
* Avoid printing and displaying in the same cell; use the cell tag `remove-stdout` if a
  library prints diagnostics.

## Note on the git submodules
`gdsfactory/` and `util/lapreprint-typst/` are leftovers from earlier drafts: the paper now
uses `gdsfactory==10.0.0rc1` from PyPI and the template in `templates/gf-preprint/`.
Both submodules can be removed (`git rm gdsfactory util/lapreprint-typst`).
