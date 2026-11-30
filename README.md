# GDSFactory: a pedagogical introduction to photonic integrated circuit design in Python

This repository contains the paper introducing [GDSFactory](https://github.com/gdsfactory/gdsfactory)
to the integrated-photonics community. The paper is a tutorial: it designs a small WDM
transceiver chip step by step, and every code example is printed next to its result.

| File | Content |
| --- | --- |
| `paper.md` | The paper (MyST Markdown). |
| `notebooks/transceiver.ipynb` | All code examples. Cells tagged with `#| label: case-...` are embedded in the paper. `notebooks/transceiver.py` is the same notebook in jupytext "percent" format (paired). |
| `notebooks/simulation.ipynb` | Advanced simulations (thermal tuning, CROW filter synthesis, time-domain link simulation and eye diagram with circulax); cells `#| label: sim-...`. Paired with `simulation.py`. |
| `src/gf_photonics_paper/` | Small helpers: print-friendly rendering of components (`render.py`) and conversion of cross-sections + layer stack into polygons for FEM solvers (`geometry.py`). |
| `templates/gf-preprint/` | Typst template (based on LaPreprint). `sbs.typ` lays out the code/result figures. |
| `util/side_by_side.mjs` | MyST plugin providing the `side-by-side` directive. |
| `references.bib` | Bibliography. |

## Requirements

* [uv](https://docs.astral.sh/uv/) (installs Python 3.13 and all Python dependencies, including `gdsfactory==9.51.0`)
* Node.js ≥ 20 and MyST: `npm install -g mystmd@1.14.0`
* [Typst](https://typst.app) ≥ 0.13 for the PDF

## Build

```bash
uv sync
uv run myst build --pdf --execute   # PDF -> exports/paper.pdf
uv run myst start --execute         # web version with the executable notebook
```

Each notebook executes in under two minutes on a laptop (`transceiver` ≈ 1 min, `simulation` ≈ 1.5 min). To run only the notebook:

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
* The Typst template places code and result side by side with equal heights. If a result is
  so wide that it would become tiny next to the code, it is placed below the code instead
  (see the comments in `templates/gf-preprint/sbs.typ`). No manual sizing is required.
* Components are displayed with the renderer in `src/gf_photonics_paper/render.py`
  (white background, ports as arrows, scale bar).
* Avoid printing and displaying in the same cell; use the cell tag `remove-stdout` if a
  library prints diagnostics.

## Note on the git submodules
`gdsfactory/` and `util/lapreprint-typst/` are leftovers from earlier drafts: the paper now
uses the released `gdsfactory==9.51.0` from PyPI and the template in `templates/gf-preprint/`.
Both submodules can be removed (`git rm gdsfactory util/lapreprint-typst`).
