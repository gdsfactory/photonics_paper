# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Case study: a WDM silicon-photonic transceiver
#
# This notebook contains every code example of the paper
# *GDSFactory: a pedagogical introduction to photonic chip design in Python*.
# The cells tagged with a `label` are embedded, together with their output,
# in the paper. Run it top to bottom; it executes in about a minute on a
# laptop.
#
# The first (untagged) cell only configures the notebook: it silences
# warnings and makes components render as static, print-friendly images
# (white background, ports drawn as arrows, scale bar). Without it, Jupyter
# shows gdsfactory's default KLayout-based rendering.

# %%
import os
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("KFACTORY_LOGFILTER_LEVEL", "CRITICAL")
warnings.filterwarnings("ignore")

# %matplotlib inline

import matplotlib.pyplot as plt  # noqa: E402

from gf_photonics_paper import use_paper_display  # noqa: E402

import kfactory as kf  # noqa: E402

kf.config.logfilter.level = "CRITICAL"  # keep the notebook output clean
use_paper_display()
plt.rcParams.update({  # one style for all plots, sized for print
    "figure.figsize": (3.0, 2.3), "figure.dpi": 400, "font.size": 7,
    "axes.grid": True, "grid.alpha": 0.3, "figure.constrained_layout.use": True,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "image.cmap": "magma",
})

# %% [markdown]
# ## 1. Mask layout
# ### 1.1 Polygons
# One half of a strip-to-slot mode converter, drawn as a bare polygon.

# %%
#| label: case-polygon
import gdsfactory as gf
from gdsfactory.gpdk import PDK

PDK.activate()  # the generic process design kit

# strip width, slot width, slot gap, length in µm
w_I, w_II, g, L = 0.5, 0.8, 0.1, 3.0

# an empty component (a GDS cell with extras)
c = gf.Component()
c.add_polygon(
    [(0, 0), (L, 0), (L, (w_II - g) / 2), (0, w_I)],
    layer="WG",  # layer name defined by the PDK
)
c  # render the layout inline

# %% [markdown]
# ### 1.2 Reusing library components

# %%
#| label: case-reuse
# instantiate a parametric cell from the library
offset = 0.75 * w_II + 0.25 * g
taper = gf.components.taper(
    length=L,
    width1=2 * (offset - g - w_I),
    width2=(w_II - g) / 2,
)
ref = c << taper  # add a *reference* to c
ref.movey(offset)  # references can be transformed
c

# %% [markdown]
# ### 1.3 Cross-sections

# %%
#| label: case-xs
w_rail = (w_II - g) / 2  # width of a single rail
xs_slot = gf.CrossSection(sections=(
    # hidden core section: defines the ports
    gf.Section(width=w_II, layer="WG", hidden=True,
               port_names=("o1", "o2")),
    # the two silicon rails left and right of the slot
    gf.Section(width=w_rail, layer="WG",
               offset=+(w_rail + g) / 2),
    gf.Section(width=w_rail, layer="WG",
               offset=-(w_rail + g) / 2),
))

# extrude a path (straight + Euler bend) along it
path = gf.path.straight(2) + gf.path.euler(radius=3)
gf.path.extrude(path, cross_section=xs_slot)

# %% [markdown]
# ### 1.4 Parametric cells (PCells) and ports

# %%
#| label: case-pcell
@gf.cell  # caches the result and names the cell
def strip_to_slot(
    w_I: float = 0.5, w_II: float = 0.8,
    g: float = 0.1, L: float = 3.0,
) -> gf.Component:
    c = gf.Component()
    c.add_polygon(
        [(0, 0), (L, 0), (L, (w_II - g) / 2), (0, w_I)],
        layer="WG",
    )
    offset = 0.75 * w_II + 0.25 * g
    t = gf.components.taper(length=L,
        width1=2 * (offset - g - w_I),
        width2=(w_II - g) / 2)
    c.add_ref(t).movey(offset)

    # ports: position, direction, width, cross-section
    c.add_port("o1", center=(0, w_I / 2), width=w_I,
               orientation=180, cross_section="strip")
    c.add_port("o2", center=(L, w_II / 2), width=w_II,
               orientation=0, cross_section=xs_slot)
    return c

strip_to_slot()

# %% [markdown]
# Ports carry everything needed to connect components:

# %%
strip_to_slot().pprint_ports()

# %% [markdown]
# ### 1.5 Connecting components by their ports

# %%
#| label: case-connect
# slot + thin silicon slabs below the rails, reaching
# outwards to the electrodes (the slot stays open)
xs_pm = xs_slot.append_sections(sections=tuple(
    gf.Section(width=1.8, offset=s * (w_II / 4 + 0.9),
               layer="SLAB90") for s in (-1, 1)))

@gf.cell
def eo_phase_shifter(length: float = 100.0,
                     cross_section=None) -> gf.Component:
    c = gf.Component()
    slot = c << gf.components.straight(
        length=length, cross_section=xs_pm)
    s2s_in = c << strip_to_slot()
    s2s_out = c << strip_to_slot()
    # move & rotate references until ports meet
    s2s_in.connect("o2", slot.ports["o1"])
    s2s_out.connect("o2", slot.ports["o2"], mirror=True)
    # expose the outer ports of the converters
    c.add_port("o1", port=s2s_in.ports["o1"])
    c.add_port("o2", port=s2s_out.ports["o1"])
    return c

eo_phase_shifter(length=10)

# %% [markdown]
# ### 1.6 Hierarchy: a Mach-Zehnder modulator

# %%
#| label: case-mzm
@gf.cell
def mzm(length: float = 300, gap: float = 4,
        w_gnd: float = 20) -> gf.Component:
    c = gf.Component()
    # generic MZI, with our phase shifter in both arms
    mzi = c << gf.components.mzi(
        delta_length=0, length_x=length, length_y=0,
        straight_x_top=eo_phase_shifter,
        straight_x_bot=eo_phase_shifter,
        add_optical_ports_arms=True,
        auto_rename_ports=False)
    y = mzi.ports["top_o1"].y - mzi.ports["in_o1"].y

    # ground-signal-ground electrodes, again a
    # cross-section; the signal line carries ports
    off = y + gap / 2 + w_gnd / 2
    xs_gsg = gf.CrossSection(sections=(
        gf.Section(width=2 * y - gap, layer="M3",
                   port_names=("e1", "e2"),
                   port_types=("electrical",) * 2),
        gf.Section(width=w_gnd, offset=+off, layer="M3"),
        gf.Section(width=w_gnd, offset=-off, layer="M3"),
    ))
    gsg = c << gf.components.straight(
        length, cross_section=xs_gsg)
    gsg.center = (mzi.x, mzi.ports["in_o1"].y)

    c.add_port("o1", port=mzi.ports["in_o1"])
    c.add_port("o2", port=mzi.ports["ou_o1"])
    c.add_port("e1", port=gsg.ports["e1"])
    return c

mzm()

# %% [markdown]
# ### 1.7 Routing
# A bank of add-drop ring filters that splits the incoming light into
# wavelength channels (the drop ports are turned north).

# %%
#| label: case-demux
@gf.cell
def wdm_demux(n: int = 4, dl: float = 0.06,
              gap: float = 0.2,
              pitch: float = 40) -> gf.Component:
    """Bus waveguide with n add-drop ring filters."""
    c = gf.Component()
    previous = None
    for i in range(n):
        # longer ring -> red-shifted resonance
        ring = c << gf.components.ring_double(
            gap=gap, length_x=1 + i * dl)
        ring.x = i * pitch
        bend = c << gf.components.bend_euler()
        bend.connect("o1", ring.ports["o3"], mirror=True)
        c.add_port(f"d{i + 1}", port=bend.ports["o2"])
        if previous is None:
            c.add_port("o1", port=ring.ports["o1"])
        else:  # waveguide from previous ring to this one
            gf.routing.route_single(
                c, previous.ports["o2"], ring.ports["o1"],
                cross_section="strip")
        previous = ring
    c.add_port("o2", port=previous.ports["o2"])
    return c

wdm_demux()

# %% [markdown]
# The transmitter lane: demultiplexer, four modulators and a multiplexer,
# connected by bundles of automatically routed waveguides.

# %%
#| label: case-bundle
@gf.cell
def tx_lane(n: int = 4) -> gf.Component:
    c = gf.Component()
    demux = c << wdm_demux(n=n)
    mux = c << wdm_demux(n=n)
    mux.mirror_x()  # light now flows from d1..dn to o1
    mods = [c << mzm() for _ in range(n)]
    for i, m in enumerate(mods):
        m.xmin = demux.xmax + 60
        m.ymin = demux.ymax + 40 + i * 110
    mux.xmin = mods[0].xmax + 60

    channels = [f"d{i + 1}" for i in range(n)]
    gf.routing.route_bundle(c,
        [demux.ports[ch] for ch in channels],
        [m.ports["o1"] for m in mods],
        cross_section="strip", sort_ports=True)
    gf.routing.route_bundle(c,
        [m.ports["o2"] for m in mods],
        [mux.ports[ch] for ch in channels],
        cross_section="strip", sort_ports=True)

    c.add_port("o1", port=demux.ports["o1"])
    c.add_port("o2", port=mux.ports["o1"])
    for i, m in enumerate(mods):
        c.add_port(f"e{i + 1}", port=m.ports["e1"])
    return c

tx_lane()

# %% [markdown]
# The receiver lane: the same demultiplexer feeds germanium photodiodes
# whose electrical ports are routed to probe pads.

# %%
#| label: case-electrical
@gf.cell
def rx_lane(n: int = 4) -> gf.Component:
    c = gf.Component()
    demux = c << wdm_demux(n=n)
    ge_pd = gf.components.ge_detector_straight_si_contacts
    pd_ports = []
    for i in range(n):
        pd = c << ge_pd()
        pd.connect("o1", demux.ports[f"d{i + 1}"])
        pd_ports += [pd.ports["top"], pd.ports["bot"]]

    pads = c << gf.components.pad_array(
        columns=2 * n, column_pitch=110,
        port_orientation=270)
    pads.center = (demux.x, demux.ymax + 300)
    gf.routing.route_bundle_electrical(
        c, pd_ports, list(pads.ports),
        cross_section="metal_routing", sort_ports=True)

    c.add_port("o1", port=demux.ports["o1"])
    c.add_port("o2", port=demux.ports["o2"])
    return c

rx_lane()

# %% [markdown]
# ### 1.8 Describing circuits in YAML
# The same transmitter lane, written as a netlist with placements and routes.
# PCells defined in Python are made available to YAML by registering them
# with the active PDK.

# %%
#| label: case-yaml
PDK.register_cells(mzm=mzm, wdm_demux=wdm_demux)

lane = gf.read.from_yaml("""
name: tx_lane_yaml
instances:
  demux: {component: wdm_demux, settings: {n: 2}}
  mux: {component: wdm_demux, settings: {n: 2}}
  mzm1: {component: mzm}
  mzm2: {component: mzm}
placements:
  mzm1: {port: o1, x: 120, y: 80}
  mzm2: {port: o1, x: 120, y: 190}
  mux: {mirror: true, rotation: 180, x: 560}
routes:
  to_modulators:
    links:
      demux,d1: mzm2,o1
      demux,d2: mzm1,o1
  to_mux:
    links:
      mzm1,o2: mux,d2
      mzm2,o2: mux,d1
ports:
  o1: demux,o1
  o2: mux,o1
""")
lane

# %% [markdown]
# ## 2. Regression tests
# Rev. 2 of the converter: to build a second device, a designer lengthens the
# default taper of `strip_to_slot` from 3 µm to 5 µm (everything else is
# unchanged). Defined here, but not yet used.

# %%
import pathlib
import tempfile

workdir = pathlib.Path(tempfile.mkdtemp())  # scratch directory for GDS files


@gf.cell
def strip_to_slot_rev2(
    w_I: float = 0.5, w_II: float = 0.8,
    g: float = 0.1, L: float = 5.0,  # Rev. 2: L = 5 µm
) -> gf.Component:
    c = gf.Component()
    c.add_polygon(
        [(0, 0), (L, 0), (L, (w_II - g) / 2), (0, w_I)],
        layer="WG",
    )
    offset = 0.75 * w_II + 0.25 * g
    t = gf.components.taper(length=L,
        width1=2 * (offset - g - w_I), width2=(w_II - g) / 2)
    c.add_ref(t).movey(offset)
    c.add_port("o1", center=(0, w_I / 2), width=w_I,
               orientation=180, cross_section="strip")
    c.add_port("o2", center=(L, w_II / 2), width=w_II,
               orientation=0, cross_section=xs_slot)
    return c


strip_to_slot_rev1 = strip_to_slot

# %% tags=["remove-stdout"]
#| label: case-regression
# Rev. 1 was taped out: store its layout as reference
ref_gds = eo_phase_shifter(length=2).write_gds(
    workdir / "ref.gds")

strip_to_slot = strip_to_slot_rev2  # switch to Rev. 2
gf.clear_cache()  # forget cells built with Rev. 1
run_gds = eo_phase_shifter(length=2).write_gds(
    workdir / "run.gds")

# compare: layout diff + XOR on every layer
result = gf.diff(ref_gds, run_gds,
                 out_file=workdir / "diff.gds")
assert result  # True: the layout has changed

# old (top), new (middle) and their XOR (bottom)
xor = gf.import_gds(workdir / "diff.gds", cellname="_xor")
old, new = gf.import_gds(ref_gds), gf.import_gds(run_gds)
gf.grid([xor, new, old], shape=(3, 1), spacing=(1, 1))

# %% [markdown]
# Restore Rev. 1 for the rest of the notebook.

# %%
strip_to_slot = strip_to_slot_rev1
gf.clear_cache()

# %% [markdown]
# ## 3. Simulation
# ### 3.1 Mode solving: geometry from the cross-section and the layer stack

# %%
#| label: case-mode
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0
from skfem.io.meshio import from_meshio
from gf_photonics_paper import xs_to_polygons

# lateral geometry from the cross-section,
# heights and materials from the PDK layer stack
shapes, material = xs_to_polygons(
    xs_pm, PDK.layer_stack, clad="polymer")
mesh = from_meshio(mesh_from_OrderedDict(shapes,
    {k: {"resolution": 0.01, "distance": 0.4}
     for k in shapes if k.startswith("core")},
    default_resolution_max=0.1))

basis = Basis(mesh, ElementTriP0())
n = {"si": 3.48, "sio2": 1.44, "polymer": 1.7}
eps = basis.zeros()
for name in shapes:
    dofs = basis.get_dofs(elements=name)
    eps[dofs] = n[material[name]] ** 2
mode = compute_modes(basis, eps, wavelength=1.55,
                     num_modes=1)[0]
# share of the mode in the polymer (incl. the slot)
gamma = mode.calculate_confinement_factor("clad").real

fig, ax = plt.subplots(figsize=(3.0, 1.9))
mode.plot_component("E", "x", part="abs", ax=ax)
field = ax.collections[0]
field.set_cmap("magma")
fig.colorbar(field, shrink=0.7, label="|Ex| (a.u.)")
ax.set(xlim=(-1, 1), ylim=(-0.3, 0.5), xlabel="x (µm)",
       ylabel="z (µm)", aspect="equal",
       title=f"n_eff = {mode.n_eff.real:.3f}, "
             f"Γ_polymer = {gamma:.2f}")
plt.show()

# %% [markdown]
# ### 3.2 Circuit simulation with SAX
# Compact models are plain Python functions returning S-parameters.

# %%
#| label: case-models
import jax.numpy as jnp
import sax

L_bend = gf.components.bend_euler().info["length"]

def straight(wl=1.55, length=10.0, **kw):
    s = sax.models.straight(wl=wl, wl0=1.55, neff=2.44,
                            ng=4.2, length=length)
    return sax.rename_ports(s, {"in0": "o1",
                                "out0": "o2"})

def bend_euler(wl=1.55, **kw):
    return straight(wl, length=L_bend)

def coupler_ring(wl=1.55, gap=0.2, length_x=4.0, **kw):
    k2 = 0.6 * jnp.exp(-gap / 0.12)  # toy |kappa|^2(gap)
    t, k = jnp.sqrt(1 - k2), 1j * jnp.sqrt(k2)
    # phase from the coupling point to a ring port
    # (one bend + half the straight = 1/4 of the ring)
    q = straight(wl, L_bend + length_x / 2)["o1", "o2"]
    return sax.reciprocal({
        ("o1", "o4"): t, ("o1", "o3"): k * q,
        ("o2", "o4"): k * q, ("o2", "o3"): t * q**2,
    })

models = dict(straight=straight, bend_euler=bend_euler,
              coupler_ring=coupler_ring)

# %%
#| label: case-sax
import matplotlib.pyplot as plt

# netlist extracted from the layout (incl. hierarchy)
netlist = wdm_demux().get_netlist(recursive=True)
circuit, _ = sax.circuit(netlist, models=models)

wl = jnp.linspace(1.546, 1.556, 2001)
S = circuit(wl=wl)

fig, ax = plt.subplots()
for port in ["o2", "d1", "d2", "d3", "d4"]:
    T = jnp.abs(S["o1", port]) ** 2
    ax.plot(wl * 1e3, 10 * jnp.log10(T), label=port)
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("transmission (dB)")
ax.set_ylim(-40, 1)
ax.legend(ncols=5, loc="lower center",
          bbox_to_anchor=(0.5, 1), frameon=False)
plt.show()

# %% [markdown]
# ### 3.3 Gradient-based optimisation
# The circuit is differentiable: we tune the coupling gap of the rings
# so that the drop port reaches a 0.5 nm wide pass band.

# %%
#| label: case-optimize
import jax
from scipy.optimize import minimize

ring = gf.components.ring_double(gap=0.2, length_x=1)
sim, _ = sax.circuit(ring.get_netlist(recursive=True),
                     models=models)
wl = jnp.linspace(1.5475, 1.5515, 801)

def drop(gap):  # drop-port spectrum vs. coupling gap
    S = sim(wl=wl, coupler_ring={"gap": gap},
            coupler_ring2={"gap": gap})
    return jnp.abs(S["o1", "o3"]) ** 2

wl0 = wl[jnp.argmax(drop(0.2))]  # resonance
target = 1 / (1 + ((wl - wl0) / 0.25e-3) ** 2)
@jax.jit
def loss(x):  # mismatch to the target spectrum
    return jnp.mean((drop(x[0]) - target) ** 2)

res = minimize(loss, x0=[0.2], bounds=[(0.1, 0.4)],
               jac=jax.jit(jax.grad(loss)))
gap = round(float(res.x[0]), 3)  # snap to the 1 nm grid

dwl = (wl - wl0) * 1e3  # detuning in nm
plt.plot(dwl, drop(0.2), label="gap = 0.200 µm")
plt.plot(dwl, drop(gap), label=f"gap = {gap:.3f} µm")
plt.plot(dwl, target, "k:", label="target")
plt.xlabel("detuning (nm)"); plt.legend()
plt.show()

# %% [markdown]
# The optimised value is fed straight back into the layout:

# %%
gf.components.ring_double(gap=gap, length_x=1)

# %% [markdown]
# ## 4. Process design kits

# %%
#| label: case-pdk
def slot(width: float = 0.8, gap: float = 0.1):
    """Slot waveguide cross-section factory."""
    w_rail = (width - gap) / 2
    return gf.CrossSection(sections=(
        gf.Section(width=width, layer="WG", hidden=True,
                   port_names=("o1", "o2")),
        *[gf.Section(width=w_rail, layer="WG",
                     offset=s * (w_rail + gap) / 2)
          for s in (-1, 1)]))

tx_pdk = gf.Pdk(
    name="transceiver",
    layers=PDK.layers,  # layer names <-> GDS numbers
    layer_stack=PDK.layer_stack,  # heights, materials
    layer_views=PDK.layer_views,  # colours, patterns
    cross_sections=PDK.cross_sections | {"slot": slot},
    cells=PDK.cells | {"strip_to_slot": strip_to_slot,
        "eo_phase_shifter": eo_phase_shifter, "mzm": mzm,
        "wdm_demux": wdm_demux, "tx_lane": tx_lane,
        "rx_lane": rx_lane},
    models=models,  # compact models for SAX
)
tx_pdk.activate()
# PDK content is now addressable by name, e.g.
mod = gf.get_component("mzm", length=100)
xs = gf.get_cross_section("slot", gap=0.12)
# the layer stack: where each layer sits in 3D
for name in ["core", "slab90", "metal3"]:
    lvl = tx_pdk.layer_stack.layers[name]
    print(f"{name:7} z = {lvl.zmin:4.2f} µm, "
          f"t = {lvl.thickness:4.2f} µm, {lvl.material}")

# %% [markdown]
# ## 5. Verification
# ### 5.1 Design rule check (DRC)

# %%
#| label: case-drc
import klayout.db as kdb

def drc(c, layer="WG", min_width=0.15, min_space=0.15):
    """Minimal width and spacing rules with KLayout."""
    to_dbu = lambda x: round(x / c.kcl.dbu)
    region = kdb.Region(
        c.begin_shapes_rec(gf.get_layer(layer)))
    errors = (region.width_check(to_dbu(min_width))
              + region.space_check(to_dbu(min_space)))
    # copy the layout and draw the error markers
    marked = gf.Component()
    marked << c
    marked.shapes(gf.get_layer("DRC_MARKER")).insert(
        errors.polygons(to_dbu(0.03)))
    return marked

drc(strip_to_slot())

# %% [markdown]
# ### 5.2 Connectivity check (a light-weight "LVS")

# %%
#| label: case-connectivity
c = gf.Component()
ps = c << eo_phase_shifter(length=20)
narrow = c << gf.components.straight(10, width=0.45)
narrow.connect("o1", ps.ports["o2"],
               allow_width_mismatch=True)  # error 1
loose = c << gf.components.straight(10)
loose.move((-15, 3))  # error 2: not connected

report = c.connectivity_check()  # KLayout report DB
report.save(str(workdir / "check.lyrdb"))  # for KLayout
for cat in report.each_category():
    for sub in cat.each_sub_category():
        print(f"{sub.path():<26}{sub.num_items():>3}")

# %% [markdown]
# ### 5.3 Dummy fill

# %%
#| label: case-fill
floorplan = gf.components.rectangle(
    size=(500, 160), layer="FLOORPLAN")
c = gf.Component()
c << floorplan
device = c << mzm(length=250)
device.center = floorplan.center

tile = gf.components.rectangle(size=(4, 4), layer="M3")
c.fill(tile, fill_layers=[("FLOORPLAN", -5)],
       exclude_layers=[("M3", 10), ("WG", 5)],
       x_space=4, y_space=4)
c

# %% [markdown]
# ## 6. Measurement and validation
# ### 6.1 Test sites with fibre couplers and metadata

# %%
#| label: case-test-site
@gf.cell
def test_site(dut: str = "tx_lane",
              measurement: str = "spectrum"):
    c = gf.Component()
    # route the optical ports to grating couplers
    ref = c << gf.routing.add_fiber_array(
        gf.get_component(dut), with_loopback=True)
    c.add_ports(ref.ports)
    # metadata for the measurement & analysis pipeline
    c.info["doe"] = dut
    c.info["measurement"] = measurement
    return c

test_site("tx_lane")

# %% [markdown]
# ### 6.2 Test structures

# %%
#| label: case-test-structures
# cut-back structure: n converter pairs in series
pairs = [gf.components.cutback_component(
    component=eo_phase_shifter(length=2), cols=cols,
    rows=2) for cols in (2, 4, 8)]

process_control = [
    gf.components.litho_calipers(),  # overlay WG/SLAB
    gf.components.verniers(),        # resolution
    gf.components.align_wafer(),     # alignment mark
    gf.components.resistance_meander(),  # sheet R
]
gf.pack(pairs + process_control, spacing=20)[0]

# %% [markdown]
# ### 6.3 The complete chip

# %%
#| label: case-chip
@gf.cell
def transceiver_chip() -> gf.Component:
    sites = [test_site("tx_lane"),
             test_site("rx_lane", "photocurrent")]
    # pack everything at once: the small test structures
    # fill the gaps next to the large test sites
    content = gf.pack(sites + pairs + process_control,
                      spacing=40, aspect_ratio=(2, 1))[0]
    chip = gf.Component()
    die = chip << gf.components.die(
        size=(content.xsize + 300, content.ysize + 300),
        die_name="TRX-1", text_size=50)
    chip.add_ref(content).center = die.center
    return chip

chip = transceiver_chip()
chip.write_gds(workdir / "transceiver.gds")
gf.labels.write_test_manifest(
    chip, workdir / "manifest.csv",
    parameters=["doe", "measurement"])
chip

# %%
#| label: case-manifest
import pandas as pd

manifest = pd.read_csv(workdir / "manifest.csv")
columns = ["doe", "x", "y", "measurement"]
print(manifest[columns].round(1).to_string(index=False))
