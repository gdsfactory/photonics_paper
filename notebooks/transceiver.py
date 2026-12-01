# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Case study: a WDM silicon-photonic transceiver
#
# This notebook contains every code example of the paper
# *GDSFactory: a tutorial introduction to photonic integrated circuit design
# in Python*. The cells tagged with a `label` are embedded, together with their
# output, in the paper. Run the notebook top to bottom.
#
# The first (untagged) cell configures the notebook. The cell silences
# warnings and makes components render as static, print-friendly images
# (white background, ports drawn as arrows, scale bar). Without the cell,
# Jupyter shows the default KLayout-based rendering of GDSFactory. Plots are
# drawn by small helpers of the `gf_photonics_paper` package, so that the
# examples show only the essential code.

# %%
import os
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("KFACTORY_LOGFILTER_LEVEL", "CRITICAL")
warnings.filterwarnings("ignore")

# %matplotlib inline

import jax  # noqa: E402
import kfactory as kf  # noqa: E402
import numpy as np  # noqa: E402

from gf_photonics_paper import use_paper_display  # noqa: E402

jax.config.update("jax_enable_x64", True)  # needed by circulax
kf.config.logfilter.level = "CRITICAL"  # keep the output clean
use_paper_display()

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
# The port layout of a component can be checked with `pprint_ports`:

# %%
strip_to_slot().pprint_ports()

# %% [markdown]
# ### 1.5 Connecting components by their ports

# %%
#| label: case-connect
# slot + thin silicon slabs below the rails, reaching
# outwards below the electrodes (the slot stays open)
xs_pm = xs_slot.append_sections(sections=tuple(
    gf.Section(width=5.1, offset=s * (w_II / 4 + 2.55),
               layer="SLAB90") for s in (-1, 1)))

@gf.cell
def eo_phase_shifter(length: float = 100.0,
                     cross_section=xs_pm) -> gf.Component:
    c = gf.Component()
    slot = c << gf.components.straight(
        length=length, cross_section=cross_section)
    s2s_in = c << strip_to_slot()
    s2s_out = c << strip_to_slot()
    # move & rotate references until ports meet
    s2s_in.connect("o2", slot.ports["o1"])
    s2s_out.connect("o2", slot.ports["o2"])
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
        cross_section_x_top=xs_pm,
        cross_section_x_bot=xs_pm,
        add_optical_ports_arms=True,
        auto_rename_ports=False)
    y = mzi.ports["top_o1"].y - mzi.ports["in_o1"].y

    # ground-signal-ground electrodes as a cross-section,
    # with via stacks down to the slabs along the path
    via = gf.components.via_stack_slab_m3(size=(3, 3))
    vias = tuple(gf.ComponentAlongPath(component=via,
        spacing=5, padding=2.5,  # vias inside the path
        offset=s * (y + d * (gap / 2 + 1.6)))
        for s in (-1, 1) for d in (-1, 1))
    off = y + gap / 2 + w_gnd / 2
    xs_gsg = gf.CrossSection(sections=(
        gf.Section(width=2 * y - gap, layer="M3",
                   port_names=("e1", "e2"),
                   port_types=("electrical",) * 2),
        gf.Section(width=w_gnd, offset=+off, layer="M3"),
        gf.Section(width=w_gnd, offset=-off, layer="M3"),
    ), components_along_path=vias)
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
# A bank of add-drop ring filters splits the incoming light into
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
# ### 1.8 The receiver lane in YAML
# The demultiplexer feeds germanium photodiodes, whose contacts are routed to
# probe pads. Python PCells become available to YAML by registering them with
# the active PDK.

# %%
#| label: case-yaml
PDK.register_cells(wdm_demux=wdm_demux)

@gf.cell
def rx_lane() -> gf.Component:
    return gf.read.from_yaml("rx_lane.pic.yml")

rx_lane()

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
short = dict(length=2, cross_section=xs_slot)  # compact
ref_gds = eo_phase_shifter(**short).write_gds(
    workdir / "ref.gds")

strip_to_slot = strip_to_slot_rev2  # switch to Rev. 2
gf.clear_cache()  # forget cells built with Rev. 1
run_gds = eo_phase_shifter(**short).write_gds(
    workdir / "run.gds")

# compare: layout diff, then XOR of every layer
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
import shapely
from gf_photonics_paper import plot_mode, xs_to_polygons

# lateral geometry from the cross-section,
# heights and materials from the PDK layer stack
shapes, material = xs_to_polygons(
    xs_pm, PDK.layer_stack, clad="polymer", xspan=12)
t = PDK.layer_stack.layers["core"].thickness
slot = {"slot": shapely.box(-g, 0, g, t)}  # own region
cores = {k: v for k, v in shapes.items() if "core" in k}
shapes = cores | slot | shapes  # rails take precedence
material["slot"] = "polymer"
mesh = from_meshio(mesh_from_OrderedDict(shapes,
    {k: {"resolution": 0.01, "distance": 0.4}
     for k in shapes if k.startswith("core")},
    default_resolution_max=0.3))

basis = Basis(mesh, ElementTriP0())
n = {"si": 3.48, "sio2": 1.44, "polymer": 1.7}
eps = basis.zeros()
for name in shapes:
    dofs = basis.get_dofs(elements=name)
    eps[dofs] = n[material[name]] ** 2
mode = compute_modes(basis, eps, wavelength=1.55,
                     num_modes=1)[0]
# share of the mode in the slot, where the field is
gamma = mode.calculate_confinement_factor("slot").real
plot_mode(mode)

# %%
print(f"n_eff = {mode.n_eff.real:.3f}, Γ_slot = {gamma:.3f}, "
      f"Γ_polymer = {mode.calculate_confinement_factor('clad').real + gamma:.3f}")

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
from gf_photonics_paper import plot_spectra

# netlist extracted from the layout (incl. hierarchy)
netlist = wdm_demux().get_netlist(recursive=True)
circuit, _ = sax.circuit(netlist, models=models)

wl = jnp.linspace(1.546, 1.556, 2001)
S = circuit(wl=wl)
ports = ["o2", "d1", "d2", "d3", "d4"]
plot_spectra(wl, {p: jnp.abs(S["o1", p]) ** 2
                  for p in ports}, db=True)

# %% [markdown]
# ### 3.3 Gradient-based optimization
# The circuit is differentiable: we tune the coupling gap of the rings
# so that the drop port reaches a 0.5 nm wide pass band.

# %%
#| label: case-optimize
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

plot_spectra(wl - wl0, {"gap = 0.200 µm": drop(0.2),
    f"gap = {gap:.3f} µm": drop(gap), "target": target},
    detuning=True)

# %% [markdown]
# The optimized value is fed straight back into the layout:

# %%
gf.components.ring_double(gap=gap, length_x=1)

# %% [markdown]
# ### 3.4 Synthesis of a flat-top CROW band filter
# A coupled-resonator optical waveguide (CROW) from the component library,
# with one directional coupler per gap. The netlist is extracted from the
# layout, and the gaps are optimized for a flat pass band.

# %%
#| label: case-crow
from functools import partial

def coupler_straight(wl=1.55, gap=0.2, length=10.0, **kw):
    kappa = 0.06 * jnp.exp(-(gap - 0.1) / 0.1)  # toy
    k2 = jnp.sin(kappa * length) ** 2
    t, k = jnp.sqrt(1 - k2), 1j * jnp.sqrt(k2)
    p = straight(wl, length)["o1", "o2"]
    return sax.reciprocal({
        ("o1", "o4"): t * p, ("o2", "o3"): t * p,
        ("o1", "o3"): k * p, ("o2", "o4"): k * p})

def bend_circular(wl=1.55, radius=10.0, **kw):
    return straight(wl, length=jnp.pi * radius / 2)

def crow(gaps):  # racetracks with straight couplers
    cs = [partial(gf.components.coupler_straight,
                  length=10, gap=g)
          for g in (gaps[0], gaps[1], gaps[1], gaps[0])]
    return gf.components.ring_crow_couplers(
        couplers=tuple(cs))

sim, _ = sax.circuit(crow((0.15, 0.3)).get_netlist(),
    models={"coupler_straight": coupler_straight,
            "bend_circular": bend_circular})
wl0 = 1.5526  # center of one resonance
wl = wl0 + jnp.linspace(-2e-3, 2e-3, 801)
dwl = (wl - wl0) * 1e3  # detuning in nm

def drop(x):  # bus couplers: instances 3 and 4
    bus, inner = {"gap": x[0]}, {"gap": x[1]}
    S = sim(wl=wl, coupler_straight3=bus,
            coupler_straight4=bus,
            coupler_straight=inner,
            coupler_straight2=inner)
    return jnp.abs(S["o1", "o3"]) ** 2

inside, outside = abs(dwl) < 0.3, abs(dwl) > 1.0
loss = jax.jit(lambda x: (
    jnp.mean((1 - drop(x)) ** 2, where=inside)
    + jnp.mean(drop(x) ** 2, where=outside)))
res = minimize(loss, x0=[0.15, 0.3],
               bounds=[(0.1, 0.5)] * 2,
               jac=jax.jit(jax.grad(loss)))
gaps = [round(float(x), 3) for x in res.x]  # 1 nm grid

spectra = {"initial gaps": drop([0.15, 0.3]),
           "optimized gaps": drop(gaps)}
layout = crow(gaps)  # layout with optimized gaps
plot_spectra(wl - wl0, spectra, db=True, detuning=True)

# %%
#| label: case-crow-layout
gf.functions.rotate(layout, 90)  # wide rather than tall, for print

# %%
print("optimized gaps (µm):", gaps)

# %% [markdown]
# ### 3.5 Time-domain simulation of the optical link
# One wavelength channel of the transceiver, end to end, simulated with
# circulax:
#
# ```text
# laser - GC - demux ring - MZM - mux ring - GC - fiber - GC - RX ring - Ge PD - 50 Ω
#                            |
#              PRBS driver - RC electrodes
# ```
#
# First, a few components: a waveguide with a true propagation delay, a lossy
# element (grating couplers, fiber, phase bias) and a photodiode.

# %%
from circulax import compile_circuit
from circulax.components import phase_shifter_factory
from circulax.components.base_component import Signals, component
from circulax.components.electronic import (
    WAVE_PWL, Capacitor, Resistor, WaveformVoltageSource)
from circulax.components.photonic import DirectionalCoupler, OpticalSource

C_UM = 2.99792458e14  # speed of light in µm/s


def matched(s, a1, a2, T):
    """Reciprocal two-port with transmission T, matched at both ports.

    a1, a2 are the incoming waves (possibly from an earlier time).
    """
    b1, b2 = T * a2, T * a1
    return {"p1": s.a1 - b1, "p2": s.a2 - b2,
            "a1": s.p1 - s.a1 - b1, "a2": s.p2 - s.a2 - b2}, {}


@component(ports=("p1", "p2"), states=("a1", "a2"))
def Waveguide(signals: Signals, length_um: float = 10.0, loss_dB_cm: float = 2.0,
              neff: float = 2.44, n_group: float = 4.2, wavelength_nm: float = 1550.0):
    """Phase, loss and the group delay L n_g / c."""
    T = 10 ** (-loss_dB_cm * length_um / 2e5) * jnp.exp(
        -2j * jnp.pi * neff * length_um * 1e3 / wavelength_nm)
    past = signals.at_delay(length_um * n_group / C_UM)
    return matched(signals, past.a1, past.a2, T)


@component(ports=("p1", "p2"), states=("a1", "a2"), holomorphic=True)
def Loss(signals: Signals, loss_dB: float = 3.0, phase: float = 0.0):
    """Grating coupler, fiber or phase bias (no delay)."""
    T = 10 ** (-loss_dB / 20) * jnp.exp(1j * phase)
    return matched(signals, signals.a1, signals.a2, T)


@component(ports=("optical", "anode", "cathode"), holomorphic=False)
def Photodiode(signals: Signals, responsivity: float = 0.8):
    """Absorbs the light, delivers R·P as photocurrent."""
    i = responsivity * jnp.abs(signals.optical) ** 2
    return {"optical": signals.optical, "anode": -i, "cathode": i}, {}


# %% [markdown]
# The modulator parameters follow from the design: VπL from the slot width,
# the electro-optic coefficient of the polymer and the confinement factor of
# section 3.1; the RC time constant of one arm from the slot capacitance and
# the resistance of the doped slabs.

# %%
L_mod, w_slot, h = 300e-6, 0.1e-6, 0.22e-6  # m
n_eo, r33 = 1.7, 100e-12  # polymer: index, EO coeff.
vpil = 1.55e-6 * w_slot / (n_eo**3 * r33 * gamma)
C_arm = 8.854e-12 * 2.8 * h * L_mod / w_slot  # eps 2.8
R_arm = 2 * 10e3 * 2.5e-6 / L_mod  # slabs, 10 kΩ/sq
EOShifter = phase_shifter_factory(  # Pockels effect
    delta_neff=lambda v: 1.55e-6 / (2 * vpil) * v,
    loss_dB_cm=2.0, name="EOShifter")
print(f"VπL = {vpil * 1e3:.2f} V mm\n"
      f"Vπ  = {vpil / L_mod:.1f} V\n"
      f"RC  = {R_arm * C_arm * 1e12:.1f} ps")

# %% [markdown]
# The netlist uses the same structure as GDSFactory netlists. Each add-drop
# ring consists of two directional couplers and two delayed half-rings, with
# the circumference and the (optimized) coupling of the ring filters above.

# %%
L_ring = 2 * (2 * L_bend + 1 + 0.01)  # ring_double(length_x=1)
kappa2 = float(0.6 * np.exp(-gap / 0.12))  # optimized gap


def add_ring(net, name, bus_in, drop):
    """Add-drop ring; unused ports end in matched loads."""
    inst, conn = net["instances"], net["connections"]
    for c_ in ("C1", "C2"):
        inst[f"{name}_{c_}"] = {"component": "coupler", "settings": {"coupling": kappa2}}
    for h_ in ("A", "B"):
        inst[f"{name}_{h_}"] = {"component": "wg", "settings": {"length_um": L_ring / 2}}
    conn.update({f"{name}_C1,p4": f"{name}_A,p1", f"{name}_A,p2": f"{name}_C2,p1",
                 f"{name}_C2,p3": f"{name}_B,p1", f"{name}_B,p2": f"{name}_C1,p2",
                 f"{name}_C1,p1": bus_in, f"{name}_C2,p4": drop})
    for port in (f"{name}_C1,p3", f"{name}_C2,p2"):  # through, add
        load = port.replace(",", "_")
        inst[load] = {"component": "R", "settings": {"R": 1.0}}
        conn[port] = f"{load},p1"
        conn[f"{load},p2"] = "GND,p1"


def prbs7(n_bits, baud, vpp, rise=0.25):
    """PRBS7 pattern as a piecewise-linear drive voltage."""
    state, bits = 0x7F, []
    for _ in range(n_bits):
        bits.append(state & 1)
        state = (state >> 1) | (((state ^ (state >> 1)) & 1) << 6)
    levels = vpp * (np.array(bits) - 0.5)
    t, v = [0.0], [levels[0]]
    for k in range(1, n_bits):
        if levels[k] != levels[k - 1]:
            t += [k / baud, (k + rise) / baud]
            v += [levels[k - 1], levels[k]]
    t.append(n_bits / baud)
    v.append(levels[-1])
    return np.array(t), np.array(v)


def link_netlist(baud, n_bits=144):
    vpp = 0.5 * vpil / L_mod  # push-pull: π phase swing
    t, v = prbs7(n_bits, baud, vpp)
    gc = {"component": "loss", "settings": {"loss_dB": 3.0}}
    R = lambda r: {"component": "R", "settings": {"R": r}}  # noqa: E731
    C = lambda c_: {"component": "C", "settings": {"C": c_}}  # noqa: E731
    arm = {"component": "eo", "settings": {"length_um": L_mod * 1e6}}
    inst = {
        "GND": {"component": "ground"},
        "LASER": {"component": "laser", "settings": {"power": 10e-3}},
        "GC_TX_IN": gc, "GC_TX_OUT": gc, "GC_RX": gc,
        "FIBER": {"component": "loss", "settings": {"loss_dB": 2.0}},
        "SPLIT": {"component": "coupler", "settings": {"coupling": 0.5}},
        "COMB": {"component": "coupler", "settings": {"coupling": 0.5}},
        "ARM_A": arm, "ARM_B": arm,
        "BIAS": {"component": "loss", "settings": {"loss_dB": 0.0, "phase": -np.pi / 2}},
        "DUMP1": R(1.0), "DUMP2": R(1.0),
        "DRIVER": {"component": "vsrc", "settings": {
            "kind": WAVE_PWL, "pwl_t": jnp.asarray(t), "pwl_v": jnp.asarray(v)}},
        "R_DRV": R(50.0), "R_A": R(R_arm), "R_B": R(R_arm),
        "C_A": C(C_arm), "C_B": C(C_arm),
        "PD": {"component": "pd", "settings": {"responsivity": 0.8}},
        "C_PD": C(15e-15), "R_LOAD": R(50.0),
    }
    conn = {
        "LASER,p1": "GC_TX_IN,p1", "LASER,p2": "GND,p1",
        "SPLIT,p3": "ARM_A,o1", "SPLIT,p4": "ARM_B,o1",
        "ARM_A,o2": "COMB,p1", "ARM_B,o2": "BIAS,p1", "BIAS,p2": "COMB,p2",
        "SPLIT,p2": "DUMP1,p1", "COMB,p4": "DUMP2,p1",
        "DUMP1,p2": "GND,p1", "DUMP2,p2": "GND,p1",
        "GC_TX_OUT,p2": "FIBER,p1", "FIBER,p2": "GC_RX,p1",
        "DRIVER,p1": "R_DRV,p1", "DRIVER,p2": "GND,p1",
        "R_DRV,p2": "R_A,p1", "R_B,p1": "R_DRV,p2",
        "R_A,p2": "ARM_A,anode", "C_A,p1": "ARM_A,anode",
        "R_B,p2": "ARM_B,cathode", "C_B,p1": "ARM_B,cathode",
        "ARM_A,cathode": "GND,p1", "ARM_B,anode": "GND,p1",
        "C_A,p2": "GND,p1", "C_B,p2": "GND,p1",
        "PD,anode": "R_LOAD,p1", "C_PD,p1": "PD,anode",
        "PD,cathode": "GND,p1", "R_LOAD,p2": "GND,p1", "C_PD,p2": "GND,p1",
    }
    net = {"instances": inst, "connections": conn, "ports": {"rx": "PD,anode"}}
    add_ring(net, "DEMUX", bus_in="GC_TX_IN,p2", drop="SPLIT,p1")
    add_ring(net, "MUX", bus_in="GC_TX_OUT,p1", drop="COMB,p3")
    add_ring(net, "RX", bus_in="GC_RX,p2", drop="PD,optical")
    return net


link_models = {"ground": lambda: 0, "laser": OpticalSource,
               "coupler": DirectionalCoupler, "wg": Waveguide,
               "loss": Loss, "eo": EOShifter, "pd": Photodiode,
               "R": Resistor, "C": Capacitor, "vsrc": WaveformVoltageSource}

# carrier wavelength: a resonance of the rings, from the
# dispersive effective index of the strip waveguide
neff = lambda wl_nm: 2.44 - (wl_nm - 1550) * (4.2 - 2.44) / 1550  # noqa: E731
m = round(neff(1550) * L_ring / 1.55)  # resonance order
wl_ch = float(4.2 * L_ring * 1e3 / (m + L_ring * 1e3 * (4.2 - 2.44) / 1550))
carrier = {"wavelength_nm": wl_ch, "neff": float(neff(wl_ch))}

# %%
#| label: case-eye
from gf_photonics_paper import plot_eye

baud, spu = 50e9, 16  # symbol rate, samples per UI
link = compile_circuit(link_netlist(baud), link_models,
                       is_complex=True)
y0 = link.dc(params=carrier)  # operating point, t = 0
ts = jnp.arange(144 * spu + 1) / (baud * spu)
sol = link.transient(t0=0.0, t1=float(ts[-1]),
    dt0=float(ts[1]) / 2, y0=y0, saveat=ts,
    params=carrier, max_steps=40 * len(ts))
v_rx = link.port(sol.ys, "rx").real * 1e3  # mV
plot_eye(v_rx, samples_per_ui=spu)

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
    layer_views=PDK.layer_views,  # colors, patterns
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
# the layer stack: where each layer sits in 3D (µm)
for name in ["core", "slab90", "metal3"]:
    lvl = tx_pdk.layer_stack.layers[name]
    print(f"{name:6} z={lvl.zmin:4.2f} "
          f"t={lvl.thickness:4.2f} {lvl.material}")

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
# ### 5.2 Dummy fill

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
# ### 6.1 Test sites with fiber couplers and metadata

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
# cut-back structures: 16, 48 and 80 short phase
# shifters in series, each one a test site
for rows in (1, 3, 5):  # 16 devices per row
    tx_pdk.register_cells(**{f"cutback_{16 * rows}":
        partial(gf.components.cutback_component, cols=4,
        rows=rows, component=eo_phase_shifter(length=2))})
cutbacks = [test_site(f"cutback_{n}", "insertion_loss")
            for n in (16, 48, 80)]

process_control = [
    gf.components.litho_calipers(),  # overlay WG/SLAB
    gf.components.verniers(),        # resolution
    gf.components.align_wafer(),     # alignment mark
    gf.components.resistance_meander(),  # sheet R
]
# a compact column, as wide as a fiber array
test_structures = gf.pack(cutbacks + process_control,
    spacing=20, max_size=(450, None))[0]
test_structures

# %% [markdown]
# ### 6.3 The complete chip

# %%
#| label: case-chip
@gf.cell
def transceiver_chip() -> gf.Component:
    sites = [test_site("tx_lane"),
             test_site("rx_lane", "photocurrent")]
    content = gf.pack(sites + [test_structures],
                      spacing=40)[0]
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

# %% [markdown]
# ## Appendix A. Thermal tuning of the ring filters
# The heater cross-section of the generic PDK (`strip_heater_metal`), solved
# with the femwell heat solver in micrometre units. The silicon substrate below
# the 3 µm buried oxide acts as a heat sink at constant temperature.

# %%
#| label: case-thermal
from collections import OrderedDict

import shapely
from femwell.thermal import solve_thermal
from gf_photonics_paper import plot_field

shapes, material = xs_to_polygons("strip_heater_metal",
    PDK.layer_stack, xspan=40, zspan=(-3, 3))
sink = shapely.LineString([(-20, -3), (20, -3)])
mesh = from_meshio(mesh_from_OrderedDict(
    OrderedDict(sink=sink, **shapes), {},
    default_resolution_max=0.4))

basis0 = Basis(mesh, ElementTriP0())
kappa = {"si": 148, "sio2": 1.38, "TiN": 28}  # W/(m K)
k = basis0.zeros()
for name, mat in material.items():  # W/(µm K)
    k[basis0.get_dofs(elements=name)] = kappa[mat] * 1e-6
p = 1e-5  # heater power per length: 10 mW/mm, in W/µm
q = p / shapes["heater_1"].area  # W/µm³
basis, T = solve_thermal(basis0, k,
    specific_conductivity={"heater_1": 1.0},
    current_densities={"heater_1": np.sqrt(q)},
    fixed_boundaries={"sink": 0.0})
plot_field(basis, T, "ΔT (K)", width=16)

# %%
dT = (basis.probes(np.array([[0.0], [0.11]])) @ T)[0]
P_pi = 1.55 * p / (2 * 1.8e-4 * dT) * 1e3  # mW, dn/dT = 1.8e-4/K
tuning = 1550 * 1.8e-4 * dT / 4.2 / (p * 1e3 * L_ring)  # nm/mW
print(f"ΔT(core) = {dT:.2f} K at 10 mW/mm, P_π = {P_pi:.1f} mW, "
      f"ring tuning {tuning:.2f} nm/mW ({1.6 / tuning:.1f} mW per 1.6 nm)")
