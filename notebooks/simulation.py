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
# # Beyond the basics: multiphysics and time-domain link simulation
#
# This second notebook of the paper
# *GDSFactory: a pedagogical introduction to photonic integrated circuit design
# in Python* continues the transceiver case study with simulations that the main
# notebook (`transceiver.ipynb`) only mentions:
#
# 1. the **thermal** tuning of ring resonators with a metal heater (femwell),
# 2. the **synthesis of a flat-top coupled-ring (CROW) band filter** by
#    gradient-based optimisation (SAX), whose result is turned into a layout, and
# 3. a **time-domain simulation of the complete optical link** — laser,
#    demultiplexer, slot modulator, multiplexer, fibre, receiver filter and
#    photodiode — that yields an **eye diagram** (circulax).
#
# All three use dimensions taken from the layout and the PDK. Cells tagged with
# a `label` are embedded in the paper. The notebook runs in well under two
# minutes on a laptop.

# %%
import os
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("KFACTORY_LOGFILTER_LEVEL", "CRITICAL")
warnings.filterwarnings("ignore")

# %matplotlib inline

import jax  # noqa: E402
import kfactory as kf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from gf_photonics_paper import use_paper_display  # noqa: E402

jax.config.update("jax_enable_x64", True)  # circulax needs double precision
kf.config.logfilter.level = "CRITICAL"
use_paper_display()
plt.rcParams.update({  # same plot style as the main notebook
    "figure.figsize": (3.0, 2.3), "figure.dpi": 400, "font.size": 7,
    "axes.grid": True, "grid.alpha": 0.3, "figure.constrained_layout.use": True,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "image.cmap": "magma",
})

# %% [markdown]
# ## 1. Thermal tuning of the ring filters
# Ring resonances shift with fabrication tolerances and temperature, so the
# filters of the transceiver need heaters. The generic PDK provides a strip
# waveguide with a TiN heater (`strip_heater_metal`). As for the mode solver in
# the main notebook, the 2D geometry comes from the cross-section and the layer
# stack. The heat equation is solved in micrometre units, with the substrate
# below the 3 µm buried oxide acting as a heat sink at constant temperature.

# %%
#| label: sim-thermal
from collections import OrderedDict

import gdsfactory as gf
import numpy as np
import shapely
from femwell.mesh import mesh_from_OrderedDict
from femwell.thermal import solve_thermal
from gdsfactory.gpdk import PDK
from skfem import Basis, ElementTriP0
from skfem.io.meshio import from_meshio
from gf_photonics_paper import xs_to_polygons

PDK.activate()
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
p = 1e-5  # heater power per length: 10 mW/mm = 1e-5 W/µm
q = p / shapes["heater_1"].area  # W/µm³
basis, T = solve_thermal(basis0, k,
    specific_conductivity={"heater_1": 1.0},
    current_densities={"heater_1": np.sqrt(q)},
    fixed_boundaries={"sink": 0.0})

dT = (basis.probes(np.array([[0.0], [0.11]])) @ T)[0]
P_pi = 1.55 * p / (2 * 1.8e-4 * dT) * 1e3  # mW, dn/dT
fig, ax = plt.subplots(figsize=(3.0, 1.6))
basis.plot(T, ax=ax, shading="gouraud", cmap="magma")
fig.colorbar(ax.collections[0], label="ΔT (K)")
for part in ("heater_1", "core_0"):  # outlines
    mesh.restrict(part).draw(ax=ax, boundaries_only=True,
                             color="w")
ax.set(xlim=(-8, 8), ylim=(-3, 3), aspect="equal",
       xlabel="x (µm)", ylabel="z (µm)",
       title=f"ΔT = {dT:.1f} K, P_π = {P_pi:.0f} mW")
plt.show()

# %% [markdown]
# The waveguide core heats up by `dT` for a heater dissipating 10 mW per
# millimetre. With the thermo-optic coefficient of silicon,
# dn/dT ≈ 1.8 × 10⁻⁴ K⁻¹, a π phase shift needs `P_pi` — independent of the
# heater length, because both the phase and the power scale with length. For a
# ring of circumference `L_ring` the resonance shifts by
# λ (dn/dT) ΔT / n_g:

# %%
L_ring = 2 * (2 * gf.components.bend_euler().info["length"] + 1 + 0.01)
tuning = 1550 * 1.8e-4 * dT / 4.2 / (p * 1e3 * L_ring)  # nm/mW
print(f"ring circumference {L_ring:.1f} µm: {tuning:.2f} nm/mW, "
      f"one channel spacing (1.6 nm) needs {1.6 / tuning:.0f} mW")

# %% [markdown]
# ## 2. Synthesis of a flat-top CROW band filter
# A coupled-resonator optical waveguide (CROW) — rings coupled in series —
# has a flatter pass band than a single ring. The original design of the
# transceiver uses one to separate wavelength bands. Unlike the ring filters of
# the main notebook, the CROW of the library (`ring_crow`) couples its rings
# evanescently without ports in between, so its netlist cannot be extracted
# from the layout. Here we write the netlist by hand: each ring consists of an
# upper and a lower half, and couplers `c0` … `cn` connect the bus, the rings
# and the drop waveguide.

# %%
#| label: sim-crow-netlist
import jax.numpy as jnp
import sax

def half_ring(wl=1.55, length=31.4):
    s = sax.models.straight(wl=wl, wl0=1.55, neff=2.44,
        ng=4.2, length=length, loss_dB_cm=2.0)
    return sax.rename_ports(s, {"in0": "o1",
                                "out0": "o2"})

def crow_netlist(n: int) -> dict:
    """n rings between an input and a drop waveguide."""
    inst = {f"c{k}": "coupler" for k in range(n + 1)}
    conn = {}
    for k in range(1, n + 1):  # ring k: halves u_k, d_k
        inst[f"u{k}"] = inst[f"d{k}"] = "half_ring"
        conn[f"c{k - 1},out1"] = f"u{k},o1"
        conn[f"u{k},o2"] = f"c{k},in0"
        conn[f"c{k},out0"] = f"d{k},o1"
        conn[f"d{k},o2"] = f"c{k - 1},in1"
    ports = {"in": "c0,in0", "through": "c0,out0",
             "drop": f"c{n},out1", "add": f"c{n},in1"}
    return {"instances": inst, "connections": conn,
            "ports": ports}

crow, _ = sax.circuit(crow_netlist(3), models={
    "coupler": sax.models.coupler_ideal,
    "half_ring": half_ring})

# %% [markdown]
# Three identical rings of radius 10 µm are coupled with power coupling
# coefficients κ²; for symmetry the two bus couplers and the two ring–ring
# couplers are equal. We minimise the deviation from an ideal band-pass filter
# (transmission 1 within ±0.35 nm, 0 beyond ±1 nm). The bounds keep the coupling
# below κ² = 0.26, which corresponds to a gap of 100 nm in the toy coupling model
# of the main notebook — the smallest gap our process allows.

# %%
#| label: sim-crow
from scipy.optimize import minimize

R, wl = 10.0, jnp.linspace(1.544, 1.556, 1201)

def drop(x):  # x = (κ² of the bus, κ² between rings)
    k = [x[0], x[1], x[1], x[0]]
    S = crow(wl=wl, half_ring={"length": jnp.pi * R},
             **{f"c{i}": {"coupling": k[i]}
                for i in range(4)})
    return jnp.abs(S["in", "drop"]) ** 2

dwl = (wl - wl[jnp.argmax(drop([0.2, 0.2]))]) * 1e3  # nm
inside, outside = abs(dwl) < 0.35, abs(dwl) > 1.0
loss = jax.jit(lambda x: (
    jnp.mean((1 - drop(x)) ** 2, where=inside)
    + jnp.mean(drop(x) ** 2, where=outside)))
res = minimize(loss, x0=[0.2, 0.2],
               bounds=[(0.01, 0.26)] * 2,
               jac=jax.jit(jax.grad(loss)))

for x, label in [([0.2, 0.2], "equal couplings"),
                 (res.x, "optimised")]:
    plt.plot(dwl, 10 * jnp.log10(drop(x)), label=label)
plt.gca().set(xlim=(-3, 3), ylim=(-40, 1),
              xlabel="detuning (nm)", ylabel="drop (dB)")
plt.legend(loc="lower center")
plt.show()

# %% [markdown]
# With equal couplings, the three rings split into three supermodes and the
# pass band shows strong ripple. The optimiser makes the bus couplings stronger
# than the coupling between the rings, which flattens the pass band and steepens
# its edges. The bus coupling ends up at the bound, i.e. at the minimum gap.
# Inverting the toy coupling model gives the gaps, rounded to the 1 nm grid, and
# the library PCell `ring_crow` turns them into a layout:

# %%
#| label: sim-crow-layout
k2 = np.array([res.x[0], res.x[1], res.x[1], res.x[0]])
gaps = np.round(-0.12 * np.log(k2 / 0.6), 3)  # toy model
gf.components.ring_crow(gaps=tuple(gaps), radius=(R,) * 3)

# %% [markdown]
# ## 3. Time-domain simulation of the optical link: eye diagram
# The circuit simulations so far were in the frequency domain: they answer what
# fraction of the light at a given wavelength reaches a port. A data link is a
# time-domain problem: a bit pattern drives the modulator through its electrical
# parasitics, light needs time to build up in the rings (the photon lifetime),
# and the receiver integrates the detected power. circulax is a differentiable,
# JAX-based circuit simulator for exactly such mixed electrical–optical,
# time-domain problems. Optical signals are represented by their complex
# envelope at the carrier wavelength, so time steps follow the data rate, not
# the optical frequency.
#
# We simulate one wavelength channel of the transceiver, end to end:
#
# ```text
# laser ─ GC ─ demux ring ─ MZM ─ mux ring ─ GC ─ fibre ─ GC ─ RX ring ─ Ge PD ─ 50 Ω
#                            │
#              PRBS driver ─ RC electrodes
# ```
#
# First, a few components that circulax does not provide in exactly this
# form: a waveguide with a true propagation delay, a lossy element (for grating
# couplers and the fibre), a photodiode and the electro-optic phase shifter of
# the slot modulator.

# %%
#| label: sim-link-components
from circulax import compile_circuit
from circulax.components import phase_shifter_factory
from circulax.components.base_component import (
    Signals, component)

C_UM = 2.99792458e14  # speed of light in µm/s

def matched(s, a1, a2, T):
    """Reciprocal two-port with transmission T, matched at
    both ports; a1, a2 are the incoming waves (possibly
    from an earlier time, for a delay)."""
    b1, b2 = T * a2, T * a1
    return {"p1": s.a1 - b1, "p2": s.a2 - b2,
            "a1": s.p1 - s.a1 - b1,
            "a2": s.p2 - s.a2 - b2}, {}

@component(ports=("p1", "p2"), states=("a1", "a2"))
def Waveguide(signals: Signals, length_um: float = 10.0,
              loss_dB_cm: float = 2.0, neff: float = 2.44,
              n_group: float = 4.2,
              wavelength_nm: float = 1550.0):
    """Phase, loss and the group delay L n_g / c."""
    L = length_um
    T = 10 ** (-loss_dB_cm * L / 2e5) * jnp.exp(
        -2j * jnp.pi * neff * L * 1e3 / wavelength_nm)
    past = signals.at_delay(L * n_group / C_UM)
    return matched(signals, past.a1, past.a2, T)

@component(ports=("p1", "p2"), states=("a1", "a2"),
           holomorphic=True)
def Loss(signals: Signals, loss_dB: float = 3.0,
         phase: float = 0.0):
    """Grating coupler, fibre or phase bias (no delay)."""
    T = 10 ** (-loss_dB / 20) * jnp.exp(1j * phase)
    return matched(signals, signals.a1, signals.a2, T)

@component(ports=("optical", "anode", "cathode"),
           holomorphic=False)
def Photodiode(signals: Signals, responsivity=0.8):
    """Absorbs the light, delivers R·P as photocurrent."""
    i = responsivity * jnp.abs(signals.optical) ** 2
    return {"optical": signals.optical,  # matched load
            "anode": -i, "cathode": i}, {}

# %% [markdown]
# The slot modulator: the Pockels effect of the polymer changes the effective
# index linearly with the voltage across the slot. Its strength, VπL, follows
# from the slot width, the electro-optic coefficient r₃₃ of the polymer and the
# confinement factor Γ = 0.31 computed with the mode solver in the main notebook.
# The electrical model of one arm is the slot capacitance, charged through the
# resistance of the two doped silicon slabs.

# %%
#| label: sim-link-physics
L_mod, g, h = 300e-6, 0.1e-6, 0.22e-6  # m (layout, stack)
n_eo, r33, gamma = 1.7, 100e-12, 0.31   # polymer, mode
vpil = 1.55e-6 * g / (n_eo**3 * r33 * gamma)  # V m
C_arm = 8.854e-12 * 2.8 * h * L_mod / g  # eps_r = 2.8
R_arm = 2 * 10e3 * 1.4e-6 / L_mod  # 2 slabs, 10 kΩ/sq
print(f"VπL = {vpil * 1e3:.2f} V mm, "
      f"Vπ = {vpil / L_mod:.1f} V, R = {R_arm:.0f} Ω,\n"
      f"C = {C_arm * 1e15:.0f} fF, "
      f"RC = {R_arm * C_arm * 1e12:.1f} ps")

EOShifter = phase_shifter_factory(  # Δn_eff(V), Pockels
    delta_neff=lambda v: 1.55e-6 / (2 * vpil) * v,
    loss_dB_cm=2.0, name="EOShifter")

# %% [markdown]
# The netlist uses the same structure as GDSFactory's netlists: instances with
# settings, connections between ports and exported ports. Each add-drop ring is
# built from two directional couplers and two delayed half-rings, with the
# circumference and the coupling of the ring filters designed in the main
# notebook.

# %%
from circulax.components.electronic import (
    WAVE_PWL, Capacitor, Resistor, WaveformVoltageSource)
from circulax.components.photonic import (
    DirectionalCoupler, OpticalSource)

kappa2 = 0.6 * np.exp(-0.151 / 0.12)  # ring coupling (gap 151 nm)


def add_ring(net, name, bus_in, drop):
    """Add-drop ring; unused ports end in matched loads."""
    inst, conn = net["instances"], net["connections"]
    for c in ("C1", "C2"):
        inst[f"{name}_{c}"] = {"component": "coupler",
                               "settings": {"coupling": kappa2}}
    for h_ in ("A", "B"):
        inst[f"{name}_{h_}"] = {"component": "wg",
                                "settings": {"length_um": L_ring / 2}}
    conn.update({f"{name}_C1,p4": f"{name}_A,p1",
                 f"{name}_A,p2": f"{name}_C2,p1",
                 f"{name}_C2,p3": f"{name}_B,p1",
                 f"{name}_B,p2": f"{name}_C1,p2",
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


def link_netlist(baud, n_bits=144, vpp=None):
    vpp = 0.5 * vpil / L_mod if vpp is None else vpp
    t, v = prbs7(n_bits, baud, vpp)
    gc = {"component": "loss", "settings": {"loss_dB": 3.0}}
    inst = {
        "GND": {"component": "ground"},
        "LASER": {"component": "laser", "settings": {"power": 10e-3}},
        "GC_TX_IN": gc, "GC_TX_OUT": gc, "GC_RX": gc,
        "FIBRE": {"component": "loss", "settings": {"loss_dB": 2.0}},
        # Mach-Zehnder modulator: couplers, two arms, bias
        "SPLIT": {"component": "coupler", "settings": {"coupling": 0.5}},
        "COMB": {"component": "coupler", "settings": {"coupling": 0.5}},
        "ARM_A": {"component": "eo", "settings": {"length_um": L_mod * 1e6}},
        "ARM_B": {"component": "eo", "settings": {"length_um": L_mod * 1e6}},
        "BIAS": {"component": "loss", "settings": {"loss_dB": 0.0,
                                                   "phase": -np.pi / 2}},
        "DUMP1": {"component": "R", "settings": {"R": 1.0}},
        "DUMP2": {"component": "R", "settings": {"R": 1.0}},
        # driver (50 Ω) and RC electrodes, push-pull
        "DRIVER": {"component": "vsrc", "settings": {"kind": WAVE_PWL,
                   "pwl_t": jnp.asarray(t), "pwl_v": jnp.asarray(v)}},
        "R_DRV": {"component": "R", "settings": {"R": 50.0}},
        "R_A": {"component": "R", "settings": {"R": R_arm}},
        "R_B": {"component": "R", "settings": {"R": R_arm}},
        "C_A": {"component": "C", "settings": {"C": C_arm}},
        "C_B": {"component": "C", "settings": {"C": C_arm}},
        # receiver: photodiode on a 50 Ω load
        "PD": {"component": "pd", "settings": {"responsivity": 0.8}},
        "C_PD": {"component": "C", "settings": {"C": 15e-15}},
        "R_LOAD": {"component": "R", "settings": {"R": 50.0}},
    }
    conn = {
        "LASER,p1": "GC_TX_IN,p1", "LASER,p2": "GND,p1",
        "SPLIT,p3": "ARM_A,o1", "SPLIT,p4": "ARM_B,o1",
        "ARM_A,o2": "COMB,p1", "ARM_B,o2": "BIAS,p1",
        "BIAS,p2": "COMB,p2",
        "SPLIT,p2": "DUMP1,p1", "COMB,p4": "DUMP2,p1",
        "DUMP1,p2": "GND,p1", "DUMP2,p2": "GND,p1",
        "GC_TX_OUT,p2": "FIBRE,p1", "FIBRE,p2": "GC_RX,p1",
        "DRIVER,p1": "R_DRV,p1", "DRIVER,p2": "GND,p1",
        "R_DRV,p2": "R_A,p1", "R_B,p1": "R_DRV,p2",
        "R_A,p2": "ARM_A,anode", "C_A,p1": "ARM_A,anode",
        "R_B,p2": "ARM_B,cathode", "C_B,p1": "ARM_B,cathode",
        "ARM_A,cathode": "GND,p1", "ARM_B,anode": "GND,p1",
        "C_A,p2": "GND,p1", "C_B,p2": "GND,p1",
        "PD,anode": "R_LOAD,p1", "C_PD,p1": "PD,anode",
        "PD,cathode": "GND,p1", "R_LOAD,p2": "GND,p1",
        "C_PD,p2": "GND,p1",
    }
    net = {"instances": inst, "connections": conn,
           "ports": {"rx": "PD,anode", "drive": "R_DRV,p2"}}
    add_ring(net, "DEMUX", bus_in="GC_TX_IN,p2", drop="SPLIT,p1")
    add_ring(net, "MUX", bus_in="GC_TX_OUT,p1", drop="COMB,p3")
    add_ring(net, "RX", bus_in="GC_RX,p2", drop="PD,optical")
    return net


models = {"ground": lambda: 0, "laser": OpticalSource,
          "coupler": DirectionalCoupler, "wg": Waveguide,
          "loss": Loss, "eo": EOShifter, "pd": Photodiode,
          "R": Resistor, "C": Capacitor,
          "vsrc": WaveformVoltageSource}

# carrier wavelength: a resonance of the rings, from the
# dispersive index n_eff(λ) of the strip waveguide
neff = lambda wl: 2.44 - (wl - 1550) * (4.2 - 2.44) / 1550
m = round(neff(1550) * L_ring / 1.55)  # resonance order
wl_ch = float(4.2 * L_ring * 1e3 / (m + L_ring * 1e3 * (4.2 - 2.44) / 1550))
carrier = {"wavelength_nm": wl_ch, "neff": float(neff(wl_ch))}
print(f"channel wavelength: {wl_ch:.2f} nm")

# %% [markdown]
# Compile the circuit, solve for the operating point and integrate in time.
# The received voltage across the 50 Ω load is folded into windows of two unit
# intervals (UI) to form the eye diagram; the clock phase is chosen to open the
# eye widest.

# %%
#| label: sim-eye
baud, spu = 50e9, 16  # symbol rate, samples per UI
link = compile_circuit(link_netlist(baud), models,
                       is_complex=True)
y0 = link.dc(params=carrier)  # operating point at t = 0
ts = jnp.arange(144 * spu + 1) / (baud * spu)
sol = link.transient(t0=0.0, t1=float(ts[-1]),
    dt0=float(ts[1]) / 2, y0=y0, saveat=ts,
    params=carrier, max_steps=40 * len(ts))
v_rx = np.asarray(link.port(sol.ys, "rx")).real * 1e3

def fold(v, shift, skip=16):  # 2-UI traces
    n = 2 * spu + 1
    starts = range(skip * spu + shift, len(v) - n, spu)
    return np.array([v[s:s + n] for s in starts])

def opening(tr):  # vertical eye opening at the centre
    mid = tr[:, spu]
    thr = 0.5 * (mid.min() + mid.max())
    return mid[mid > thr].min() - mid[mid <= thr].max()

traces = fold(v_rx, max(range(spu),
              key=lambda s: opening(fold(v_rx, s))))
t_ui = np.arange(2 * spu + 1) / spu
plt.plot(t_ui, traces.T, color="C0", alpha=0.12, lw=0.8)
plt.gca().set(xlabel="time (UI)", ylabel="received (mV)",
    title=f"{baud / 1e9:.0f} Gbit/s NRZ, "
          f"eye height {opening(traces):.1f} mV")
plt.show()

# %% [markdown]
# The eye is open, but the rising and falling edges are visibly slowed and
# isolated ones do not reach the full level: the three ring filters in the
# signal path, each with a 0.5 nm (≈ 60 GHz) pass band, and the RC time
# constants of the modulator and the photodiode limit the bandwidth. Because the
# whole simulation is written in JAX, the eye height is differentiable with
# respect to every parameter — ring gaps, drive swing, electrode resistance — and
# can be optimised in the same way as the spectra above.
