"""Fixed versus temperature-dependent properties in the six-layer TPS example.

Run the SciPy solver with python -m workflows.thermal.thermal_response.
Pass --backend petsc in the optional Linux/WSL environment.

The numerical solve
reuses cvae_tps.thermal.enthalpy1d: float64 JAX, backward Euler, and Newton iterations.
Both cases have nonlinear surface radiation. Fixed means k and cp at 298.15 K.
Figures are saved as PNG/PDF under the run directory, alongside the
temperature histories (NPZ) and energy/property-range checks (summary.json).

Properties: NASA/TM-2000-210289, Appendix C, Tables 5-6, 16-20, 28-29.
https://ntrs.nasa.gov/api/citations/20000062016/downloads/20000062016.pdf
These are engineering tables, not newly validated raw measurements. LI-900 k
uses the 2116 psf (~1 atm) column. The pad uses the report's effective RTV-coated
Nomex properties, in addition to the two explicit bonding films. This is an
idealized assembly, not a reconstruction of an experiment. The top RCG coating
is 0.012 in thick (Table 47), with emissivity 0.85 (p.34). Side coatings and the
densified region are omitted from this 1D stack. Other dimensions and the heat
pulse are chosen demonstration inputs, not flight data.
"""

import argparse
import json

from pathlib import Path

import numpy as np
from matplotlib.colors import Normalize
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.thermal.materials import PropertyCurve, ThermalMaterial
from cvae_tps.thermal.solver import LinearSolvers
from cvae_tps.plotting import plt, save_figure
import jax.numpy as jnp


# Edit the demonstration here. Coordinates and temperatures in the solver are SI.
THICKNESSES = np.array([0.012 * 25.4, 25, 0.2, 4, 0.2, 1.5]) * 1e-3  # RCG: Table 47
ELEMENTS = np.array([4, 60, 4, 12, 4, 6])
LAYER_LABELS = ["RCG coating", "LI-900", "RTV (hot)", "Nomex felt", "RTV (rear)", "Ti-6Al-4V"]
INITIAL_K = AMBIENT_K = 298.15
EMISSIVITY = 0.85  # RCG coating value, NASA report printed p.34.
PEAK_FLUX = 60_000.0  # absorbed W/m2 (no further absorptivity factor)
PULSE_DURATION = 180.0  # seconds; sin^2 pulse peaks at 90 s
FINAL_TIME = 1200.0  # includes cooling, while radiation remains active
HEATING_DT, COOLING_DT = 1.0, 5.0  # backward-Euler time steps in seconds
SOURCE = "https://ntrs.nasa.gov/api/citations/20000062016/downloads/20000062016.pdf"
CASE_LABELS = {"fixed": f"Fixed properties at {INITIAL_K:.2f} K",
               "dependent": "Temperature-dependent properties"}
COLORS = {"fixed": "#2864ad", "dependent": "#c35421"}
LAYER_LEADER_STYLE = {"arrowstyle": "-", "color": ".35", "linewidth": .8}


def linear_curve(temperature_K, values, name):
    """Bounded straight-line interpolation; no fitted coefficients or smoothing."""
    x, y = np.asarray(temperature_K, float), np.asarray(values, float)
    return PropertyCurve(jnp.asarray(x),
                         jnp.asarray(np.vstack((np.diff(y) / np.diff(x), y[:-1]))), name)


def tabulated_material(name, density, k_T, k_values, cp_T, cp_values, tables):
    """Convert source units to SI; integrate piecewise-linear cp exactly for h."""
    btu, lb, ft = 1055.05585262, 0.45359237, 0.3048  # international-table Btu
    k = linear_curve(np.array(k_T) * 5 / 9,
                     np.array(k_values) * btu / ft * 9 / 5, name + " k")
    cp = linear_curve(np.array(cp_T) * 5 / 9,
                      np.array(cp_values) * btu / lb * 9 / 5, name + " cp")
    return ThermalMaterial(name, density * lb / ft**3, k, cp.integral(),
                           {"basis": "published engineering tables", "source": SOURCE,
                            "tables": tables, "interpolation": "piecewise linear"})


def make_materials():
    """Original table values: Rankine, lb/ft3, Btu/(ft s R), Btu/(lb R)."""
    coating = tabulated_material(
        "LI-900 reaction-cured glass (RCG) coating", 104,
        [530, 960, 1460, 1960, 2460], [1.39e-4, 1.71e-4, 1.85e-4, 2.53e-4, 2.92e-4],
        [530, 960, 1460, 1960, 2460], [.190, .240, .280, .320, .340], [19, 20])
    tile = tabulated_material(
        "LI-900 silica insulation", 9,
        [210, 460, 710, 960, 1210, 1460, 1710, 1960, 2210, 2460, 2760, 2960, 3260, 3460],
        [6.47e-6, 7.64e-6, 9.47e-6, 1.20e-5, 1.48e-5, 1.83e-5, 2.17e-5,
         2.62e-5, 3.13e-5, 3.75e-5, 4.64e-5, 5.39e-5, 6.72e-5, 8.06e-5],
        [210, 310, 460, 710, 960, 1210, 1460, 1710, 1960, 2160, 2210, 3460],
        [.070, .105, .150, .210, .252, .275, .288, .296, .300, .302, .303, .303], [16, 17])
    adhesive = tabulated_material(
        "RTV silicone adhesive", 88,
        [260, 360, 460, 660, 860, 960],
        [6.47e-5, 6.94e-5, 6.81e-5, 5.56e-5, 4.53e-5, 4.06e-5],
        [320, 360, 410, 460, 560, 660, 860, 1000],
        [.273, .270, .260, .265, .285, .300, .340, .340], [5, 6])
    pad = tabulated_material(
        "Nomex felt (RTV-coated effective properties)", 12.27,
        [460, 860, 1060, 2470], [5.25e-6, 7.44e-6, 1.06e-5, 2.12e-5],
        [460, 2470], [.29, .29], [18])
    titanium = tabulated_material(
        "Ti-6Al-4V backing", 277,
        [60, 260, 460, 660, 860, 1060, 1260, 1460, 1660, 1860, 2060],
        [3.33e-4, 9.44e-4, 1.11e-3, 1.19e-3, 1.39e-3, 1.67e-3,
         1.92e-3, 2.19e-3, 2.39e-3, 2.67e-3, 2.89e-3],
        [60, 260, 460, 660, 860, 1060, 1260, 1460, 1660, 1860, 2060],
        [.012, .096, .125, .136, .138, .144, .153, .167, .182, .205, .225], [28, 29])
    return [coating, tile, adhesive, pad, adhesive, titanium]


def absorbed_flux(times):
    return np.where((times >= 0) & (times < PULSE_DURATION),
                    PEAK_FLUX * np.sin(np.pi * times / PULSE_DURATION)**2, 0.0)


def solve_cases(backend="petsc", refinement=1):
    # Resolve heating at 1 s and cooling at 5 s; refinement halves both steps.
    heating_steps = int(np.ceil(PULSE_DURATION / HEATING_DT)) * refinement
    cooling_steps = int(np.ceil((FINAL_TIME - PULSE_DURATION) / COOLING_DT)) * refinement
    times = np.r_[np.linspace(0, PULSE_DURATION, heating_steps + 1),
                  np.linspace(PULSE_DURATION, FINAL_TIME, cooling_steps + 1)[1:]]
    flux = absorbed_flux(times)
    materials = make_materials()
    variants = {"fixed": [m.frozen_at(INITIAL_K) for m in materials], "dependent": materials}
    settings = {"linear": {"solver": LinearSolvers.PETSC if backend == "petsc"
                           else LinearSolvers.SCIPY_SPARSE}}
    temperatures, diagnostics = {}, {}
    for case, properties in variants.items():
        print(f"Solving {case} properties with {backend}...", flush=True)
        model = Enthalpy1D(properties, THICKNESSES, ELEMENTS * refinement,
                           hot_face="radiation", back_face="adiabatic", solver_settings=settings)
        result = model.run(INITIAL_K, times, incident_flux=flux,
                           ambient=AMBIENT_K, emissivity=EMISSIVITY)
        temperature = np.asarray(result.temperature)
        x = np.asarray(model.mesh.coords)
        history = result.history
        # Backward Euler uses endpoint fluxes; audit with the same quadrature.
        heat = np.diff(times) * np.asarray(history.heat_in - history.heat_out)
        imbalance = np.cumsum(heat) - np.asarray(history.stored_energy[1:] - history.stored_energy[0])
        relative_error = float(np.max(np.abs(imbalance)) / np.sum(np.diff(times) * flux[1:]))
        if relative_error > 1e-10:
            raise RuntimeError(f"{case}: energy balance failed ({relative_error:g})")
        temperatures[case] = temperature
        diagnostics[case] = {"range_audit": result.range_audit,
                             "relative_energy_balance_error": relative_error,
                             "peak_surface_C": float(temperature[:, 0].max() - 273.15),
                             "peak_backing_C": float(temperature[:, -1].max() - 273.15),
                             "final_average_C": float(np.trapezoid(temperature[-1], x=x) / x[-1] - 273.15)}
        print(f"  Energy error / absorbed energy: {relative_error:.2e}; all property ranges passed.", flush=True)
    return times, x, flux, temperatures, diagnostics


def draw_temperature_strip(ax, x, temperature, edges, norm, *, bottom=0, height=1, vector=False):
    """Draw a piecewise-linear nodal snapshot over its physical layer bounds."""
    pixels = np.linspace(edges[0], edges[-1], 2401)
    centers = (pixels[:-1] + pixels[1:]) / 2
    strip = np.interp(centers, x, temperature)[None, :]
    if vector:
        artist = ax.pcolormesh(pixels, [bottom, bottom + height], strip, shading="flat",
                              cmap="magma", norm=norm, antialiased=False)
    else:
        artist = ax.imshow(strip, extent=(edges[0], edges[-1], bottom, bottom + height),
                           aspect="auto", cmap="magma", norm=norm, interpolation="nearest")
    ax.vlines(edges[1:-1], bottom, bottom + height, color="white", linewidth=0.8, alpha=.85)
    return artist


def plot_final_strips(times, x, temperatures):
    """Both final-time strips share the same magma color scale and physical x."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True)
    final = {case: history[-1] for case, history in temperatures.items()}
    norm = Normalize(min(t.min() for t in final.values()), max(t.max() for t in final.values()))
    edges = np.r_[0, np.cumsum(THICKNESSES)] * 1000
    for ax, (case, temperature) in zip(axes, final.items()):
        artist = draw_temperature_strip(ax, x * 1000, temperature, edges, norm)
        ax.text(.012, .88, CASE_LABELS[case], transform=ax.transAxes, va="top",
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.set(yticks=[], xlim=(0, edges[-1]))
    # Leaders keep the two 0.2 mm films readable without enlarging their widths.
    for i, label in enumerate(LAYER_LABELS):
        axes[0].annotate(f"{label}\n{THICKNESSES[i]*1000:g} mm",
                         xy=((edges[i]+edges[i+1])/2, 1), xycoords="data",
                         xytext=((i+.5)/len(LAYER_LABELS), 1.4), textcoords="axes fraction",
                         ha="center", va="bottom", annotation_clip=False,
                         arrowprops=LAYER_LEADER_STYLE)
    axes[-1].set_xlabel(r"Through-thickness coordinate $x$ [mm]")
    fig.suptitle(f"Final temperature at t = {times[-1]:g} s")
    fig.colorbar(artist, ax=axes, orientation="horizontal", fraction=.08, pad=.08, label="Temperature [K]",
                 ticks=np.arange(10*np.ceil(norm.vmin/10), norm.vmax, 10))
    return fig


def plot_histories(times, x, flux, temperatures):
    """Solid = spatial average, shaded = spatial min/max, not uncertainty."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, height_ratios=(1, 3))
    axes[0].plot(times, flux / 1000, color="black")
    axes[0].set(ylabel="Absorbed flux\n" + r"[kW/m$^2$]")
    for case, temperature in temperatures.items():
        # Exact spatial integral of the piecewise-linear FE temperature field.
        average = np.trapezoid(temperature, x=x, axis=1) / (x[-1] - x[0])
        axes[1].fill_between(times, temperature.min(axis=1), temperature.max(axis=1),
                             color=COLORS[case], alpha=.16, linewidth=0)
        axes[1].plot(times, average, color=COLORS[case], label=CASE_LABELS[case])
    axes[1].set(xlabel="Time [s]", ylabel="Temperature [K]")
    axes[1].legend(loc="upper right")
    for ax in axes:
        ax.axvline(PULSE_DURATION, color=".5", linestyle=":", linewidth=1)
        ax.set_xlim(0, times[-1])
        ax.grid(alpha=.2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("petsc", "scipy"), default="scipy")
    parser.add_argument("--refine", type=int, default=1, help="Multiply element counts and time resolution")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    from cvae_tps.paths import output_directory

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-plots", action="store_true")
    modes.add_argument("--from-history", type=Path, help="Render from a saved histories.npz file")
    args = parser.parse_args()
    args.output = output_directory(args.output, "thermal/thermal_response")
    if args.refine < 1:
        parser.error("--refine must be a positive integer")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.from_history:
        with np.load(args.from_history, allow_pickle=False) as saved:
            times, x, flux = (saved[key] for key in ("times_s", "x_m", "absorbed_flux_W_m2"))
            temperatures = {case: saved[case+"_K"] for case in CASE_LABELS}
    else:
        times, x, flux, temperatures, diagnostics = solve_cases(args.backend, args.refine)
        save_history(args.output, args.backend, args.refine, times, x, flux, temperatures, diagnostics)
    if not args.no_plots:
        render_history(args.output / "figures", times, x, flux, temperatures, show=args.show)


def save_history(output, backend, refine, times, x, flux, temperatures, diagnostics):
    np.savez_compressed(output / "histories.npz", times_s=times, x_m=x,
                        absorbed_flux_W_m2=flux, **{case + "_K": t for case, t in temperatures.items()})
    report = {"backend": backend, "source": SOURCE, "layer_labels": LAYER_LABELS,
              "coating_thickness_source": "NASA/TM-2000-210289, Table 47: top coating 0.012 in",
              "thicknesses_m": THICKNESSES.tolist(),
              "elements": (ELEMENTS * refine).tolist(), "initial_K": INITIAL_K,
              "ambient_K": AMBIENT_K, "emissivity": EMISSIVITY,
              "pulse": {"shape": "synthetic sin^2", "peak_W_m2": PEAK_FLUX, "duration_s": PULSE_DURATION},
              "final_time_s": FINAL_TIME, "boundary_conditions": "absorbed flux minus radiation; adiabatic rear",
              "average_definition": "integral T dx / total thickness", "cases": diagnostics}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def render_history(output, times, x, flux, temperatures, *, show):
    output.mkdir(parents=True, exist_ok=True)
    for name, fig in [("final_temperature_strips", plot_final_strips(times, x, temperatures)),
                      ("temperature_history", plot_histories(times, x, flux, temperatures))]:
        for path in save_figure(fig, output / name):
            print(path)
        fig.savefig(output / f"{name}.png", dpi=300)
        if not show:
            plt.close(fig)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
