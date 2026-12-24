"""Run from the repository root with python -m studies.example_03_layer_sequencing.plot."""

from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np
from cvae_tps.paths import output_directory

from matplotlib import rc_context
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, MultipleLocator

from studies.example_03_layer_sequencing import run as study
from workflows.thermal.thermal_response import (
    AMBIENT_K, ELEMENTS, EMISSIVITY, INITIAL_K, THICKNESSES, absorbed_flux, draw_temperature_strip,
)
from cvae_tps.plotting import FAMILY_COLORS, plt
from cvae_tps.thermal.enthalpy1d import Enthalpy1D


CONTINUOUS_N = study.CONTINUOUS_COUNTS
DISCRETE_N = (1, 2, 3, 4)
SNAPSHOT_S = 600  # Early cooling gives stronger profile contrast than the 1200 s snapshot.
# The baseline stack provides the LI-900, RTV, Nomex, and titanium fills.
# Use the current stack utility's ceramic teal for the explicit RCG coating.
MATERIAL_COLORS = {
    "RCG coating": FAMILY_COLORS["F1"],
    "LI-900": "#E9D4A8",
    "AETB-8": "#B8C9DF",
    "AETB-12": "#D6A45D",
    "RTV silicone": "#D78335",
    "Nomex felt": "#C9BBDC",
    "Ti-6Al-4V": "#8EAFC5",
}
METHODS = {
    "Discrete enumeration": dict(color="#294C70", linestyle="--", marker="o", markerfacecolor="none",
                                 markersize=6.1, markeredgewidth=1.05, zorder=4),
    "Proposed CVAE-based optimization": dict(
        color="#C45D32", linestyle="-", marker="s", markersize=3.7, markeredgewidth=.65, zorder=3),
}
BASELINE_STYLE = dict(color="#888888", linewidth=.75, linestyle=":")
PLOT_STYLE = {
    # Embed the Computer Modern faces directly in both exports.
    "text.usetex": False, "font.serif": ["cmr10"], "mathtext.fontset": "cm", "pdf.fonttype": 42,
    "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": "#65717C", "lines.linewidth": 1.12,
    "axes.labelpad": 4, "axes.formatter.use_mathtext": True,
    "figure.constrained_layout.use": False, "savefig.bbox": None,
}


@dataclass
class Configuration:
    n: int
    ids: tuple
    thickness_mm: np.ndarray
    mass: float
    peak_K: float
    peak_time_s: float | None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_design(row, n, case, data):
    ids = tuple(row["ids"])
    names = [study.NAMES[i] for i in ids]
    thickness_mm = np.array(row["thickness_mm"])
    require(len(ids) == len(thickness_mm) == n and row["sequence"] == names,
            f"Inconsistent material assignment or sublayer count for N={n}")
    insulation_mass = sum(case[3][i].density * d / 1000 for i, d in zip(ids, thickness_mm))
    fixed_mass = sum(m.density * d for m, d in zip(case[4], case[5])) - case[4][1].density * case[5][1]
    np.testing.assert_allclose([row["insulation_mass"], row["tps_mass"], row["total_mm"]],
                               [insulation_mass, insulation_mass + fixed_mass, thickness_mm.sum()], rtol=1e-12)
    merged = study.merged_regions(names, thickness_mm)
    require([r[0] for r in merged] == [r[0] for r in row["merged"]], "Inconsistent merged material order")
    np.testing.assert_allclose([r[1] for r in merged], [r[1] for r in row["merged"]], rtol=1e-12)
    residual = row["peak_K"] - data["rear_cap_K"]
    np.testing.assert_allclose(row["delta_to_cap_K"], residual, rtol=0., atol=1e-12)
    lower, upper = data["minimum_mm"], data["maximum_total_mm"]
    tol = data["geometry_tolerance_mm"]
    require(row["geometry_feasible"] and thickness_mm.min() >= lower - tol
            and thickness_mm.sum() <= upper + tol, f"Infeasible sublayer thicknesses for N={n}")
    require(row["thermal_feasible"] and residual <= data["thermal_tolerance_K"],
            f"Infeasible source-model rear temperature for N={n}")
    return Configuration(n, ids, thickness_mm, row["insulation_mass"], row["peak_K"], row.get("peak_time_s"))


def read_results(case, path=study.REFERENCE_RESULTS):
    data = json.loads(path.read_bytes())
    require(data["status"] == "complete" and data["materials"] == list(study.NAMES)
            and data["material_ids"] == list(study.IDS), "Unexpected study state or material ordering")
    np.testing.assert_allclose([data["rear_cap_K"], data["thermal_tolerance_K"], data["geometry_tolerance_mm"]],
                               [study.CAP, study.THERMAL_TOLERANCE_K, study.GEOMETRY_TOLERANCE_MM], rtol=1e-14)
    baseline = source_design(data["baseline_source_check"], 1, case, data)
    np.testing.assert_allclose([baseline.mass, baseline.thickness_mm[0]],
                               [data["baseline_insulation_mass_kg_m2"], THICKNESSES[1]*1000], rtol=1e-12)
    np.testing.assert_allclose(data["baseline_total_mm"], THICKNESSES.sum()*1000, rtol=1e-12)
    discrete, discrete_time = [], []
    cumulative = 0.
    best_seen = np.inf
    for n in DISCRETE_N:
        section = data["discrete"][str(n)]
        sequences = section["sequences"].values()
        require(len(sequences) == section["incremental"]["sequences"], "Incomplete discrete timing data")
        np.testing.assert_allclose(sum(row["wall_s"] for row in sequences), section["incremental"]["wall_s"],
                                   rtol=1e-12)
        candidates = [r["best"] for r in sequences if r["best"]] + section["inherited"]
        best_seen = min([best_seen, *[r["insulation_mass"] for r in candidates
                          if r["geometry_feasible"] and r["thermal_feasible"]]])
        point = source_design(section["best"], n, case, data)
        np.testing.assert_allclose(point.mass, best_seen, rtol=1e-12)
        cumulative += section["incremental"]["wall_s"]
        np.testing.assert_allclose(section["cumulative"]["wall_s"], cumulative, rtol=1e-12)
        discrete.append(point)
        discrete_time.append(cumulative)

    continuous, continuous_time = [], []
    for n in CONTINUOUS_N:
        section = data["continuous"][str(n)]
        runs = section["runs"]
        require(set(runs) == set("12345") and section["total"]["starts"] == 5,
                f"Expected five timed CVAE starts for N={n}")
        for key in ("iterations", "forwards", "adjoints", "wall_s"):
            np.testing.assert_allclose(section["total"][key], sum(r[key] for r in runs.values()), rtol=1e-12)
        candidates = []
        for run in runs.values():
            e = run["endpoint"]
            s = e.get("source", {})
            if (run["completed_continuation"] and e.get("thermal_feasible") and e.get("geometry_feasible")
                    and e.get("existence_feasible") and s.get("thermal_feasible") and s.get("geometry_feasible")):
                point = source_design(s, n, case, data)
                require(e["direct_ids"] == list(point.ids) and e["final"] == s["sequence"],
                        f"CVAE and source assignments disagree for N={n}")
                np.testing.assert_allclose(e["thickness_mm"], point.thickness_mm, rtol=0., atol=0.)
                np.testing.assert_allclose(e["insulation_mass"], point.mass, rtol=1e-12)
                require(e["peak_K"] - data["rear_cap_K"] <= data["thermal_tolerance_K"],
                        f"CVAE peak exceeds the study tolerance for N={n}")
                candidates.append((point.mass, run["start"], point))
        _, start, point = min(candidates, key=lambda candidate: candidate[:2])
        require(start == section["best_source_verified"], f"Saved CVAE winner differs for N={n}")
        if n >= 6:
            require(start == section["best_source_verified_both"],
                    f"CVAE winner changes after merging sublayers for N={n}")
        continuous.append(point)
        # The five-start search total already includes the completed repeat after checkpoint recovery.
        continuous_time.append(section["total"]["wall_s"])
        print(f"N={n}: start {start}, {point.mass:.9f} kg/m^2, five-start search "
              f"{section['total']['wall_s']:.3f} s", flush=True)
    return [baseline, *continuous], discrete, np.array(continuous_time), np.array(discrete_time)


def forward_histories(case, configurations):
    _, _, _, materials, fixed, thickness, elements, times, flux, initial, emissivity = case
    np.testing.assert_allclose(thickness, THICKNESSES, rtol=0., atol=1e-14)
    np.testing.assert_array_equal(elements, ELEMENTS)
    np.testing.assert_allclose([initial, initial, emissivity], [INITIAL_K, AMBIENT_K, EMISSIVITY])
    np.testing.assert_allclose(flux, absorbed_flux(times), rtol=0., atol=1e-9)
    fields = []
    for row in configurations:
        model = Enthalpy1D([fixed[0], *(materials[i] for i in row.ids), *fixed[2:]],
                          np.r_[thickness[0], row.thickness_mm*1e-3, thickness[2:]],
                          np.r_[elements[0], np.repeat(elements[1], row.n), elements[2:]],
                          solver_settings=study.SETTINGS, backend="packed")
        result = model.run(initial, times, incident_flux=flux, ambient=initial, emissivity=emissivity)
        history = np.asarray(result.temperature)
        peak_idx = np.argmax(history[:, -1])
        np.testing.assert_allclose(history[peak_idx, -1], row.peak_K, rtol=0., atol=2e-9)
        require(history[peak_idx, -1] - study.CAP <= study.THERMAL_TOLERANCE_K,
                f"Recomputed source peak exceeds the cap for N={row.n}")
        if row.peak_time_s is not None:
            np.testing.assert_allclose(times[peak_idx], row.peak_time_s, rtol=0., atol=1e-9)
        coordinates = np.asarray(model.mesh.coords)*1000
        edges = coordinates[model.offsets]
        expected_mm = np.r_[0., np.cumsum(np.r_[thickness[0]*1000, row.thickness_mm, thickness[2:]*1000])]
        np.testing.assert_allclose(edges, expected_mm, rtol=0., atol=1e-10)
        fields.append((coordinates, edges, history))
        print(f"Source forward N={row.n}: peak {history[peak_idx, -1]:.10f} K at {times[peak_idx]:g} s", flush=True)
    return times, fields


def snapshot_diagnostics(times, fields):
    depth = np.linspace(0., min(x[-1] for x, _, _ in fields), 1501)
    for time in (90, 180, 300, 600, 1200):
        i = np.flatnonzero(times == time).item()
        temperature = np.array([np.interp(depth, x, history[i]) for x, _, history in fields])
        difference = temperature - temperature[0]
        print(f"{time:4d} s: common span {np.ptp(temperature):.2f} K, baseline-to-CVAE max "
              f"{np.abs(difference).max():.2f} K, CVAE-to-CVAE max {np.ptp(temperature[1:], axis=0).max():.2f} K, "
              f"mean abs. depth differences {np.mean(np.abs(difference[1:]), axis=1).round(2)} K", flush=True)


def full_material_order(row):
    return ["RCG coating", *(study.NAMES[i] for i in row.ids), "RTV silicone", "Nomex felt",
            "RTV silicone", "Ti-6Al-4V"]


def plot_architecture(configurations, times, fields, snapshot_s=SNAPSHOT_S):
    fig = plt.figure(figsize=(7, 3.85), layout="none")
    ax = fig.add_axes([.158, .286, .644, .614])

    index = np.flatnonzero(times == snapshot_s).item()
    profiles = [history[index] for _, _, history in fields]
    lower_K = 10*np.floor(min(p.min() for p in profiles)/10)
    upper_K = 10*np.ceil(max(p.max() for p in profiles)/10)
    norm = Normalize(lower_K, upper_K)
    y_centers = np.arange(len(configurations))[::-1]
    height = .56
    band_height, band_gap = .25*height, .045
    mass_x, reduction_x = 1.065, 1.236
    ax.text(mass_x, 1.015, "Insulation mass\n" + r"[kg/m$^2$]", transform=ax.transAxes,
            ha="center", va="bottom")
    ax.text(reduction_x, 1.015, "Reduction\n" + r"[$\%$]", transform=ax.transAxes, ha="center", va="bottom")

    used_materials = set()
    for i, (row, (x, edges, _), profile, center) in enumerate(zip(configurations, fields, profiles, y_centers)):
        lower = center - height/2
        materials = full_material_order(row)
        used_materials.update(materials)
        physical = np.array([a != b for a, b in zip(materials[:-1], materials[1:])])
        for a, b, name in zip(edges[:-1], edges[1:], materials):
            ax.add_patch(Rectangle((a, lower), b - a, height, facecolor=MATERIAL_COLORS[name], edgecolor="none"))
        ax.add_patch(Rectangle((edges[0], lower), edges[-1], height, fill=False, edgecolor=".23", linewidth=.55))
        ax.vlines(edges[1:-1][physical], lower, lower+height, color=".23", linewidth=.55)
        ax.vlines(edges[1:-1][~physical], lower, lower+height, color=".23", linewidth=.48, linestyle=(0, (3, 2)))

        label = r"Baseline ($N=1$)" if i == 0 else rf"$N={row.n}$"
        ax.text(-.025, center, label, transform=ax.get_yaxis_transform(), ha="right", va="center")
        reduction = 100 * (1 - row.mass / configurations[0].mass)
        ax.text(mass_x, center, f"{row.mass:.4f}", transform=ax.get_yaxis_transform(), ha="center", va="center")
        ax.text(reduction_x, center, f"{reduction:.2f}", transform=ax.get_yaxis_transform(), ha="center", va="center")
        plot_edges = np.r_[edges[0], edges[1:-1][physical], edges[-1]]
        strip = draw_temperature_strip(ax, x, profile, plot_edges, norm, bottom=lower-band_gap-band_height,
                                       height=band_height, vector=True)

    ax.set(xlim=(0, 32), ylim=(-.54, y_centers[0]+.38), yticks=[], xlabel=r"Through-thickness coordinate $x$ [mm]")
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.tick_params(axis="x", length=2.3, pad=2.4)
    fig.legend(handles=[Patch(facecolor=MATERIAL_COLORS[name], edgecolor=".23", linewidth=.5, label=name)
                        for name in MATERIAL_COLORS if name in used_materials],
               loc="center", bbox_to_anchor=(.5, .157), ncols=len(used_materials),
               handlelength=1.15, handleheight=.75, handletextpad=.42, columnspacing=1.09)
    cax = fig.add_axes([.269, .105, .42, .020])
    bar = fig.colorbar(strip, cax=cax, orientation="horizontal", label=rf"Temperature at $t={snapshot_s:g}$ s [K]")
    bar.set_ticks(np.arange(lower_K, upper_K+10, 10))
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(length=2.3, pad=2.)
    bar.ax.xaxis.labelpad = 2.5
    return fig


def plot_scalability(results):
    configurations, discrete, continuous_time, discrete_time = results
    baseline, *continuous = configurations
    fig, (mass, runtime) = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True, layout="none")
    fig.subplots_adjust(left=.204, right=.97, top=.853, bottom=.115, hspace=.40)
    mass.axhline(baseline.mass, **BASELINE_STYLE)
    for style, designs, time in zip(METHODS.values(), (discrete, continuous), (discrete_time, continuous_time)):
        counts = [row.n for row in designs]
        for ax, values in ((mass, [row.mass for row in designs]), (runtime, time)):
            ax.plot(counts, values, color=style["color"], linestyle=style["linestyle"], zorder=2)
            ax.plot(counts, values, **{**style, "linestyle": "none"})

    mass.set(ylim=(3.383, 3.626), yticks=[3.40, 3.45, 3.50, 3.55, 3.60],
             ylabel=r"Insulation areal mass [kg/m$^2$]")
    runtime.set(xlim=(.61, 8.40), ylim=(.38, 3800.), yscale="log", ylabel="Optimization time [s]",
                xlabel=r"Number of insulation sublayers $N$")
    runtime.xaxis.set_major_locator(FixedLocator([1, *CONTINUOUS_N]))
    for ax, letter in ((mass, "a"), (runtime, "b")):
        ax.text(0, 1.045, rf"$\mathbf{{({letter})}}$", transform=ax.transAxes, fontsize=9.5, va="bottom")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E2E2", linewidth=.45)
        ax.tick_params(axis="both", length=2.6, pad=2.3)
    for n, elapsed, dt, offset in zip((2, 3, 4), discrete_time[1:], continuous_time, ((-6, 5), (-6, 5), (7, 1))):
        runtime.annotate(rf"${elapsed/dt:.1f}\times$", (n, elapsed), xytext=offset,
                         textcoords="offset points", ha="right" if offset[0] < 0 else "left", va="bottom",
                         color="#333333", fontsize=8)

    handles = [Line2D([], [], label=method, **style) for method, style in METHODS.items()]
    legend_style = dict(loc="upper left", fontsize=7.7, handlelength=1.32, handletextpad=.45,
                        labelspacing=.31, borderaxespad=0.)
    fig.legend(handles=handles, bbox_to_anchor=(.19, .988), **legend_style)
    fig.legend(handles=[Line2D([], [], label="Baseline (LI-900)", **BASELINE_STYLE)],
               bbox_to_anchor=(.57, .988), **legend_style)
    return fig


def save_study_figure(figure, output, stem):
    figure.savefig(output / f"{stem}.pdf")
    figure.savefig(output / f"{stem}.png", dpi=600)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=study.REFERENCE_RESULTS)
    parser.add_argument("--history", type=Path, help="Previously saved architecture histories")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compute-history", action="store_true",
                        help="Evaluate source temperature histories at the saved geometries")
    args = parser.parse_args()
    if args.compute_history and args.history:
        parser.error("Choose --compute-history or --history")
    output = output_directory(args.output, "example_03_layer_sequencing/plots")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    case = study.load_case()
    results = read_results(case, args.results)
    if args.compute_history:
        times, fields = forward_histories(case, results[0])
        arrays = {f"{key}_{i}": values for i, field in enumerate(fields)
                  for key, values in zip(("x_mm", "edges_mm", "temperature_K"), field)}
        np.savez_compressed(output / "architecture_history.npz", times_s=times, **arrays)
        snapshot_diagnostics(times, fields)
    if args.history:
        with np.load(args.history, allow_pickle=False) as saved:
            times = saved["times_s"]
            fields = [tuple(saved[f"{key}_{i}"] for key in ("x_mm", "edges_mm", "temperature_K"))
                      for i in range(len(results[0]))]
    with rc_context(PLOT_STYLE):
        if args.compute_history or args.history:
            save_study_figure(plot_architecture(results[0], times, fields), figures, "architecture")
        save_study_figure(plot_scalability(results), figures, "scalability")


if __name__ == "__main__":
    main()
