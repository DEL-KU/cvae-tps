"""Figures 16 and 17. Heating profiles, mass, rear temperature and energy."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from matplotlib import rc_context
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.paths import output_directory
from cvae_tps.plotting import FAMILY_COLORS, PNG_DPI, plt
from studies.example_02_temperature_dependence.run import DEFAULT_ARCHIVE, MODELS, TASK, read_json


PULSE_NAMES = {"A": "Short", "B": "Original", "C": "Long"}
MODEL_NAMES = {"constant": "Constant properties", "dependent": "Temperature dependent"}
MODEL_COLOR = {"constant": "#AD5035", "dependent": FAMILY_COLORS["F1"]}
PULSE_COLOR = {"A": FAMILY_COLORS["F5"], "B": FAMILY_COLORS["F2"], "C": FAMILY_COLORS["F3"]}
PULSE_LINE = {"A": "-", "B": "--", "C": "-."}
SINGLE_COLUMN_STYLE = {
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.5,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "axes.labelpad": 4,
    "axes.edgecolor": "#65717C",
    "savefig.bbox": None,
}


def panel_pair():
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.25), layout="none")
    fig.subplots_adjust(left=.193, right=.971, top=.929, bottom=.14, hspace=.47)
    for ax, label in zip(axes, ("a", "b")):
        ax.text(0., 1.045, rf"\textbf{{({label})}}", transform=ax.transAxes, fontsize=9, va="bottom")
        ax.set_axisbelow(True)
    return fig, axes


def plot_masses(ax, profiles, selected):
    x = np.arange(len(profiles))
    for i, model in enumerate(MODELS):
        masses = [selected[p, model]["mass_kg_m2"] for p in profiles]
        rects = ax.bar(x + (i - .5) * .34, masses, width=.32, color=MODEL_COLOR[model], label=MODEL_NAMES[model])
        ax.bar_label(rects, fmt="%.2f", padding=2, fontsize=7.5)
    ax.set_xticks(x, [PULSE_NAMES[key] for key in profiles])
    ax.set(xlim=(-.52, len(x) - .48), ylim=(0, 5.3), yticks=np.arange(6))
    ax.grid(axis="y", linewidth=.45, alpha=.48)


def legend(fig, *, markers=False):
    if markers:
        handles = [Line2D([], [], color=MODEL_COLOR[m], marker="o" if m == "constant" else "s",
                          label=MODEL_NAMES[m], linestyle="none") for m in MODELS]
    else:
        handles = [Patch(color=MODEL_COLOR[m], label=MODEL_NAMES[m]) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.571, .016), ncol=2,
               handlelength=1.35, columnspacing=1.3, handletextpad=.45, borderaxespad=0.)


# Figure 16 compares optimized masses under three equal-energy pulses.
def loading_and_mass(metadata, selected):
    fig, (load, mass) = panel_pair()
    profiles = metadata["profiles"]
    duration = max(spec["pulse_s"] for spec in profiles.values())
    step_times = time_grid(metadata["settings"]["time_segments_s"], metadata["settings"]["temporal_refinement"])
    plot_times = np.linspace(0., duration, 600)
    loads = []
    for profile, spec in profiles.items():
        flux = incident_flux(plot_times, spec["pulse_s"], spec["peak_W_m2"])
        load.plot(plot_times, flux / 1e3, color=PULSE_COLOR[profile], linestyle=PULSE_LINE[profile],
                  label=PULSE_NAMES[profile])
        sampled_flux = incident_flux(step_times, spec["pulse_s"], spec["peak_W_m2"])
        loads.append(sampled_flux[1:] @ np.diff(step_times))
    np.testing.assert_allclose(loads, loads[0], rtol=1e-12)
    load.text(.97, .94, rf"$Q={loads[0] / 1e6:.2f}\,\mathrm{{MJ/m^2}}$",
              ha="right", va="top", transform=load.transAxes)
    load.legend(loc="upper right", bbox_to_anchor=(1., .77), borderaxespad=.25,
                handlelength=2., handletextpad=.5, labelspacing=.27)
    load.set(xlim=(0, duration * 1.02), ylim=(0, 65), xticks=np.linspace(0, duration, 5),
             yticks=[0, 15, 30, 45, 60], xlabel="Time [s]", ylabel=r"Incident flux [kW/m$^2$]")
    plot_masses(mass, profiles, selected)
    mass.set_ylabel(r"Areal mass [kg/m$^2$]")
    legend(fig)
    return fig


# Figure 17 compares rear temperatures and the absorbed and radiated energy.
def feasibility_and_absorption(metadata, selected):
    fig, (rear, energy) = panel_pair()
    profiles = metadata["profiles"]
    x = np.arange(len(profiles))
    allowable = metadata["base_config"]["constraints"]["allowable_rear_K"]
    for model in MODELS:
        peaks = [selected[p, model]["source"]["peak_rear_K"] for p in profiles]
        rear.plot(x, peaks, marker="o" if model == "constant" else "s", color=MODEL_COLOR[model])
        if model == "constant":
            for position, value in zip(x, peaks):
                rear.annotate(f"{value:.1f}", (position, value), xytext=(0, 5), textcoords="offset points",
                              ha="center", color=MODEL_COLOR[model], fontsize=7.5)
    rear.axhline(allowable, linestyle=(0, (3.5, 2.5)), color="#69727A", linewidth=.8, zorder=0)
    rear.annotate(f"{allowable:g} K limit", (1, allowable), xycoords=("axes fraction", "data"),
                  xytext=(-3, -3), textcoords="offset points", va="top", ha="right", color="#47515B",
                  fontsize=7.5)
    rear.set_xticks(x, [PULSE_NAMES[key] for key in profiles])
    peak_max = max(row["source"]["peak_rear_K"] for row in selected.values())
    upper = np.ceil(peak_max / 5) * 5
    rear.set(ylim=(364, max(380, upper)), xlim=(-.52, len(x) - .48),
             yticks=np.arange(365, upper + 1, 5), ylabel="Peak rear temperature [K]")

    # Use each pulse's constant-property design for both energy bars.
    absorbed_swatches, radiated_swatches = [], []
    for i, (model, law) in enumerate(zip(MODELS, ("own", "source"))):
        runs = [selected[p, "constant"][law] for p in profiles]
        absorbed = np.array([run["heating_absorbed_J_m2"] for run in runs]) / 1e6
        radiated = np.array([run["heating_radiated_J_m2"] for run in runs]) / 1e6
        np.testing.assert_allclose(absorbed + radiated, 1.80, rtol=0, atol=1e-12)

        color = MODEL_COLOR[model]
        light_color = tuple(.55 + .45 * channel for channel in to_rgb(color))
        positions = x + (i - .5) * .34
        absorbed_bars = energy.bar(positions, absorbed, width=.32, color=color)
        radiated_bars = energy.bar(positions, radiated, width=.32, bottom=absorbed, color=light_color)
        energy.bar_label(absorbed_bars, fmt="%.2f", label_type="center", fontsize=7.5, color="white")
        energy.bar_label(radiated_bars, fmt="%.2f", label_type="center", fontsize=7.5)
        absorbed_swatches.append(Patch(facecolor=color))
        radiated_swatches.append(Patch(facecolor=light_color))

    energy.set_xticks(x, [PULSE_NAMES[key] for key in profiles])
    energy.set(xlim=(-.52, len(x) - .48), ylim=(0, 1.90), yticks=[0, .6, 1.2, 1.8],
               ylabel=r"Energy per unit area [MJ/m$^2$]")
    energy.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    energy.grid(axis="y", linewidth=.45, alpha=.48)
    energy.legend([tuple(absorbed_swatches), tuple(radiated_swatches)],
                  ["Net absorbed", "Net radiative rejection"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)},
                  loc="lower right", bbox_to_anchor=(1., 1.045), ncols=2,
                  handlelength=1.8, handletextpad=.45, columnspacing=1.1, borderaxespad=0., borderpad=0.,
                  fontsize=7)
    legend(fig, markers=True)
    return fig


def export(fig, directory, name):
    pdf = directory / f"{name}.pdf"
    fig.savefig(pdf, format="pdf")
    plt.close(fig)
    subprocess.run(["pdftoppm", "-r", str(PNG_DPI), "-png", "-singlefile", str(pdf),
                    str(pdf.with_suffix(""))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, help="Destination for regenerated figures")
    args = parser.parse_args()
    output = output_directory(args.output, TASK + "/plots")
    metadata = read_json(args.results / "configuration.json")
    selected = {(row["profile"], row["model"]): row for row in read_json(args.results / "selected.json")}
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with rc_context(SINGLE_COLUMN_STYLE):
        export(loading_and_mass(metadata, selected), figures, "loading_mass")
        export(feasibility_and_absorption(metadata, selected), figures, "feasibility_energy")


if __name__ == "__main__":
    main()
