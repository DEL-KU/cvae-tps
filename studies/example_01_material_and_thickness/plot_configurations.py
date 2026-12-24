"""Render saved configuration snapshots or compute them in an explicit step.

Run from the repository root with `python -m studies.example_01_material_and_thickness.plot_configurations`.
"""

import argparse
import csv
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
import numpy as np

from studies.example_01_material_and_thickness.run import STRATEGIES
from cvae_tps.optimization.tps_design import ROOT, evaluator_factory
from workflows.thermal.plot_stack import draw_layer
from workflows.thermal.thermal_response import LAYER_LEADER_STYLE, draw_temperature_strip
from cvae_tps.plotting import plt


MATERIAL_STYLES = {
    "myers2000_li900": ("LI-900", "#E4C995"),
    "myers2000_aetb8": ("AETB-8", "#B8C9DF"),
    "kurz2021_peek_plate": ("PEEK", "#97B7A0"),
    "hanemann2025_pekk_a": ("PEKK-A", "#BBA8CF"),
}


def load_designs(summary):
    with summary.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    verified = {(row["start_id"], row["strategy"]) for row in rows
                if row["phase"] == "verification" and row["verified_physical_feasible"] == "True"}
    winners = [min((row for row in rows if row["phase"] == "optimization"
                    and row["strategy"] == strategy and (row["start_id"], strategy) in verified),
                   key=lambda row: float(row["final_mass_kg_m2"]))
               for strategy in STRATEGIES.values()]
    start_id = winners[-1]["start_id"]
    initial = next(row for row in rows if row["phase"] == "screening" and row["start_id"] == start_id)
    extended = {(row["start_id"], row["strategy"]): row for row in rows if row["phase"] == "extended_duration"}
    return [initial, *winners], [extended[row["start_id"], row["strategy"]] for row in winners]


def solve_snapshots(config, designs, refined):
    make_evaluator, groups, _, _ = evaluator_factory(config)
    (grid,) = {(int(row["spatial_refinement"]), int(row["time_refinement"]), float(row["final_time_s"]))
               for row in refined}
    spatial, temporal, horizon = grid
    evaluator = make_evaluator(spatial_refinement=spatial, time_refinement=temporal,
                               final_time=horizon, verification=True)
    variables = evaluator.variables
    coordinates, histories = [], []
    for row in designs:
        if tuple(map(tuple, json.loads(row["material_ids_by_layer"]))) != groups:
            raise ValueError("Saved weight order differs from the thermal evaluator's material order")
        thickness = np.array(json.loads(row["thickness_mm"])) / 1000
        x = variables.pack(thickness / variables.baseline_m, json.loads(row["weights"]))
        result = evaluator.evaluate(x)
        mass = result.values[0] * evaluator.mass_scale
        np.testing.assert_allclose(mass, float(row["final_mass_kg_m2"]), rtol=1e-10)
        coordinates.append(np.asarray(evaluator.stack.coordinates(variables.design(x))) * 1000)
        histories.append(result.history.temperature)
        print(f"{row['strategy'] or 'Initial'} ({row['start_id']}) forward solve complete", flush=True)

    peaks = [int(np.argmax(temperature[:, -1])) for temperature in histories]
    for peak, temperature, saved in zip(peaks[1:], histories[1:], refined):
        np.testing.assert_allclose(evaluator.times[peak], float(saved["peak_rear_time_s"]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(temperature[peak, -1], float(saved["peak_rear_K"]), atol=1e-6, rtol=0)
    index = peaks[-1]
    return evaluator.times[index], np.stack(coordinates), np.stack(histories)[:, index], evaluator.stack.offsets


def plot_configurations(designs, bounds, temperatures, norm, *, coordinates=None, peak_labels=None):
    """Draw nodal temperatures or reuse rendered RGB strips with their original norm."""
    if peak_labels is None:
        if coordinates is None:
            raise ValueError("Supply peak temperature labels when reusing rendered strips")
        peak_labels = [rf"$T_{{\max}} = {temperature.max():.2f}$ K" for temperature in temperatures]

    fig, ax = plt.subplots(figsize=(6.08, 3.55), layout="none")
    fig.subplots_adjust(left=.055, right=.915, bottom=.26, top=.98)
    row_pitch, strip_height, strip_gap = 1.85, .20, .05
    max_thickness = bounds[:, -1].max()
    right_limit = 5 * np.ceil(max_thickness / 5)
    color_scale = ScalarMappable(norm=norm, cmap="magma")
    for i, (row, edges, temperature, peak_label) in enumerate(zip(designs, bounds, temperatures, peak_labels)):
        bottom = (len(designs) - 1 - i) * row_pitch
        header = bottom + 1.22
        strip_top = bottom - strip_gap
        strip_bottom = strip_top - strip_height
        if coordinates is None:
            ax.imshow(temperature, extent=(edges[0], edges[-1], strip_bottom, strip_top),
                      aspect="auto", interpolation="none")
            ax.vlines(edges[1:-1], strip_bottom, strip_top, color="white", linewidth=.8, alpha=.85)
        else:
            draw_temperature_strip(ax, coordinates[i], temperature, edges, norm,
                                   bottom=strip_bottom, height=strip_height)
        ax.text(max_thickness + .30, (strip_bottom + strip_top) / 2, peak_label,
                va="center", fontsize=8)
        materials = json.loads(row["selected_material_ids"])
        labels = json.loads(row["selected_materials"])
        for layer, (left, right, material) in enumerate(zip(edges[:-1], edges[1:], materials)):
            label, color = MATERIAL_STYLES.get(material, (labels[layer], "#C2CBD1"))
            width = right - left
            midpoint = (left + right) / 2
            draw_layer(ax, left, width, color, bottom=bottom)
            if layer == 0:
                ax.text(midpoint, bottom + .5, f"{label}, {width:.2f} mm",
                        ha="center", va="center", fontsize=9.5)
            else:
                label_x = min(left - .30, right_limit - 4.60)
                ax.annotate(f"{label}, {width:.2f} mm", xy=(midpoint, bottom + 1),
                            xytext=(label_x, header), ha="right", va="center", fontsize=8,
                            arrowprops={**LAYER_LEADER_STYLE, "linewidth": .6, "relpos": (1, .2),
                                        "shrinkA": 2, "shrinkB": 0})
        label = row["strategy"] or "Initial"
        ax.text(0, header, rf"\textbf{{{label}}}", va="center", fontsize=10)
        ax.text(right_limit, header, rf"{float(row['final_mass_kg_m2']):.3f} kg/m$^2$",
                ha="right", va="center", fontsize=9)

    ax.set(xlim=(0, right_limit), ylim=(-.40, (len(designs) - 1) * row_pitch + 1.46),
           yticks=[], xlabel=r"Through-thickness coordinate $x$ (mm)")
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.tick_params(axis="x", labelsize=9, length=2.5, pad=3)
    ax.xaxis.label.set_fontsize(10)
    ax.xaxis.labelpad = 3
    cax = fig.add_axes([.27, .108, .43, .021])
    interior = [t for t in MultipleLocator(10).tick_values(norm.vmin, norm.vmax)
                if norm.vmin + 3 < t < norm.vmax - 3]
    colorbar = fig.colorbar(color_scale, cax=cax, orientation="horizontal", label="Temperature (K)")
    colorbar.set_ticks([norm.vmin, *interior, norm.vmax],
                       labels=[f"{norm.vmin:.2f}", *(f"{t:g}" for t in interior), f"{norm.vmax:.2f}"])
    colorbar.ax.tick_params(labelsize=8, length=2, pad=2)
    colorbar.ax.xaxis.label.set_fontsize(9)
    colorbar.ax.xaxis.labelpad = 2
    return fig


def save_configurations(fig, output, time):
    stem = output / "optimized_configurations"
    caption = (f"Through-thickness temperatures at t* = {time:g} s, when the simultaneous design "
               "reached its peak rear-surface temperature.")
    # Keep the explicit axes positions when Matplotlib restores the layout after a tight export.
    with rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
        fig.savefig(stem.with_suffix(".pdf"), metadata={"Subject": caption})
        fig.savefig(stem.with_suffix(".png"), dpi=600, metadata={"Description": caption})



def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/example_01_material_and_thickness")
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--compute-snapshots", action="store_true", help="Evaluate four saved designs on the thermal grid")
    modes.add_argument("--snapshots", type=Path, help="Render a previously evaluated snapshot .npz")
    args = parser.parse_args()
    output = output_directory(args.output, "example_01_material_and_thickness/configurations")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    designs, refined = load_designs(args.results / "design_summary.csv")
    if args.compute_snapshots:
        config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
        time, coordinates, temperatures, offsets = solve_snapshots(config, designs, refined)
        np.savez_compressed(output / "configuration_snapshots.npz", time_s=time,
                            coordinates_mm=coordinates, temperatures_K=temperatures, offsets=offsets)
    else:
        with np.load(args.snapshots, allow_pickle=False) as saved:
            time, coordinates, temperatures, offsets = (saved[k] for k in
                ("time_s", "coordinates_mm", "temperatures_K", "offsets"))
    bounds = coordinates[:, offsets]
    norm = Normalize(float(temperatures.min()), float(temperatures.max()))
    fig = plot_configurations(designs, bounds, temperatures, norm, coordinates=coordinates)
    save_configurations(fig, figures, float(time))
    plt.close(fig)


if __name__ == "__main__":
    main()
