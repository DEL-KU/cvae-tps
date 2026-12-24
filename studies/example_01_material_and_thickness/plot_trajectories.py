"""Combine the saved insulation and backing fields without numerical solves."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from cvae_tps.optimization.tps_design import ROOT
from studies.example_01_material_and_thickness.plot_backing_trajectories import (
    PATH_COLOR, PATH_STYLES, backing_figure, save_trajectory_figure, saved_paths,
)
from studies.example_01_material_and_thickness.plot_insulation_trajectories import insulation_figure
from cvae_tps.plotting import plt


CAPTION = (
    "Saved simultaneous optimization trajectories for (a) thermal insulation and (b) structural backing, "
    "shown as two-dimensional orthographic latent-space projections. Legend pairs give the initial "
    "insulation and backing materials for each run. Both panels share one normalized areal-mass scale. "
    "The insulation field uses {insulation} saved conditional thickness optimizations with PEKK-A backing fixed. "
    "The backing field uses {backing} saved conditional optimizations with AETB-8 insulation fixed, "
    "optimizing thicknesses and the backing freedom hidden by the projection. All original constraints apply. "
    "Contours use piecewise-linear interpolation. Inset numbers denote accepted MMA iterations, "
    "grouped where they coincide at Al 2219."
)


def combined_figure(sites, insulation, backing):
    values = [row["mass"] for _, _, samples in (insulation, backing) for row in samples
              if row["mass"] is not None and any(a["success"] for a in row["attempts"])]
    levels = np.linspace(min(values), max(values), 9)
    fig = plt.figure(figsize=(10.2, 3.45), layout="none")
    left = fig.add_axes([.19, .075, .415, .86])
    right = fig.add_axes([.57, .115, .415, .86])
    insulation_figure(sites, *insulation, ax=left, field_levels=levels, decorations=False)
    aetb12 = next(text for text in left.texts if text.get_text() == "AETB-12")
    aetb12.set_position((-8, 1))
    aetb12.set_horizontalalignment("right")
    backing_figure(sites, *backing, ax=right, field_levels=levels, decorations=False)
    for ax in (left, right):
        orange = next(line for line in ax.lines
                      if line.get_zorder() == 5 and line.get_color() == PATH_STYLES[1][0])
        orange.set_linewidth(1.65)
    for ax, label in ((left, "(a) Thermal insulation"), (right, "(b) Structural backing")):
        position = ax.get_position()
        fig.text((position.x0 + position.x1) / 2, .012, label,
                 ha="center", va="bottom", fontsize=11)

    labels = ("LI-900 / Ti-6Al-4V", "LI-900 / PEEK", "AETB-12 / Al 2219")
    handles = [Line2D([], [], color=color, linestyle=style,
                      linewidth=1.65 if color == PATH_STYLES[1][0] else 1.25, label=label)
               for (color, style), label in zip(PATH_STYLES, labels)]
    handles.extend([
        Line2D([], [], color=PATH_COLOR, marker="o", markerfacecolor="white",
               linestyle="none", markersize=7.2, label="Initial"),
        Line2D([], [], color=PATH_COLOR, marker="s", markerfacecolor="white",
               linestyle="none", markersize=4.5, label="Final"),
        Line2D([], [], color=PATH_COLOR, marker="o", markerfacecolor="#BECBC9",
               linestyle="none", markersize=4.5, label="Other admissible material"),
    ])
    legend = fig.legend(handles=[handles[i] for i in (0, 3, 1, 4, 2, 5)], ncols=3,
               loc="upper center", bbox_to_anchor=(.50, .91), fontsize=8,
               handlelength=1.7, handletextpad=.45, columnspacing=1.1, frameon=False)
    cax = fig.add_axes([.505, .66, .25, .025])
    field = next(collection for collection in right.collections if hasattr(collection, "levels")
                 and collection.get_zorder() == 1)
    colorbar = fig.colorbar(field, cax=cax, orientation="horizontal",
                            label=r"Conditionally optimized mass, $M/M_0$", ticks=MaxNLocator(4))
    colorbar.ax.xaxis.set_label_position("top")
    colorbar.ax.xaxis.label.set_fontsize(9)
    colorbar.ax.tick_params(labelsize=8, length=2.4, pad=2)
    colorbar.outline.set_linewidth(.55)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    peek = next(text for text in right.texts if text.get_text() == "PEEK")
    legend_top = max(text.get_window_extent(renderer).y1 for text in legend.get_texts())
    shift = (peek.get_window_extent(renderer).y1 - legend_top) / fig.bbox.height
    content = [*left.lines, *left.texts, *right.lines, *right.texts, *fig.texts]
    bounds = [artist.get_window_extent(renderer) for artist in content]
    content_center = (min(box.x0 for box in bounds) + max(box.x1 for box in bounds)) / 2
    legend.set_bbox_to_anchor((content_center / fig.bbox.width, 1.01 + shift), transform=fig.transFigure)
    return fig


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/example_01_material_and_thickness")
    parser.add_argument("--insulation-field", type=Path)
    parser.add_argument("--backing-field", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "example_01_material_and_thickness/plots") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    results = args.results
    panels = []
    for layer, name in enumerate(("insulation", "backing")):
        ids, paths = saved_paths(results, layer=layer)
        samples = json.loads((getattr(args, f"{name}_field") or ROOT / f"artifacts/example_01_material_and_thickness/{name}_projection.json").read_text())
        panels.append((ids, paths, samples))
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text())
    checkpoint = ROOT / config["checkpoint_directory"]
    with np.load(checkpoint / "model.pt", allow_pickle=False) as arrays:
        seed = str(json.loads(str(arrays["__metadata__"]))["seed"])
    with (checkpoint / "latent_coordinates.csv").open(newline="") as stream:
        sites = {row["material_state_id"]: np.array([float(row[f"xi_{i}"]) for i in (1, 2, 3)])
                 for row in csv.DictReader(stream) if row["seed"] == seed}
    with rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
        fig = combined_figure(sites, *panels)
        caption = CAPTION.format(insulation=len(panels[0][2]), backing=len(panels[1][2]))
        save_trajectory_figure(fig, output / "combined_material_trajectories", caption)
        plt.close(fig)


if __name__ == "__main__":
    main()
