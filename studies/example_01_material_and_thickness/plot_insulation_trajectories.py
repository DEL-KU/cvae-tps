"""Plot saved insulation trajectories and the computed conditional mass field."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial import ConvexHull

from studies.example_01_material_and_thickness.insulation_projection import projection
from cvae_tps.optimization.tps_design import ROOT
from studies.example_01_material_and_thickness.plot_backing_trajectories import (
    PATH_COLOR, PATH_STYLES, arrow_on_path, draw_mass_field, save_trajectory_figure, saved_paths,
)
from studies.example_01_material_and_thickness.plot_configurations import MATERIAL_STYLES
from cvae_tps.plotting import plt


CAPTION = (
    "Saved simultaneous optimization trajectories projected onto the plane defined by the three admissible insulation materials. "
    "Trajectory colors and line styles match the corresponding runs in the backing figure. "
    "The LI-900 to AETB-8 portions overlap geometrically. All accepted latent coordinates are retained. "
    "Contours interpolate {sample_count} conditional thickness optimization results with PEKK-A backing fixed and the original thermal and geometric constraints. "
    "The original trajectories also vary backing material. Open circles and squares denote initial and final insulation coordinates."
)
STYLES = {**MATERIAL_STYLES, "myers2000_aetb12": ("AETB-12", "#E7C0B8")}
OFFSETS = {"myers2000_li900": (-8, 2), "myers2000_aetb8": (4, -10), "myers2000_aetb12": (6, 5)}


def insulation_figure(sites, ids, paths, samples, *, ax=None, field_levels=None, decorations=True):
    origin, basis = projection(sites)
    anchors = (np.stack([sites[key] for key in ids])-origin) @ basis
    boundary = anchors[ConvexHull(anchors).vertices]
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="none")
        fig.subplots_adjust(left=.06, right=.96, bottom=.18, top=.97)
    else:
        fig = ax.figure
    field = draw_mass_field(ax, samples, levels=field_levels)
    ax.fill(*boundary.T, facecolor="none", edgecolor="#87979F", linewidth=.7, zorder=3)
    for index, (raw, (color, style)) in enumerate(zip(paths, PATH_STYLES)):
        if np.max(np.linalg.norm(raw-raw[0], axis=1)) < 1e-9:
            continue
        points = (raw-origin) @ basis
        ax.plot(*points.T, color=color, linestyle=style, linewidth=1.7 if index==0 else 1.1, zorder=5)
        arrow_on_path(ax, points, (.28, .66, .43)[index], 5, color)
    for key, point in zip(ids, anchors):
        initial = any(np.linalg.norm(sites[key]-raw[0]) < 1e-9 for raw in paths)
        final = any(np.linalg.norm(sites[key]-raw[-1]) < 1e-9 for raw in paths)
        label, color = STYLES[key]
        ax.plot(*point, marker="s" if final else "o", linestyle="none",
                markersize=4.5 if final else 7.2, markerfacecolor="white" if initial else color,
                markeredgecolor=PATH_COLOR, markeredgewidth=.75, zorder=7)
        offset = OFFSETS[key]
        ax.annotate(label, point, xytext=offset, textcoords="offset points", fontsize=10,
                    ha="right" if offset[0]<0 else "left", va="center", annotation_clip=False, zorder=8)
    ax.set(xlim=(-.045,.385), ylim=(-.025,.26), aspect="equal")
    ax.set_axis_off()
    if field is not None and decorations:
        cax = ax.inset_axes([.15,.035,.21,.010], transform=ax.transData)
        colorbar=fig.colorbar(field,cax=cax,orientation="horizontal",ticks=MaxNLocator(4),
                              label=r"Normalized areal mass, $M/M_0$")
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.ax.xaxis.label.set_fontsize(9)
        colorbar.ax.tick_params(labelsize=8,length=2.4,pad=2)
        colorbar.outline.set_linewidth(.55)
    if not decorations:
        return fig
    handles = [
        Line2D([], [], color=color, linestyle=style, linewidth=1.25, label=f"{STYLES[key][0]} start")
        for key, (color, style) in zip(
            ("myers2000_li900", "myers2000_li900", "myers2000_aetb12"), PATH_STYLES)
    ]
    handles += [Line2D([],[],color=PATH_COLOR,marker="o",mfc="white",ls="none",markersize=7.2,label="Initial"),
                Line2D([],[],color=PATH_COLOR,marker="s",mfc="white",ls="none",markersize=4.5,label="Final")]
    fig.legend(handles=[handles[i] for i in (0,3,1,4,2)],loc="lower center",bbox_to_anchor=(.5,.02),ncols=3,
               fontsize=8,columnspacing=1.0,handlelength=1.6,handletextpad=.4)
    return fig


def main():
    from cvae_tps.paths import output_directory

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field",type=Path,default=ROOT/"artifacts/example_01_material_and_thickness/insulation_projection.json")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--results",type=Path,default=ROOT/"artifacts/example_01_material_and_thickness")
    args=parser.parse_args()
    output = output_directory(args.output, "example_01_material_and_thickness/plots") / "figures"
    ids,paths=saved_paths(args.results,layer=0)
    config=json.loads((ROOT/"configs/tps_optimization.json").read_text())
    checkpoint=ROOT/config["checkpoint_directory"]
    with np.load(checkpoint/"model.pt",allow_pickle=False) as arrays:
        seed=str(json.loads(str(arrays["__metadata__"]))["seed"])
    with (checkpoint/"latent_coordinates.csv").open(newline="") as stream:
        sites={r["material_state_id"]:np.array([float(r[f"xi_{i}"]) for i in (1,2,3)])
               for r in csv.DictReader(stream) if r["seed"]==seed}
    samples=json.loads(args.field.read_text())
    caption = CAPTION.format(sample_count=len(samples))
    with rc_context({"figure.constrained_layout.use":False,"figure.autolayout":False}):
        fig=insulation_figure(sites,ids,paths,samples)
        stem=output/"insulation_material_trajectories"
        save_trajectory_figure(fig, stem, caption)
        plt.close(fig)


if __name__=="__main__":
    main()
