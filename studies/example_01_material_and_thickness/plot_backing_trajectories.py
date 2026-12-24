"""Plot the full backing projection, conditional field, and saved trajectories."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib import rc_context, tri
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np

from studies.example_01_material_and_thickness.backing_slice import PLANE_IDS, SLICE_TOLERANCE
from studies.example_01_material_and_thickness.backing_projection import projection
from scipy.spatial import ConvexHull
from cvae_tps.optimization.tps_design import ROOT
from studies.example_01_material_and_thickness.plot_configurations import MATERIAL_STYLES
from cvae_tps.plotting import plt


PATH_COLOR = "#253C4F"
PEEK = "kurz2021_peek_plate"
MASS_COLORS = LinearSegmentedColormap.from_list("backing_mass", ("#B7D3C9", "#DFE6CC", "#F5E7CB"))
PATH_STYLES = (("#2474B5", "-"), ("#D47A21", "--"), ("#8653A1", "-."))
FIGURE_CAPTION = (
    "Saved simultaneous optimization trajectories in an orthographic projection of the admissible backing latent space. "
    "Contours linearly interpolate conditional optimization results. At each sampled projected coordinate, "
    "insulation is fixed at AETB-8 and normalized areal mass is minimized over the remaining backing material "
    "freedom and both layer thicknesses under the original thermal and geometric constraints. "
    "Open circles and squares indicate initial and final trajectory points. The small filled circle denotes an admissible catalog material. "
    "Inset numbers denote accepted MMA iterations, grouped where they coincide at Al 2219."
)
LABEL_OFFSETS = {
    "williams1992_al2219": (2, -10),
    "myers2000_ti64": (-3, -10),
    "hanemann2025_pekk_a": (8, -3),
    PEEK: (-8, 5),
    "ohlhorst1997_larc7a": (7, 0),
}


def saved_paths(results, layer=1):
    with (results / "design_summary.csv").open(newline="", encoding="utf-8") as stream:
        designs = [row for row in csv.DictReader(stream)
                   if row["phase"] == "optimization" and row["strategy"] == "Simultaneous"]
    backing_ids = json.loads(designs[0]["material_ids_by_layer"])[layer]
    paths = {row["start_id"]: [] for row in designs}
    with (results / "optimization_history.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["strategy"] == "Simultaneous" and row["start_id"] in paths and row["status"] != "rejected":
                paths[row["start_id"]].append(json.loads(row["latent_coordinates"])[layer])
    return backing_ids, [np.asarray(points) for points in paths.values()]


def draw_mass_field(ax, samples, *, levels=None):
    """Use piecewise-linear contours and mask faces incident on unverified samples."""
    points = np.array([row["point"] for row in samples])
    values = np.array([row["mass"] if row["mass"] is not None and any(
        attempt["success"] for attempt in row["attempts"]) else np.nan for row in samples])
    mesh = tri.Triangulation(*points.T)
    mask = ~np.isfinite(values[mesh.triangles]).all(axis=1)
    mesh.set_mask(mask)
    if mask.all():
        return None
    valid = values[np.unique(mesh.triangles[~mask])]
    if levels is None:
        levels = np.linspace(valid.min(), valid.max(), 9)
    if levels[0] == levels[-1]:
        return None
    fills = ax.tricontourf(mesh, values, levels=levels, cmap=MASS_COLORS, zorder=1)
    ax.tricontour(mesh, values, levels=levels[1:-1], linewidths=.45, colors="#FFFFFF",
                  alpha=.62, zorder=2)
    return fills


def arrow_on_path(ax, line, fraction, size, color=PATH_COLOR):
    delta = np.diff(line, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    distance = np.r_[0., np.cumsum(lengths)]
    at = fraction * distance[-1]
    segment = np.searchsorted(distance, at, side="right") - 1
    point = line[segment] + delta[segment] * (at - distance[segment]) / lengths[segment]
    angle = np.rad2deg(np.arctan2(delta[segment, 1], delta[segment, 0]))
    ax.plot(*point, marker=MarkerStyle(">").rotated(deg=angle), linestyle="none",
            color=color, markersize=size, markeredgewidth=0, zorder=6)


def draw_path(ax, raw, origin, basis, color, linestyle):
    if np.linalg.norm(raw - raw[0], axis=1).max() <= SLICE_TOLERANCE:
        return False
    relative = raw - origin
    projected = relative @ basis
    ax.plot(*projected.T, color=color, linewidth=1.25, linestyle=linestyle, zorder=5)
    length = np.linalg.norm(np.diff(projected, axis=0), axis=1).sum()
    if length > SLICE_TOLERANCE:
        returning = np.linalg.norm(raw[-1] - raw[0]) <= SLICE_TOLERANCE
        if returning:
            turning = np.argmax(np.linalg.norm(raw - raw[0], axis=1))
            arrow_on_path(ax, projected[:turning+1], .35, 3.5, color)
            arrow_on_path(ax, projected[turning:], .30, 3.5, color)
        else:
            arrow_on_path(ax, projected, .51, 3.5 if length < .3 else 5.5, color)
    return True


def al_trajectory_inset(ax, raw, origin, basis):
    """Show all saved accepted points, including the coincident terminal iterates."""
    points = (raw-origin) @ basis
    turning = np.argmax(np.linalg.norm(raw-raw[0], axis=1))
    if turning == 0 or turning == len(raw)-1:
        return
    inset = ax.inset_axes([.02, .45, .675, .45], transform=ax.transData)
    color, style = PATH_STYLES[2]
    inset.plot(*points.T, color=color, linestyle=style, linewidth=1,
               marker="o", markersize=2, markeredgewidth=.3)
    inset.plot(*points[0], marker="o", linestyle="none", markersize=6,
               markerfacecolor="white", markeredgecolor=color, markeredgewidth=.7, zorder=7)
    inset.plot(*points[-1], marker="s", linestyle="none", markersize=3.3,
               markerfacecolor="white", markeredgecolor=color, markeredgewidth=.7, zorder=8)
    arrow_on_path(inset, points[:turning+1], .32, 4.2, color)
    arrow_on_path(inset, points[turning:], .25, 4.2, color)
    last = len(points) - 1
    away = np.flatnonzero(np.linalg.norm(points - points[0], axis=1) > SLICE_TOLERANCE)
    first_return = int(away[-1]) + 1
    label = "0"
    if first_return <= last:
        label += f", {first_return}" if first_return == last else f", {first_return}--{last}"
    labels = [(0, label, (3, -10))]
    labels.extend((i, str(i), (8, -5) if i == turning else (1, -8)) for i in away)
    for index, label, offset in labels:
        inset.annotate(label, points[index], xytext=offset, textcoords="offset points",
                       fontsize=6.5, ha="center", color=".25")
    span = np.ptp(points, axis=0)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    center[1] -= .05 * span[1]
    half_width = 1.2 * span[0]
    half_height = half_width / 1.5
    inset.set(xlim=(center[0]-half_width, center[0]+half_width),
              ylim=(center[1]-half_height, center[1]+half_height),
              xticks=[], yticks=[], facecolor="#F4F4F4")
    inset.set_aspect("equal", adjustable="box")
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set(color="#C7CBCD", linewidth=.55)
    inset.text(.5, .97, "Al 2219 trajectory", transform=inset.transAxes,
               fontsize=7.5, ha="center", va="top")
    connector = ConnectionPatch((0, 0), points[0], coordsA=inset.transAxes, coordsB=ax.transData,
                                color="#C7CBCD", linewidth=.55, shrinkB=4, clip_on=False, zorder=4)
    ax.figure.add_artist(connector)


def backing_figure(sites, backing_ids, paths, samples=None, *, ax=None, field_levels=None, decorations=True):
    origin, basis = projection(sites)
    anchors = (np.stack([sites[key] for key in backing_ids])-origin) @ basis
    boundary = anchors[ConvexHull(anchors).vertices]
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="none")
        fig.subplots_adjust(left=.025, right=.975, bottom=.17, top=.99)
    else:
        fig = ax.figure
    ax.fill(*boundary.T, facecolor="#F6F8F8" if samples is None else "none", edgecolor="#87979F",
            linewidth=.70, zorder=3)
    fills = draw_mass_field(ax, samples, levels=field_levels) if samples else None
    for raw, (color, style) in zip(paths, PATH_STYLES):
        draw_path(ax, raw, origin, basis, color, style)
    al_trajectory_inset(ax, paths[2], origin, basis)

    styles = {**MATERIAL_STYLES, PLANE_IDS[0]: ("Al 2219", "#DDCFB2"), PLANE_IDS[1]: ("Ti-6Al-4V", "#C4CED7"),
              "ohlhorst1997_larc7a": ("LaRC 7A", "#BECBC9")}
    for key in backing_ids:
        point = (sites[key] - origin) @ basis
        initial = any(np.linalg.norm(sites[key] - raw[0]) <= SLICE_TOLERANCE for raw in paths)
        final = any(np.linalg.norm(sites[key] - raw[-1]) <= SLICE_TOLERANCE for raw in paths)
        label, color = styles[key]
        marker = "s" if final else "o"
        ax.plot(*point, marker=marker, linestyle="none", markersize=7.2 if initial and not final else 4.5, zorder=7,
                markerfacecolor="white" if initial and not final else color,
                markeredgecolor=PATH_COLOR, markeredgewidth=.75)
        if initial and final:
            ax.plot(*point, marker="o", linestyle="none", markersize=7.2, zorder=8,
                    markerfacecolor="none", markeredgecolor=PATH_COLOR, markeredgewidth=.7)
        x, y = LABEL_OFFSETS[key]
        ax.annotate(label, point, xytext=(x, y), textcoords="offset points", fontsize=10,
                    ha="left" if x > 0 else "right", va="center", annotation_clip=False, zorder=9)
        if key in ("hanemann2025_pekk_a", "williams1992_al2219"):
            value = .471 if key == "hanemann2025_pekk_a" else .516
            ax.annotate(rf"$M/M_0={value:.3f}$", point, xytext=(x, y-12),
                        textcoords="offset points", fontsize=8.5, ha="left",
                        va="center", annotation_clip=False, zorder=9)

    ax.set(xlim=(-.10, 2.42), ylim=(-.14, 1.86), aspect="equal")
    ax.set_axis_off()
    if fills is not None and decorations:
        cax = ax.inset_axes([.02, 1.38, 1.03, .045], transform=ax.transData)
        colorbar = fig.colorbar(fills, cax=cax, orientation="horizontal",
                                label=r"Normalized areal mass, $M/M_0$", ticks=MaxNLocator(4))
        colorbar.ax.tick_params(labelsize=8.5, length=2.4, pad=2)
        colorbar.ax.xaxis.set_label_position("top")
        colorbar.ax.xaxis.label.set_fontsize(10)
        colorbar.ax.xaxis.labelpad = 3
        colorbar.outline.set_linewidth(.55)
    if not decorations:
        return fig
    handles = [Line2D([], [], color=color, linestyle=style, lw=1.25, label=label)
               for (color, style), label in zip(PATH_STYLES, ("Ti-6Al-4V start", "PEEK start", "Al 2219 start"))]
    handles.extend([Line2D([], [], color=PATH_COLOR, marker="o", mfc="white", ls="none",
                           markersize=7.2, markeredgewidth=.75, label="Initial"),
                    Line2D([], [], color=PATH_COLOR, marker="s", mfc="white", ls="none",
                           markersize=4.5, markeredgewidth=.75, label="Final"),
                    Line2D([], [], color=PATH_COLOR, marker="o", mfc="#BECBC9", ls="none",
                           markersize=4.5, markeredgewidth=.75, label="Admissible material")])
    handles = [handles[i] for i in (0, 3, 1, 4, 2, 5)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .040), ncols=3,
               fontsize=8, columnspacing=1.1, handletextpad=.45, handlelength=1.7)
    return fig


def save_trajectory_figure(fig, stem, caption):
    """Crop to the plotted content, including inset boxes and external labels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    artists = [*fig.texts, *fig.artists]
    for legend in fig.legends:
        artists.extend([*legend.get_lines(), *legend.get_texts()])
        if legend.get_frame().get_visible():
            artists.append(legend.get_frame())
    for ax in fig.axes:
        artists.extend([*ax.lines, *ax.patches, *ax.texts, *ax.child_axes])
    bounds = []
    for artist in artists:
        if not artist.get_visible():
            continue
        box = artist.get_tightbbox(renderer)
        if box is not None and np.isfinite(box.extents).all() and box.width > 0 and box.height > 0:
            bounds.append(box)
    crop = Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted()).padded(.065)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=crop, metadata={"Subject": caption})
    fig.savefig(stem.with_suffix(".png"), bbox_inches=crop, dpi=600, metadata={"Description": caption})


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "artifacts/example_01_material_and_thickness")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--field", type=Path, help="Computed conditional projection samples to contour")
    args = parser.parse_args()
    output = output_directory(args.output, "example_01_material_and_thickness/plots") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    backing_ids, paths = saved_paths(args.results)
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
    checkpoint = ROOT / config["checkpoint_directory"]
    with np.load(checkpoint / "model.pt", allow_pickle=False) as arrays:
        seed = str(json.loads(str(arrays["__metadata__"]))["seed"])
    with (checkpoint / "latent_coordinates.csv").open(newline="", encoding="utf-8") as stream:
        sites = {row["material_state_id"]: np.array([float(row[f"xi_{i}"]) for i in range(1, 4)])
                 for row in csv.DictReader(stream) if row["seed"] == seed}
    samples = json.loads(args.field.read_text(encoding="utf-8")) if args.field else None
    with rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
        fig = backing_figure(sites, backing_ids, paths, samples)
        stem = output / "backing_material_trajectories"
        save_trajectory_figure(fig, stem, FIGURE_CAPTION)
        plt.close(fig)


if __name__ == "__main__":
    main()
