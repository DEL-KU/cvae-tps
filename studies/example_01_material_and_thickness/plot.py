"""Plots for the Example 1 optimization and latent trajectories."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import Affine2D
import numpy as np
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from cvae_tps.optimization.tps_design import SIMULTANEOUS
from workflows.cvae.plot_encoded_latent_space import (
    FAMILY_COLORS, draw_hull, draw_materials, label_materials, style_encoded_axes,
)
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.plotting import SUPPORT_BOUNDARY_STYLE, plt, save_figure


STRATEGY_STYLES = (
    ("#0072B2", (0, (4, 2.3)), 0.94),
    ("#D55E00", (0, (0.5, 2)), 0.94),
    ("#009E73", "-", 1.2),
)
START_STYLES = (("#394B60", "-"), ("#923F64", "--"), ("#98621A", "-."))
CATALOG_LABELS = (
    ("myers2000_li900", "LI-900", (11, 7)),
    ("myers2000_aetb8", "AETB-8", (-8, 12)),
    ("myers2000_aetb12", "AETB-12", (9, 13)),
    ("myers2000_ti64", "Ti-6Al-4V", (-10, -13)),
    ("williams1992_al2219", "Al 2219", (8, -14)),
    ("kurz2021_peek_plate", "PEEK", (-3, 25)),
    ("hanemann2025_pekk_a", "PEKK-A", (11, 13)),
    ("ohlhorst1997_larc7a", "LaRC 7A", (8, -10)),
)


def convergence_series(starts, completed, mode, iterations):
    """Envelope of all starts and the single run with lowest verified final mass."""
    runs = []
    for start in starts:
        _, row, trace = completed[start.row["start_id"], mode]
        points = [(step["iteration"], step["normalized_mass"]) for step in trace
                  if step["status"] != "rejected"]
        if not points:
            continue
        x, y = np.asarray(points).T
        runs.append((row, x, y))
    verified = [run for run in runs if run[0]["verified_physical_feasible"]]
    if not verified:
        raise ValueError(f"No verified design for {mode}")
    best, x, y = min(verified, key=lambda run: float(run[0]["final_mass_kg_m2"]))
    # Carry each terminal mass forward only in the band, never in the highlighted curve.
    masses = np.array([np.interp(iterations, ix, iy) for _, ix, iy in runs])
    reported = x <= int(best["reported_iteration"])
    return masses.min(axis=0), masses.max(axis=0), x[reported], y[reported]


def convergence(starts, completed, strategies, max_iterations):
    """Single-column Figure 11. All layout measurements are in PDF points."""
    width, height = 236.28, 152.76
    fig = plt.figure(figsize=(width / 72, height / 72), layout="none")
    points = Affine2D().scale(1 / width, 1 / height) + fig.transFigure
    ax = fig.add_axes([33.948 / width, 25.536 / height, 198.324 / width, 126.64512 / height])
    last = max(step["iteration"] for _, _, trace in completed.values()
               for step in trace if step["status"] != "rejected")
    iterations = np.arange(last + 1)
    ax.set_xlim(0, max(25, 5 * int(np.ceil(last / 5))))
    ax.set_ylim(0.445, 1.026)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.tick_params(labelsize=8.1, length=2.5, width=0.55, pad=2.8, colors="#30363A")
    ax.spines[["left", "bottom"]].set(color="#6F777D", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E8ECEF", linewidth=0.33)
    ax.set_xlabel("Iteration", fontsize=9.2, color="#21262A", labelpad=3.5)
    ax.set_ylabel(r"Normalized mass, $M/M_0$", fontsize=9.2, color="#21262A", labelpad=4.5)

    for i, ((mode, label), (color, ls, lw)) in enumerate(zip(strategies.items(), STRATEGY_STYLES)):
        low, high, x, y = convergence_series(starts, completed, mode, iterations)
        ax.fill_between(iterations, low, high, color=color, alpha=0.15, linewidth=0, zorder=2)
        style = dict(color=color, linestyle=ls, linewidth=lw, dash_capstyle="round", solid_capstyle="round")
        ax.plot(x, y, **style, zorder=3)
        # Each legend key combines the range and the representative line.
        center = 139.76 - 11 * i
        swatch = Rectangle((144, center - 3.21), 22.125, 6.42, transform=points,
                           facecolor=color, alpha=0.15, linewidth=0, zorder=4)
        fig.add_artist(swatch)
        line = Line2D([144, 166.125], [center, center], transform=points, **style, zorder=5)
        line.set_clip_path(swatch)
        fig.add_artist(line)
        fig.text(170.775, center - 2.58, label, transform=points, fontsize=7.5)
    return fig


def trajectory_direction(ax, points, color, fraction, offset):
    """Place an arrow along the path in the camera's orthographic projection."""
    projected = np.asarray(proj3d.proj_transform(*points.T, ax.get_proj())[:2]).T
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(projected, axis=0), axis=1))]
    if length[-1] < 1e-8:
        return
    keep = np.r_[True, np.diff(length) > 1e-12]
    window = min(0.12, 0.0028 / length[-1])
    s = length[-1] * np.array([fraction - window, fraction + window])
    tail, tip = np.stack([np.interp(s, length[keep], projected[keep, i]) for i in (0, 1)], axis=1)
    ax.annotate("", xy=tip, xytext=tail, zorder=7 + offset, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=12,
                                shrinkA=0, shrinkB=0))


def trajectories(starts, completed, checkpoint, groups, sites):
    catalog = {row["model_id"]: row for row in json.loads(
        (checkpoint / "catalog.json").read_text(encoding="utf-8"))["materials"]}
    fig = plt.figure(figsize=(10.1, 5.55), layout="none")
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.235, top=0.83, wspace=0.12)
    active_families = set()
    edge = SUPPORT_BOUNDARY_STYLE["color"]
    for layer, (role, group) in enumerate(zip(("Insulation", "Backing"), groups)):
        ax = fig.add_subplot(1, 2, layer + 1, projection="3d", computed_zorder=False)
        anchors = np.stack([sites[key] for key in group])
        pad = np.maximum(0.15 * np.ptp(anchors, axis=0), 0.12)
        limits = np.column_stack((anchors.min(axis=0) - pad, anchors.max(axis=0) + pad))
        style_encoded_axes(ax, limits)
        ax.set_box_aspect(np.ptp(limits, axis=1), zoom=0.96)
        ax.set_title(role, pad=5)
        ax.tick_params(labelsize=10)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(4))
        if np.linalg.matrix_rank(anchors - anchors[0]) == 3:
            draw_hull(ax, ConvexHull(anchors), edge, face_alpha=0.023, edge_alpha=0.25)
        else:
            ax.add_collection3d(Poly3DCollection([anchors], facecolors=[(0.22, 0.26, 0.29, 0.05)],
                                                 edgecolors="0.60", linewidths=0.7, zorder=1))
        materials = [catalog[key] for key in group]
        active_families.update(mat["family_id"] for mat in materials)
        draw_materials(ax, materials, anchors)
        label_materials(ax, materials, anchors, [label for label in CATALOG_LABELS if label[0] in group])
        for i, (start, (color, linestyle)) in enumerate(zip(starts, START_STYLES)):
            _, row, trace = completed[start.row["start_id"], SIMULTANEOUS]
            points = np.asarray([step["latent_coordinates"][layer] for step in trace if step["status"] != "rejected"])
            if not len(points):
                continue
            ax.plot(*points.T, color=color, ls=linestyle, lw=1.65, zorder=6)
            trajectory_direction(ax, points, color, 0.40 + 0.12 * i, i)
            ax.scatter(*points[0], marker="o", depthshade=False, s=54 + 35 * (2 - i),
                       facecolors="none", edgecolors=color, linewidths=1.35, zorder=9 + i)
            ax.scatter(*row["latent_coordinates"][layer], marker="s", depthshade=False, s=32 + 20 * (2 - i),
                       facecolors="none", edgecolors=color, linewidths=1.45, zorder=12 + i)
    path_handles = [Line2D([], [], color=color, ls=ls, label=f"Start {start.row['start_id']}")
                    for start, (color, ls) in zip(starts, START_STYLES)]
    handles = path_handles + [
        Line2D([], [], color=edge, marker="o", mfc="none", ls="none", label="Initial point"),
        Line2D([], [], color=edge, marker="s", mfc="none", ls="none", label="Final point"),
        Line2D([], [], color="0.60", lw=0.8, label="Admissible region"),
    ]
    fig.legend(handles=handles, ncols=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.98),
               fontsize=11, columnspacing=1.1, handletextpad=0.45)
    families = [Line2D([], [], color=FAMILY_COLORS[family], marker="o", ls="none", label=FAMILIES[family])
                for family in FAMILY_COLORS if family in active_families]
    fig.legend(handles=families, ncols=len(families), loc="lower center", bbox_to_anchor=(0.5, 0.015),
               title="Eligible catalog materials", fontsize=11, title_fontsize=11,
               columnspacing=1.3, handletextpad=0.45)
    return fig


def plot_results(output, starts, completed, checkpoint, groups, sites, strategies, max_iterations):
    # Matplotlib restores the default layout engine after a tight export.
    # Keep the explicit margins during both the PDF and PNG exports.
    with rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
        with rc_context({"savefig.bbox": None}):
            fig = convergence(starts, completed, strategies, max_iterations)
            fig.savefig(output / "optimization_convergence.pdf")
            fig.savefig(output / "optimization_convergence.png", dpi=600)
            plt.close(fig)
        fig = trajectories(starts, completed, checkpoint, groups, sites)
        save_figure(fig, output / "material_trajectories")
        fig.savefig(output / "material_trajectories.png", dpi=600)
        plt.close(fig)


def main():
    from cvae_tps.paths import ARTIFACTS, output_directory
    from studies.example_01_material_and_thickness.run import STRATEGIES, MAX_ITERATIONS

    task = "example_01_material_and_thickness"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / task)
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACTS / "cvae")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    figures = output_directory(args.output, task + "/plots") / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with (args.results / "design_summary.csv").open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    with (args.results / "optimization_history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    modes = {label: mode for mode, label in STRATEGIES.items()}
    verified = {(row["start_id"], row["strategy"]): row["verified_physical_feasible"] == "True"
                for row in summary if row["phase"] == "verification"}
    starts, completed = {}, {}
    for row in summary:
        if row["phase"] != "optimization":
            continue
        start, strategy = row["start_id"], row["strategy"]
        starts[start] = SimpleNamespace(row={"start_id": start})
        trace = [dict(step, iteration=int(step["iteration"]), normalized_mass=float(step["normalized_mass"]),
                      latent_coordinates=json.loads(step["latent_coordinates"]))
                 for step in history if (step["start_id"], step["strategy"]) == (start, strategy)
                 and step["status"] != "rejected"]
        endpoint = dict(row, converged=row["converged"] == "True",
                        verified_physical_feasible=verified[start, strategy],
                        latent_coordinates=json.loads(row["latent_coordinates"]))
        completed[start, modes[strategy]] = (None, endpoint, trace)
    if not completed:
        raise ValueError("The result directory contains no optimization cases")
    groups = json.loads(next(row["material_ids_by_layer"] for row in summary if row["phase"] == "optimization"))
    with (args.checkpoint / "latent_coordinates.csv").open(newline="", encoding="utf-8") as stream:
        coordinates = list(csv.DictReader(stream))
    catalog = trajectories_seed(args.checkpoint)
    sites = {row["material_state_id"]: np.array([float(row[f"xi_{i}"]) for i in (1, 2, 3)])
             for row in coordinates if int(row["seed"]) == catalog}
    plot_results(figures, list(starts.values()), completed, args.checkpoint, groups, sites, STRATEGIES, MAX_ITERATIONS)


def trajectories_seed(checkpoint):
    from cvae_tps.cvae.persistence import load_model

    return load_model(checkpoint / "model.pt")[3]["seed"]


if __name__ == "__main__":
    main()
