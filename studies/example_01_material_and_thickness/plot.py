"""Figure 14. Convergence of the three optimization strategies."""

import argparse
import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Affine2D
import numpy as np

from cvae_tps.paths import ARTIFACTS, output_directory
from cvae_tps.plotting import plt
from .run import STRATEGIES


STRATEGY_STYLES = (
    ("#0072B2", (0, (4, 2.3)), 0.94),
    ("#D55E00", (0, (0.5, 2)), 0.94),
    ("#009E73", "-", 1.2),
)


def load_runs(results):
    with (results / "design_summary.csv").open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    verified = {(row["start_id"], row["strategy"]) for row in summary
                if row["phase"] == "verification" and row["verified_physical_feasible"] == "True"}

    history = {}
    with (results / "optimization_history.csv").open(newline="", encoding="utf-8") as stream:
        for step in csv.DictReader(stream):
            if step["status"] != "rejected":
                key = step["start_id"], step["strategy"]
                history.setdefault(key, []).append((int(step["iteration"]), float(step["normalized_mass"])))

    runs = {label: [] for label in STRATEGIES.values()}
    for row in summary:
        if row["phase"] != "optimization":
            continue
        key = row["start_id"], row["strategy"]
        if key in history:
            x, y = np.asarray(history[key]).T
            runs[row["strategy"]].append((row, x, y, key in verified))
    return runs


def convergence_series(runs, iterations):
    """Show the full range and highlight the lightest verified design."""
    verified = [run for run in runs if run[3]]
    if not verified:
        raise ValueError("No verified design for this strategy")
    best, x, y, _ = min(verified, key=lambda run: float(run[0]["final_mass_kg_m2"]))
    masses = np.array([np.interp(iterations, ix, iy) for _, ix, iy, _ in runs])
    reported = x <= int(best["reported_iteration"])
    return masses.min(axis=0), masses.max(axis=0), x[reported], y[reported]


def convergence(runs):
    width, height = 236.28, 152.76
    fig = plt.figure(figsize=(width / 72, height / 72), layout="none")
    points = Affine2D().scale(1 / width, 1 / height) + fig.transFigure
    ax = fig.add_axes([33.948 / width, 25.536 / height, 198.324 / width, 126.64512 / height])
    last = max(int(x.max()) for group in runs.values() for _, x, _, _ in group)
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

    for i, ((label, group), (color, ls, lw)) in enumerate(zip(runs.items(), STRATEGY_STYLES)):
        low, high, x, y = convergence_series(group, iterations)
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


def plot_results(output, results):
    runs = load_runs(results)
    with rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False, "savefig.bbox": None}):
        fig = convergence(runs)
        fig.savefig(output / "optimization_convergence.pdf")
        fig.savefig(output / "optimization_convergence.png", dpi=600)
        plt.close(fig)


def main():
    task = "example_01_material_and_thickness"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ARTIFACTS / task)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    figures = output_directory(args.output, task + "/plots") / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_results(figures, args.results)


if __name__ == "__main__":
    main()
