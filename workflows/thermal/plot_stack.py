"""Draw the proposed 1D TPS demonstration stack (geometry only).

Run from the repository root:
    python -m workflows.thermal.plot_stack
    python -m workflows.thermal.plot_stack --show

Exports the six-layer stack layout.
Inspired by NASA/TM-2000-210289, Figure 9; these are chosen demonstration
dimensions with a titanium backing, not a reproduction of a tested assembly.
The top RCG coating is 0.012 in (0.3048 mm), from Table 47. Side coatings and
the densified tile region are omitted in this simplified 1D example.
https://ntrs.nasa.gov/api/citations/20000062016/downloads/20000062016.pdf
"""

import argparse
from cvae_tps.paths import ROOT

from pathlib import Path

# Support direct execution without requiring an editable package installation.
from cvae_tps.plotting import FAMILY_COLORS, plt, save_figure
from matplotlib.patches import Rectangle
from workflows.thermal.thermal_response import THICKNESSES, LAYER_LABELS


# Order: exposed face to rear face. Thicknesses are in millimetres.
LAYERS = list(zip(LAYER_LABELS, THICKNESSES * 1000,
                  [FAMILY_COLORS[f] for f in ("F1", "F1", "F3", "F4", "F3", "F2")]))


def draw_layer(ax, left, thickness, color, *, bottom=0):
    ax.add_patch(Rectangle((left, bottom), thickness, 1,
                           facecolor=color, edgecolor="0.25", linewidth=0.7))


def plot_stack():
    """Draw true layer widths; the rectangle height is illustrative."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    total = sum(thickness for _, thickness, _ in LAYERS)
    left = 0.0
    for i, (name, thickness, color) in enumerate(LAYERS):
        draw_layer(ax, left, thickness, color)
        center = left + thickness / 2
        label = f"{name}\n{thickness:g} mm"
        if i in (1, 3):
            ax.text(center, 0.5, label, ha="center", va="center")
        else:
            # Place labels outside thin layers, with leaders to their centers.
            label_x, label_y, edge_y = {
                0: (4, -0.40, 0),
                2: (20, 1.45, 1),
                4: (25, -0.40, 0),
                5: (total, 1.45, 1),
            }[i]
            ax.annotate(label, xy=(center, edge_y), xytext=(label_x, label_y),
                        ha="right" if i == 5 else "center",
                        va="bottom" if edge_y == 1 else "top",
                        arrowprops={"arrowstyle": "-", "color": "0.3",
                                    "linewidth": 0.9})
        left += thickness

    ax.text(0, 1.08, "Exposed face", ha="left", va="bottom")
    ax.text(total, -0.70, "Rear face", ha="right", va="top")
    ax.set(xlim=(0, total), ylim=(-0.95, 2.05), yticks=[],
           xlabel=r"Through-thickness coordinate $x$ [mm]",
           title=f"1D TPS demonstration stack - total thickness {total:g} mm")
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.spines[["left", "right", "top"]].set_visible(False)
    return fig


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    output = output_directory(args.output, "thermal/stack")
    output = output / "figures"
    output.mkdir(parents=True, exist_ok=True)
    fig = plot_stack()
    for path in save_figure(fig, output / "stack"):
        print(path)
    fig.savefig(output / "stack.png", dpi=300)
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
