"""Draw knot clustering and one enlarged span of the grayness optimization mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Curve
from matplotlib.transforms import Bbox

from cvae_tps.paths import ARTIFACTS, output_directory

TASK = "example_04_graded_insulation"
BLUE, ORANGE, INK, TEAL = "#294C70", "#B75124", "#222D36", "#156966"


def study_positions():
    """Use the same clustered knots and analysis cells as the grayness study."""
    results = ARTIFACTS / TASK / "grayness.json"
    study = json.loads(results.read_text(encoding="utf-8"))
    clustered = np.unique(study["knots"])
    uniform = np.linspace(0., 1., len(clustered))
    np.testing.assert_allclose(clustered, uniform**1.8)
    grid = study["optimization_grid"]
    edges = grid["edges_x_over_L"]
    n = grid["elements_per_cell"]
    # The thermal mesher divides each analysis cell into equal-length elements.
    nodes = np.linspace(edges[:-1], edges[1:], n, endpoint=False, axis=1)
    return uniform, clustered, np.r_[nodes.ravel(), edges[-1]]


# Place a label at the given coordinates.
def label(ax, x, y, text, color=INK, size=8, align="center"):
    ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size)


# Enlarge one knot span to show the finite elements.
def draw_span(ax, nodes, left, right):
    """Expand the interval between adjacent clustered knots to the column width."""
    start, stop = np.searchsorted(nodes, [left, right])
    np.testing.assert_allclose(nodes[[start, stop]], [left, right])
    ax.fill([left, right, 1, 0], [100, 100, 157, 157], color="#F1F6F6", lw=0)
    for x, end in [(left, 0), (right, 1)]:
        ax.plot([x, end], [100, 157], color="#83989D", lw=.7)
        label(ax, end, 183, f"{x:.3f}", ORANGE)
    ax.plot([left, right], [100, 100], color=ORANGE, lw=2.5, solid_capstyle="butt")
    local = (nodes[start:stop+1] - left) / (right - left)
    ax.add_patch(Rectangle((0, 157), 1, 17, facecolor="#E2F1EF", edgecolor=TEAL, lw=.7))
    ax.vlines(local[1:-1], 157, 174, colors=TEAL, lw=.65)
    ax.vlines([0, 1], 155, 176, colors=ORANGE, lw=1.3, clip_on=False)
    label(ax, .5, 189, f"{stop-start} finite elements in one knot span", INK, 9.5)


# Compare uniform and clustered knots in Figure 21.
def knot_figure(uniform, clustered, nodes):
    # Use normalized positions horizontally and typographic points vertically.
    height = 204
    fig = Figure(figsize=(3.45, height/72))
    ax = fig.add_axes((.055, 0, .89, 1))
    ax.set(xlim=(0, 1), ylim=(height, 0))
    ax.set_axis_off()
    label(ax, 0, 10, "Hot face", align="left")
    label(ax, 1, 10, "Rear face", align="right")
    label(ax, .5, 10, r"Uniform knots $\bar{x}_j^{\mathrm{u}}$", BLUE, 9.5)
    label(ax, .78, 115, r"Clustered knots $\bar{x}_j^{\mathrm{c}}$", ORANGE, 9.5)
    middle = len(uniform) // 2
    for j, (u, c) in enumerate(zip(uniform, clustered)):
        curve = Curve([(u, 36), (u, 62), (c, 74), (c, 100)],
                      [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
        selected = j in (middle, middle+1)
        ax.add_patch(PathPatch(curve, fill=False, edgecolor=INK if selected else "#A8B6C1",
                               lw=1.05 if selected else .6, clip_on=False))

    for y, positions, color, text_y in ((36, uniform, BLUE, 25), (100, clustered, ORANGE, 112)):
        ax.plot([0, 1], [y, y], color=color, lw=.75)
        # Thin marks keep even the two closest knots visually separate.
        ax.vlines(positions, y-3.5, y+3.5, colors=color, lw=1.2, clip_on=False, zorder=3)
        for j in (0, -1):
            label(ax, positions[j], text_y, f"{positions[j]:g}", color)
        # Keep the clustered labels inside the sloping edges of the zoom.
        offsets = (.012, .028) if positions is clustered else (-.012, .012)
        for j, offset in enumerate(offsets, start=middle):
            label(ax, positions[j]+offset, text_y, f"{positions[j]:.3f}", color)
    draw_span(ax, nodes, clustered[middle], clustered[middle+1])
    return fig


# Save the knot diagram as PDF, SVG and PNG.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the PDF, SVG and PNG exports")
    output = output_directory(parser.parse_args().output, TASK)
    output.mkdir(parents=True, exist_ok=True)
    uniform, clustered, nodes = study_positions()
    with rc_context({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "pdf.fonttype": 42}):
        figure = knot_figure(uniform, clustered, nodes)
        # Crop to the outer labels with half a point of clearance for the glyphs.
        bounds = Bbox.from_extents(4.5/72, 10.2/72, 243.9/72, 200.6/72)
        for extension in ("pdf", "svg", "png"):
            figure.savefig(output / f"knot-positions-fea.{extension}", dpi=600, bbox_inches=bounds)
    print(output)


if __name__ == "__main__":
    main()
