"""Plot spline refinement and the effect of the grayness limit."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import Normal, Stroke
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from PIL import Image
from scipy.interpolate import BSpline

from cvae_tps.optimization.layered_insulation import NAMES
from cvae_tps.paths import ARTIFACTS, output_directory
from cvae_tps.plotting import FAMILY_COLORS, plt
from studies.example_03_layer_sequencing.plot import MATERIAL_COLORS, PLOT_STYLE
from studies.example_03_layer_sequencing.run import REFERENCE_RESULTS as SEQUENCING_RESULTS
from studies.example_04_graded_insulation.run import (
    DEGREE, REFINEMENT_CONTROLS, TASK, dominant_regions, power_projection, projected_transition_bounds,
)

REFERENCE_RESULTS = ARTIFACTS / TASK / "results.json"
# Share the sequencing palette and use ceramic teal for LI-2200.
PALETTE = {**MATERIAL_COLORS, "LI-2200": FAMILY_COLORS["F1"]}
COLORS = np.array([to_rgb(PALETTE[name]) for name in NAMES])
WEIGHT_STYLES = ("-", (0, (1.2, 1.4)), "-", (0, (4., 1.65)))
STYLE = {**PLOT_STYLE, "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white", "text.color": "#222222", "axes.labelcolor": "#222222",
         "xtick.color": "#404040", "ytick.color": "#404040", "path.simplify": False}


# Set the color and line pattern for one material.
def weight_line_style(index):
    color = COLORS[index]
    outline = tuple(.64 * color)
    return dict(color=color, linestyle=WEIGHT_STYLES[index], linewidth=1.32,
                path_effects=[Stroke(linewidth=1.85, foreground=outline), Normal()])


# Set the thickness scale and grid for the weight plots.
def format_axis(axis):
    axis.set_xlim(0., 25.)
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.tick_params(axis="both", width=.55, length=2.6, pad=2.3)
    axis.tick_params(axis="x", labelbottom=False)
    axis.grid(axis="y", color="#DCE2E6", linewidth=.42)
    axis.set_axisbelow(True)


# Draw the material distribution below a weight plot.
def spline_strip(axis, spline, thickness_mm, *, xlabels=False):
    edges = np.linspace(0., 1., 1001)
    weights = spline((edges[:-1] + edges[1:])/2.)
    edges = edges * thickness_mm
    left, right = edges[:-1], edges[1:]
    zero, one = np.zeros_like(left), np.ones_like(left)
    polygons = np.stack((np.column_stack((left, zero)), np.column_stack((right, zero)),
                         np.column_stack((right, one)), np.column_stack((left, one))), axis=1)
    color = np.clip(weights @ COLORS, 0., 1.)
    axis.add_collection(PolyCollection(polygons, facecolors=color, edgecolors="face",
                                       linewidths=.12, antialiaseds=False))
    axis.set(xlim=(0., 25.), ylim=(0., 1.), yticks=[])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.tick_params(axis="x", bottom=xlabels, labelbottom=xlabels, width=.55, length=2.5, pad=2.3)


# Compare the optimized material weights in Figure 20.
def refinement_figure(stages):
    fig = plt.figure(figsize=(3.45, 4.90), layout="none")
    left, width = .155, .815
    first = None
    for i, (stage, bottom) in enumerate(zip(stages, (.706, .430, .154))):
        best = stage["best"]
        state = best["optimization"]
        spline = BSpline(stage["knots"], np.asarray(state["control_weights"]), DEGREE, extrapolate=False)
        length = state["thickness_mm"]
        x = np.linspace(0., 1., 1001)
        weights = spline(x)
        ax = fig.add_axes((left, bottom, width, .188), sharex=first, sharey=first)
        if first is None:
            first = ax
        format_axis(ax)
        ax.set(ylim=(-.032, 1.032), yticks=[0., .5, 1.])
        ax.set_yticklabels(["0", "0.5", "1"])
        for j in (2, 0, 3, 1):
            ax.plot(x*length, weights[:, j], **weight_line_style(j))
        count = stage["control_count"]
        near = 100.*best["profile"]["morphology"]["near_pure_fraction"]
        ax.text(0., 1.075, f"{count} controls", transform=ax.transAxes, fontsize=8.5, va="bottom")
        ax.text(1., 1.075, rf"{state['mass_kg_m2']:.5f} kg m$^{{-2}}$   {near:.2f}%",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
        color_axis = fig.add_axes((left, bottom-.028, width, .018), sharex=ax)
        spline_strip(color_axis, spline, length, xlabels=i == len(stages)-1)
        if i == len(stages)-1:
            color_axis.set_xlabel("Through-thickness position (mm)", labelpad=3)
        print(f"Spline refinement | {count} controls | {length:.9f} mm | optimization mass "
              f"{state['mass_kg_m2']:.10f} kg/m^2 | near-pure {near:.6f}%")
    handles = [Line2D([], [], label=name, **weight_line_style(i)) for i, name in enumerate(NAMES)]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(.55, .995), handlelength=1.3,
               columnspacing=.72, handletextpad=.37, borderaxespad=.3)
    fig.text(.042, .52, "Material weight", rotation=90, ha="center", va="center", fontsize=9)
    return fig


# Save the refinement figure as PDF and PNG.
def export(figure, output, stem):
    figure.savefig(output / f"{stem}.pdf", format="pdf")
    figure.savefig(output / f"{stem}.png", format="png", dpi=600)
    plt.close(figure)


# Mark both ends of each material transition.
def mark_transitions(axis, spline, controls, beta, length):
    regions = dominant_regions(spline, controls)
    for lo, hi in projected_transition_bounds(spline, controls, beta, regions):
        lw = .095 if (hi-lo)*length < .1 else .43
        for location in (lo, hi):
            if np.isfinite(location):
                axis.axvline(location*length, lw=lw, ls=(0, (1.65/lw, .88/lw)), color="#172B3A")


# Plot the material distribution at each grayness limit in Figure 22(a).
def grayness_distribution(report, discrete):
    rows = report["stages"]
    width, height = 85 / 25.4 * 72, 104 + 18*len(rows)
    fig = Figure(figsize=(width/72, height/72))

    def label(x, y, text, size=8.5):
        fig.text(x/width, 1-y/height, text, ha="center", va="center", fontsize=size, linespacing=1.03)

    def strip(y, title, width_mm, fraction):
        label(18, y, title, 7.6 if "\n" in title else 8.5)
        label(184, y, "-" if width_mm is None else f"{width_mm:.3f}")
        label(221.5, y, f"{fraction:.2f}")
        axis = fig.add_axes([37/width, 1-(y+6)/height, 128/width, 12/height])
        axis.set(xlim=(0, report["baseline_mm"]), ylim=(0, 1), xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
        return axis

    label(18, 14, r"Limit $\varepsilon$")
    label(101, 14, "Insulation thickness")
    label(184, 14, "Width\n(mm)")
    label(221.5, 14, "Fraction\n(%)")
    x = (np.arange(4000)+.5)/4000
    names = report["material_order"]
    colors = np.array([to_rgb(PALETTE[name]) for name in names])
    start = strip(34, "Initial", None, 0.)
    start.set_facecolor(colors.mean(axis=0))
    start.text(.5, .5, f"{1/len(names):.0%} of each material", transform=start.transAxes,
               ha="center", va="center", fontsize=8)
    for i, row in enumerate(rows):
        pairs = zip(row["materials"], row["materials"][1:])
        transition = dict(zip(pairs, row["widths_10_90_mm"])).get(("AETB-8", "LI-900"))
        axis = strip(52 + 18*i, f"{row['limit']:.4f}", transition, row["discreteness_percent"])
        state = row["optimization"]
        length = state["thickness_mm"]
        controls = np.asarray(state["control_weights"])
        spline = BSpline(report["knots"], np.eye(len(controls)), DEGREE, extrapolate=False)
        weights = power_projection(spline(x) @ controls, report["beta"])
        axis.imshow((weights @ colors)[None, :, :], extent=(0, length, 0, 1), aspect="auto", interpolation="none")
        mark_transitions(axis, spline, controls, report["beta"], length)

    benchmark = strip(56 + 18*len(rows), "Discrete\n(Ex. 3)", 0., 100.)
    position = 0.
    for material, thickness in zip(discrete["sequence"], discrete["thickness_mm"]):
        benchmark.barh(.5, thickness, left=position, height=1., color=PALETTE[material])
        position += thickness
    benchmark.xaxis.set_major_locator(MultipleLocator(5))
    benchmark.tick_params(axis="x", labelsize=8.5, pad=2, length=2.4, width=.5)
    benchmark.set_xlabel("Distance from hot face (mm)", labelpad=2, fontsize=8.8)
    materials = dict.fromkeys([*discrete["sequence"], *names])
    handles = [Patch(facecolor=PALETTE[name], label=name) for name in materials]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 12/height), ncol=len(materials),
               handlelength=1.22, handletextpad=.4, columnspacing=1.5)
    return fig


# Plot the refined mass and peak rear temperature in Figure 22(b).
def grayness_mass_temperature(report, discrete=None):
    rows = report["stages"]
    blue, red = "#215784", "#A74521"
    fig = Figure(figsize=(85/25.4, 165/72))
    left = fig.add_axes([.17, 35/165, .626, 114/165])
    right = left.twinx()
    x = np.arange(len(rows))
    mass = [row["refined"]["mass_kg_m2"] for row in rows]
    rear = [row["refined"]["rear_peak_K"] for row in rows]
    left.plot(x, mass, color=blue, lw=1.3, marker="o", markersize=4.15)
    right.plot(x, rear, color=red, lw=1.1, ls=(0, (3, 1.9)), marker="s", markersize=4.1,
               markerfacecolor="white", markeredgewidth=1.1)
    left.set_xticks(x, [f"{r['limit']:g}" for r in rows])
    left.set_xlabel(r"Grayness limit, $\varepsilon$")
    left.set_ylabel(r"Insulation areal mass (kg/m$^2$)", color=blue)
    right.set_ylabel("Peak rear temperature (K)", color=red)
    # Keep the small temperature changes in context with the allowable temperature.
    low = np.floor(1000*min(rear + [report["rear_cap_K"]])) - 1
    high = np.ceil(1000*max(rear + [report["rear_cap_K"]]))
    right.set_ylim((low-.05)/1000, (high+.05)/1000)
    right.yaxis.set_major_locator(MultipleLocator(max(1., np.ceil((high-low)/5))/1000))
    left.grid(axis="y", lw=.45, color="#DCE3E8")
    left.set_axisbelow(True)
    left.tick_params(axis="x", labelsize=8.3, pad=3, width=.5, length=2.6)
    for axis, color, side, opposite in [(left, blue, "left", "right"), (right, red, "right", "left")]:
        precision = 4 if axis is left and 0 < np.ptp(mass) < .003 else 3
        axis.yaxis.set_major_formatter(FormatStrFormatter(f"%.{precision}f"))
        axis.tick_params(axis="y", labelsize=8.3, pad=2.2, length=2.5, width=.58, colors=color)
        axis.spines[["top", opposite]].set_visible(False)
        axis.spines[side].set_color(color)
    if discrete is not None and rows[0].get("history"):
        add_reference_lines(fig, left, right, rows[0]["history"][0], discrete)
    return fig


# Use a separate scale for the initial design so the changes between stages stay visible.
def add_reference_lines(fig, mass, temperature, initial, discrete):
    fig.set_size_inches(85/25.4, 178/72)
    mass.set_position([.228, 35/178, .544, 109/178])
    mass.set_xlim(-.2, len(mass.lines[0].get_ydata())-.8)
    upper = fig.add_axes([.228, 150/178, .544, 22/178])
    upper.set_xticks([])
    for axis, side, value, start, fraction, ticks, precision in (
        (mass, "left", discrete["insulation_mass"], initial["mass_kg_m2"], .95, .0005, 4),
        (temperature, "right", discrete["peak_K"], initial["rear_peak_K"], .84, .001, 3),
    ):
        axis.spines[side].set_visible(True)
        color = axis.lines[0].get_color()
        style = "-" if axis is mass else (0, (3, 1.9))
        values = axis.lines[0].get_ydata()
        lower = np.floor(min(values)/ticks)*ticks - ticks*.3
        high = lower + (value-lower)/fraction
        if min(values) < value and max(values) < high:
            axis.set_ylim(lower, high)
            first = np.ceil(min(values)/ticks) if axis is mass else np.ceil(lower/ticks)
            labels = np.arange(first, np.floor(value/ticks))*ticks
            axis.set_yticks(np.r_[labels, value])
        else:
            axis.set_ylim(min(lower, value-ticks), max(max(values), value)+ticks)
        axis.axhline(value, color=color, ls=style, lw=1.)
        top = upper if axis is mass else upper.twinx()
        top.set_ylim(0, 1)
        y = .76 if axis is mass else .24
        top.axhline(y, color=color, ls=style, lw=1.)
        top.set_yticks([y], [f"{start:.{precision}f}"])
        top.tick_params(axis="y", colors=color, labelsize=8.3, pad=2.2, length=2.5, width=.58)
        top.spines[:].set_visible(False)
        top.spines[side].set_visible(True)
        top.spines[side].set_color(color)
        x = 0 if axis is mass else 1
        for target, at in ((axis, 1), (top, 0)):
            target.plot(x, at, transform=target.transAxes, marker=[(-1, -.5), (1, .5)],
                        markersize=4, markeredgewidth=.7, color=color, clip_on=False)
    upper.text(.5, .5, "Initial", transform=upper.transAxes, ha="center", va="center", fontsize=7.5)
    mass.text(.5, .895, "Discrete (Ex. 3)", transform=mass.transAxes, ha="center", va="center", fontsize=7.5)
    mass.get_ygridlines()[-1].set_visible(False)


# Convert the current plot to a GIF frame.
def gif_frame(canvas):
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
    return image.quantize(colors=256, dither=Image.Dither.NONE)


# Save the frames with their playback durations.
def write_gif(path, frames, durations):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, disposal=2, optimize=False)


def animate_distribution(report, output):
    """Show actual MMA iterates, then hold the selected design at each limit."""
    rows = report["stages"]
    names = report["material_order"]
    colors = np.array([to_rgb(PALETTE[name]) for name in names])
    curves = {"AETB-12": "#AC5F0B", "AETB-8": "#215784", "LI-900": "#8B702D", "LI-2200": "#218B83"}
    fig = Figure(figsize=(7.2, 4.8), dpi=140)
    canvas = FigureCanvasAgg(fig)
    header = fig.text(.105, .935, "", size=14, weight="bold", color="#173B53")
    status = fig.text(.965, .935, "", ha="right", size=11)
    metrics = fig.text(.105, .87, "", size=11)
    axis = fig.add_axes([.105, .46, .86, .30])
    axis.set(xlim=(0, 25), ylim=(-.025, 1.025), ylabel="Material weight", yticks=[0, .5, 1])
    axis.grid(color="#E1E7EA", lw=.55)
    axis.tick_params(bottom=False, labelbottom=False, labelsize=9)
    axis.spines[["right", "top"]].set_visible(False)
    lines = [axis.plot([], [], color=curves[name], lw=1.8, label=name)[0] for name in names]
    axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.), ncol=len(names), fontsize=9, handlelength=2)
    fig.text(.105, .405, "Grayness limit", size=9)
    fig.text(.965, .405, "Insulation from hot face to cold face", ha="right", size=9)
    strips = []
    for i, row in enumerate(rows):
        strip_axis = fig.add_axes([.105, .345-i*.057, .86, .042], facecolor="#F0F3F5")
        strip_axis.set(xlim=(0, 25), ylim=(0, 1), yticks=[])
        strip_axis.spines[:].set_visible(False)
        strip_axis.tick_params(axis="x", bottom=i==len(rows)-1, labelbottom=i==len(rows)-1, labelsize=9)
        strip_axis.set_ylabel(f"{row['limit']:g}", rotation=0, ha="right", va="center", fontsize=9)
        strips.append(strip_axis.imshow(np.zeros((1, 1, 3)), extent=(0, 25, 0, 1),
                                        aspect="auto", interpolation="nearest", visible=False))
    strip_axis.set_xlabel("Distance from hot face (mm)", fontsize=10)
    x = np.linspace(0., 1., 2001)
    count = len(report["knots"])-DEGREE-1
    spline = BSpline(report["knots"], np.eye(count), DEGREE)
    basis = spline(x)
    frames, durations = [], []
    for i, row in enumerate(rows):
        header.set_text(rf"Grayness limit $\varepsilon={row['limit']:g}$")
        # End each stage with the selected design.
        history = row["history"]
        indices = np.linspace(0, len(history)-1, min(32, len(history)), dtype=int)
        for frame, index in enumerate([*indices, row["selected_iteration"]]):
            step = history[index]
            selected = frame == len(indices)
            variables = np.asarray(step["variables"])
            explicit = variables[1:].reshape(count, len(names)-1)
            controls = np.column_stack((explicit, 1.-explicit.sum(axis=1)))
            weights = power_projection(basis @ controls, report["beta"])
            length = variables[0]*report["baseline_mm"]
            for line, values in zip(lines, weights.T):
                line.set_data(x*length, values)
            strips[i].set_visible(True)
            strips[i].set_data((weights @ colors)[None, :, :])
            strips[i].set_extent((0, length, 0, 1))
            if selected:
                mark_transitions(strips[i].axes, spline, controls, report["beta"], length)
            state = row["refined"] if selected else step
            label = "Selected" if selected else "MMA"
            status.set_text(f"{label}  ·  {index} / {row['iterations']}  ·  " +
                            ("Feasible" if state["feasible"] else "Infeasible"))
            status.set_color("#18725F" if state["feasible"] else "#A74521")
            grid = "Refined" if selected else "Optimization"
            metrics.set_text(f"{grid} grid     G = {state['grayness']:.5f}       "
                             rf"{state['mass_kg_m2']:.5f} kg/m$^2$       {state['rear_peak_K']:.5f} K")
            frames.append(gif_frame(canvas))
            durations.append(1550 if selected else (430 if index == 0 else 100))
    durations[-1] = 3200
    write_gif(output / "grayness-distribution.gif", frames, durations)


def animate_mass_temperature(report, output):
    """Reveal the refined values from the paper graph on fixed axes."""
    fig = grayness_mass_temperature(report)
    fig.set_size_inches(4.2, 3.1)
    fig.set_dpi(225)
    canvas = FigureCanvasAgg(fig)
    left, right = fig.axes
    left.set_position([.18, .18, .64, .64])
    left.set_xlim(-.2, len(report["stages"])-.8)
    left.set_ylim(left.get_ylim())
    values = fig.text(.5, .91, "", ha="center", size=9)
    series = [(line, *line.get_data()) for line in (left.lines[0], right.lines[0])]
    frames = []
    for i, row in enumerate(report["stages"], 1):
        for line, x, y in series:
            line.set_data(x[:i], y[:i])
        state = row["refined"]
        values.set_text(rf"$\varepsilon={row['limit']:g}$      {state['mass_kg_m2']:.5f} kg/m$^2$"
                        f"      {state['rear_peak_K']:.6f} K" + ("" if state["feasible"] else "  (infeasible)"))
        frames.append(gif_frame(canvas))
    write_gif(output / "grayness-mass-temperature.gif", frames, [1450]*(len(frames)-1)+[3200])


# Save both grayness panels and animate any recorded iterations.
def export_grayness(report, output):
    output.mkdir(parents=True, exist_ok=True)
    discrete = json.loads(SEQUENCING_RESULTS.read_bytes())["discrete"]["3"]["best"]
    with rc_context({**STYLE, "font.family": "serif", "axes.linewidth": .55, "legend.frameon": False}):
        for name, draw in [("distribution", grayness_distribution), ("mass-temperature", grayness_mass_temperature)]:
            draw(report, discrete).savefig(output / f"grayness-{name}.pdf", bbox_inches="tight", pad_inches=.005)
        if all("history" in row for row in report["stages"]):
            with rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}):
                animate_distribution(report, output)
                animate_mass_temperature(report, output)


# Choose the figure from the saved study results.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REFERENCE_RESULTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "example_04_graded_insulation/plots") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.results.read_text(encoding="utf-8"))
    if "limits" in data and "stages" in data:
        export_grayness(data, output)
        return
    stages = data["parameterization_refinement"]
    counts = tuple(stage["control_count"] for stage in stages)
    if counts != REFINEMENT_CONTROLS or tuple(data.get("material_order", NAMES)) != tuple(NAMES):
        raise ValueError("Check the spline control counts and material order")
    with rc_context(STYLE):
        export(refinement_figure(stages), output, "refinement")


if __name__ == "__main__":
    main()
