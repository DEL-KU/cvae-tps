"""Export Example 4 figures from the verified results."""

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
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MultipleLocator
from matplotlib.transforms import offset_copy
from PIL import Image
from scipy.interpolate import BSpline

from cvae_tps.optimization.layered_insulation import NAMES
from cvae_tps.paths import ARTIFACTS, output_directory
from cvae_tps.plotting import FAMILY_COLORS, plt
from studies.example_03_layer_sequencing.plot import MATERIAL_COLORS, METHODS, PLOT_STYLE
from studies.example_04_graded_insulation.run import (
    DEGREE, TASK, dominant_regions, power_projection, projected_transition_bounds,
)

REFERENCE_RESULTS = ARTIFACTS / TASK / "results.json"
# Share the sequencing palette and use ceramic teal for LI-2200.
PALETTE = {**MATERIAL_COLORS, "LI-2200": FAMILY_COLORS["F1"]}
COLORS = np.array([to_rgb(PALETTE[name]) for name in NAMES])
WEIGHT_STYLES = ("-", (0, (1.2, 1.4)), "-", (0, (4., 1.65)))
DESIGN_STYLES = (
    dict(color=METHODS["Discrete enumeration"]["color"], linestyle=(0, (3.6, 1.7)), linewidth=1.1),
    dict(color=METHODS["Proposed CVAE-based optimization"]["color"], linestyle=(0, (5., 1.6, 1., 1.6)), linewidth=1.3),
    dict(color="#216954", linestyle="-", linewidth=1.22),
)
STYLE = {**PLOT_STYLE, "figure.facecolor": "white", "axes.facecolor": "white",
         "savefig.facecolor": "white", "text.color": "#222222", "axes.labelcolor": "#222222",
         "xtick.color": "#404040", "ytick.color": "#404040", "path.simplify": False}


def weight_line_style(index):
    color = COLORS[index]
    outline = tuple(.64 * color)
    return dict(color=color, linestyle=WEIGHT_STYLES[index], linewidth=1.32,
                path_effects=[Stroke(linewidth=1.85, foreground=outline), Normal()])


def format_axis(axis, *, xlabels=False):
    axis.set_xlim(0., 25.)
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.tick_params(axis="both", width=.55, length=2.6, pad=2.3)
    axis.tick_params(axis="x", labelbottom=xlabels)
    axis.grid(axis="y", color="#DCE2E6", linewidth=.42)
    axis.set_axisbelow(True)


def spline_state(knots, state):
    return BSpline(knots, np.asarray(state["control_weights"]), DEGREE, extrapolate=False)


def strip(axis, edges, weights, *, xlabels=False, outline=True):
    left, right = edges[:-1], edges[1:]
    zero, one = np.zeros_like(left), np.ones_like(left)
    polygons = np.stack((np.column_stack((left, zero)), np.column_stack((right, zero)),
                         np.column_stack((right, one)), np.column_stack((left, one))), axis=1)
    # Only the display color is interpolated; material-property evaluation is separate.
    color = np.clip(weights @ COLORS, 0., 1.)
    axis.add_collection(PolyCollection(polygons, facecolors=color, edgecolors="face" if outline else "none",
                                       linewidths=.12 if outline else 0., antialiaseds=False))
    axis.set(xlim=(0., 25.), ylim=(0., 1.), yticks=[])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.tick_params(axis="x", bottom=xlabels, labelbottom=xlabels, width=.55, length=2.5, pad=2.3)


def spline_strip(axis, spline, thickness_mm, *, xlabels=False):
    edges = np.linspace(0., 1., 1001)
    strip(axis, edges*thickness_mm, spline((edges[:-1] + edges[1:])/2.), xlabels=xlabels)


def refinement_figure(stages):
    fig = plt.figure(figsize=(3.45, 4.90), layout="none")
    left, width = .155, .815
    first = None
    for i, (stage, bottom) in enumerate(zip(stages, (.706, .430, .154))):
        best = stage["best"]
        state = best["optimization"]
        spline = spline_state(stage["knots"], state)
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


def comparison_figure(discrete, layouts, properties):
    temperature = properties["temperature_K"]
    if properties["materials"] != discrete["materials"] or properties["thickness_mm"] != discrete["thickness_mm"]:
        raise ValueError("The property profile belongs to a different discrete reference design")
    discrete_ids = [NAMES.index(name) for name in discrete["materials"]]
    d = np.asarray(discrete["thickness_mm"])
    edges = np.r_[0., d.cumsum()]
    density = np.asarray(properties["density_kg_m3"])
    conductivity = np.asarray(properties["conductivity_W_mK"])

    fig = plt.figure(figsize=(3.45, 4.75), layout="none")
    left, width = .190, .780
    rho_axis = fig.add_axes((left, .453, width, .251))
    k_axis = fig.add_axes((left, .129, width, .263), sharex=rho_axis)
    format_axis(rho_axis)
    format_axis(k_axis, xlabels=True)
    rho_axis.set_ylabel(r"Density (kg m$^{-3}$)")
    k_axis.set_ylabel(r"$k$ (W m$^{-1}$ K$^{-1}$)")
    k_axis.set_xlabel("Through-thickness position (mm)")
    k_axis.text(.96, .10, f"{temperature:g} K", transform=k_axis.transAxes, va="bottom", ha="right", fontsize=8)
    rho_axis.yaxis.set_major_locator(FixedLocator([130., 160., 190.]))
    k_axis.yaxis.set_major_locator(FixedLocator([.105, .115, .125]))
    k_axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    rho_axis.set_ylim(124., 197.)
    k_axis.set_ylim(.103, .134)
    rho_axis.stairs(density, edges, baseline=None, **DESIGN_STYLES[0])
    k_axis.stairs(conductivity, edges, baseline=None, **DESIGN_STYLES[0])

    styles = ("Example 3 discrete", "Uniform knots", "Clustered knots")
    discrete_name = ", ".join(f"{name} {length:.9f} mm" for name, length in zip(discrete["materials"], d))
    print(f"Graded comparison | {styles[0]} | {discrete_name} | {discrete['mass_kg_m2']:.10f} kg/m^2 | "
          f"density {density.tolist()} kg/m^3 | k(900 K) {conductivity.tolist()} W/(m K)")
    for i, (name, bottom) in enumerate(zip(styles, (.902, .829, .756))):
        axis = fig.add_axes((left, bottom, width, .030), sharex=rho_axis)
        if i == 0:
            mass = discrete["mass_kg_m2"]
            strip(axis, edges, np.eye(len(NAMES))[discrete_ids])
        else:
            layout = layouts[i-1]
            final = layout["final_refined_sqp"]
            state, profile = final["verification"], final["profile"]
            mass = state["mass_kg_m2"]
            spline = spline_state(layout["knots"], state)
            spline_strip(axis, spline, state["thickness_mm"])
            at_temperature = profile["temperatures_K"].index(temperature)
            rho = np.asarray(profile["density_kg_m3"])
            k = np.asarray(profile["conductivity_W_mK"])[:, at_temperature]
            rho_axis.plot(profile["x_mm"], rho, **DESIGN_STYLES[i])
            k_axis.plot(profile["x_mm"], k, **DESIGN_STYLES[i])
            print(f"Graded comparison | {name} | {state['thickness_mm']:.9f} mm | refined-grid mass {mass:.10f} kg/m^2 | "
                  f"rear {state['rear_peak_K']:.11f} K | stationarity {state['stationarity_residual']:.3e} | "
                  f"quadrature mass {final['quadrature']['mass_kg_m2']:.10f} kg/m^2 | "
                  f"density {rho.min():.9f} to {rho.max():.9f} kg/m^3 | "
                  f"k(900 K) {k.min():.9f} to {k.max():.9f} W/(m K)")
        axis.plot([0., .063], [1.60, 1.60], transform=axis.transAxes, clip_on=False, **DESIGN_STYLES[i])
        axis.text(.085, 1.60, name, transform=axis.transAxes, va="center", fontsize=8.4)
        axis.text(1., 1.60, rf"{mass:.5f} kg m$^{{-2}}$", transform=axis.transAxes,
                  ha="right", va="center", fontsize=8.1)
    return fig


def projected_strip_data(stage, knots):
    beta, length = stage["beta"], stage["thickness_mm"]
    widths = stage["dominant_profile"]["projected_pair_weight_transition_widths_10_90_mm"]
    profile = stage.get("projected_weight_profile")
    controls = stage.get("control_weights")
    if controls is not None:
        # Sample the optimized spline directly, with at least 40 cells across its narrowest reported transition.
        resolved = [width for width in widths if width is not None]
        count = max(1000, int(np.ceil(40*length/min(resolved, default=length))))
        edges = np.linspace(0., 1., count+1)
        x = (edges[:-1]+edges[1:])/2.
        raw = spline_state(knots, stage)(x)
        weights = power_projection(raw, beta)
    else:
        x = np.asarray(profile["x_over_L"], dtype=float)
        if x.ndim != 1 or x.size < 2 or x[0] != 0. or x[-1] != 1. or np.any(np.diff(x) <= 0.):
            raise ValueError(f"beta={beta}: archived spatial samples must increase from 0 to 1")
        # Give each archived sample its nearest spatial cell without changing the weights.
        edges = np.r_[0., (x[:-1]+x[1:])/2., 1.]
        weights = np.asarray(profile["weights"], dtype=float)
        raw = profile.get("unprojected_weights")

    if (weights.shape != (len(x), len(NAMES)) or not np.isfinite(weights).all()
            or np.any(weights < -1e-12) or not np.allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0.)):
        raise ValueError(f"beta={beta}: invalid projected simplex weights")
    if beta == 1:
        if raw is None:
            raise ValueError("beta=1: matching unprojected weights are needed to verify the identity")
        np.testing.assert_allclose(weights, raw, atol=1e-12, rtol=0.)

    # Check the archived transitions against the sampled pair ratios; the ratios do not determine strip colors.
    dominant = stage["dominant_profile"]
    for location, width, old, new in zip(dominant["interface_locations_mm"], widths,
                                        dominant["materials"][:-1], dominant["materials"][1:]):
        if width is None:
            continue
        incoming = weights[:, NAMES.index(new)]
        pair_sum = weights[:, NAMES.index(old)]+incoming
        pair_ratio = np.divide(incoming, pair_sum, out=np.full_like(incoming, np.nan), where=pair_sum > 0.)
        x_mm = x*length
        low = np.flatnonzero((pair_ratio[:-1] <= .1) & (pair_ratio[1:] >= .1) & (x_mm[:-1] < location))
        high = np.flatnonzero((pair_ratio[:-1] <= .9) & (pair_ratio[1:] >= .9) & (x_mm[1:] > location))
        if not (low.size and high.size) or high[0]-low[-1] < 20:
            raise ValueError(f"beta={beta}: projected samples do not resolve the {old} to {new} transition")
        a, b = low[-1], high[0]
        if not x_mm[b]-x_mm[a+1]-1e-9 <= width <= x_mm[b+1]-x_mm[a]+1e-9:
            raise ValueError(f"beta={beta}: projected samples disagree with the reported {old} to {new} width")
    return edges*length, weights


def projection_figure(study, benchmark, knots, *, replay=None):
    uniform, clustered = study["layouts"]
    schedule = study["beta_schedule"]
    if any([stage["beta"] for stage in layout["stages"]] != schedule for layout in (uniform, clustered)):
        raise ValueError("Both knot layouts must cover the recorded continuation stages")
    uniform_profiles = uniform["stages"] if replay is None else replay["stages"]
    if [stage["beta"] for stage in uniform_profiles] != schedule:
        raise ValueError("The uniform profile replay must contain all six continuation stages")
    if replay is not None:
        for stage in uniform_profiles:
            np.testing.assert_array_equal(stage["knots"], knots)
    missing = [stage["beta"] for stage in uniform_profiles
               if stage.get("control_weights") is None and stage.get("projected_weight_profile") is None]
    if missing:
        raise ValueError(f"No optimized controls or projected weight samples for uniform beta={missing}")

    fig = plt.figure(figsize=(3.45, 4.95), layout="none")
    fig.text(.035, .972, "(a) Material distribution with uniform knots", fontsize=9, va="top")
    fig.text(.972, .933, r"Mass (kg m$^{-2}$)", fontsize=8, ha="right", va="center")
    rows = [(rf"$\beta={stage['beta']}$", *projected_strip_data(stage, knots), stage["mass_kg_m2"])
            for stage in uniform_profiles]
    recovered = uniform["recovered_discrete"]
    discrete_rows = [("Discrete\nrecovery", recovered["edges_mm"], recovered["materials"], recovered["mass_kg_m2"])]
    if benchmark is not None:
        discrete_rows.append(("Example 3", np.r_[0., np.cumsum(benchmark["thickness_mm"])],
                              benchmark["materials"], benchmark["mass_kg_m2"]))
    rows.extend((name, np.asarray(edges), np.eye(len(NAMES))[[NAMES.index(m) for m in materials]], mass)
                for name, edges, materials, mass in discrete_rows)
    shared = None
    for i, (name, edges, weights, mass) in enumerate(rows):
        bottom, height = .879-.043*i, .028
        axis = fig.add_axes((.247, bottom, .523, height), sharex=shared)
        if shared is None:
            shared = axis
        last = i == len(rows)-1
        strip(axis, edges, weights, xlabels=last, outline=i >= len(uniform_profiles))
        fig.text(.035, bottom+height/2., name, fontsize=8.3, va="center", linespacing=1.14)
        fig.text(.972, bottom+height/2., f"{mass:.5f}", fontsize=8.3, ha="right", va="center")
        if last:
            axis.set_xlabel("Through-thickness position (mm)", labelpad=3)
    palette_order = list(dict.fromkeys([*(benchmark or recovered)["materials"], *NAMES]))
    materials_legend = [Patch(facecolor=PALETTE[name], label=name) for name in palette_order]
    fig.legend(handles=materials_legend, loc="center", bbox_to_anchor=(.509, .480), ncol=len(palette_order),
               handlelength=1.05, handletextpad=.4, columnspacing=.85, frameon=False)

    fig.text(.035, .438, "(b) Insulation mass", fontsize=9, va="top")
    axis = fig.add_axes((.194, .100, .768, .300))
    axis.set_xscale("log", base=2)
    axis.set(xlim=(.82, 43), ylim=(3.395, 3.447), xlabel=r"Projection exponent $\beta$",
             ylabel=r"Areal mass (kg m$^{-2}$)")
    axis.set_xticks(schedule, [str(beta) for beta in schedule])
    axis.yaxis.set_major_locator(FixedLocator([3.40, 3.41, 3.42, 3.43, 3.44]))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.tick_params(axis="both", width=.55, length=2.6, pad=2.3)
    axis.grid(axis="y", color="#DCE2E6", linewidth=.42)
    axis.set_axisbelow(True)
    if benchmark is not None:
        axis.axhline(benchmark["mass_kg_m2"], color="#535B62", linestyle=(0, (4., 2.3)),
                     linewidth=.85, label="Discrete benchmark", zorder=2)
    # Keep the original curve if the replay agrees at the precision shown in panel (a).
    archived_masses = [f"{stage['mass_kg_m2']:.5f}" for stage in uniform["stages"]]
    replay_masses = [f"{stage['mass_kg_m2']:.5f}" for stage in uniform_profiles]
    uniform_curve = uniform if replay_masses == archived_masses else dict(uniform, stages=uniform_profiles)
    designs = ((uniform_curve, "Uniform knots", DESIGN_STYLES[1]["color"], "o", -4.5),
               (clustered, "Clustered knots", DESIGN_STYLES[2]["color"], "s", 4.5))
    for layout, label, color, marker, offset in designs:
        axis.plot(schedule, [stage["mass_kg_m2"] for stage in layout["stages"]], color=color,
                  label=label, marker=marker, markersize=3.8, markeredgewidth=.55, linewidth=1.05)
        recovery = layout["recovered_discrete"]
        # Display-only horizontal separation keeps the two beta=32 recovery markers legible.
        axis.plot(recovery["source_beta"], recovery["mass_kg_m2"], marker="D", markersize=4.3,
                  linestyle="none", markerfacecolor="white", markeredgewidth=.95, markeredgecolor=color,
                  transform=offset_copy(axis.transData, fig=fig, x=offset, units="points"), zorder=5)
    handles, labels = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="D", markerfacecolor="white", markeredgecolor="#535B62",
                          linestyle="none", markersize=4.3))
    labels.append(r"Discrete recovery at $\beta=32$")
    axis.legend(handles, labels, loc="upper right", handlelength=1.65, labelspacing=.30,
                handletextpad=.55, borderaxespad=.38, frameon=False)
    return fig


def export(figure, output, stem):
    figure.savefig(output / f"{stem}.pdf", format="pdf")
    figure.savefig(output / f"{stem}.png", format="png", dpi=600)
    plt.close(figure)


def mark_transitions(axis, spline, controls, beta, length):
    regions = dominant_regions(spline, controls)
    for lo, hi in projected_transition_bounds(spline, controls, beta, regions):
        lw = .095 if (hi-lo)*length < .1 else .43
        for location in (lo, hi):
            if np.isfinite(location):
                axis.axvline(location*length, lw=lw, ls=(0, (1.65/lw, .88/lw)), color="#172B3A")


def grayness_distribution(report):
    rows = report["stages"]
    width, height = 85 / 25.4 * 72, 66 + 18*len(rows)
    fig = Figure(figsize=(width/72, height/72))

    def label(x, y, text):
        fig.text(x/width, 1-y/height, text, ha="center", va="center", linespacing=1.03)

    label(18, 14, r"Limit $\varepsilon$")
    label(101, 14, "Insulation thickness")
    label(184, 14, "Width\n(mm)")
    label(221.5, 14, "Fraction\n(%)")
    x = (np.arange(4000)+.5)/4000
    names = report["material_order"]
    colors = np.array([to_rgb(PALETTE[name]) for name in names])
    for i, row in enumerate(rows):
        y = 34 + 18*i
        state = row["optimization"]
        length = state["thickness_mm"]
        controls = np.asarray(state["control_weights"])
        spline = BSpline(report["knots"], np.eye(len(controls)), DEGREE, extrapolate=False)
        weights = power_projection(spline(x) @ controls, report["beta"])
        axis = fig.add_axes([37/width, 1-(y+6)/height, 128/width, 12/height])
        axis.imshow((weights @ colors)[None, :, :], extent=(0, length, 0, 1), aspect="auto", interpolation="none")
        mark_transitions(axis, spline, controls, report["beta"], length)
        last = i == len(rows)-1
        axis.set(xlim=(0, 25), xticks=np.arange(0, 26, 5), yticks=[])
        axis.tick_params(axis="x", bottom=last, labelbottom=last, labelsize=8.5, pad=2, length=2.4, width=.5)
        axis.spines[:].set_visible(False)
        if last:
            axis.set_xlabel("Distance from hot face (mm)", labelpad=2, fontsize=8.8)
        pairs = zip(row["materials"], row["materials"][1:])
        transition = dict(zip(pairs, row["widths_10_90_mm"])).get(("AETB-8", "LI-900"))
        label(18, y, f"{row['limit']:.4f}")
        label(184, y, "-" if transition is None else f"{transition:.3f}")
        label(221.5, y, f"{row['discreteness_percent']:.2f}")
    materials = dict.fromkeys(name for row in rows for name in row["materials"])
    handles = [Patch(facecolor=PALETTE[name], label=name) for name in materials]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, 12/height), ncol=3,
               handlelength=1.22, handletextpad=.4, columnspacing=1.5)
    return fig


def grayness_mass_temperature(report):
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
    return fig


def gif_frame(canvas):
    canvas.draw()
    image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
    return image.quantize(colors=256, dither=Image.Dither.NONE)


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
        # Sample long histories for playback, preserving the initial, terminal and retained designs.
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


def export_grayness(report, output):
    output.mkdir(parents=True, exist_ok=True)
    with rc_context({**STYLE, "font.family": "serif", "axes.linewidth": .55, "legend.frameon": False}):
        for name, draw in [("distribution", grayness_distribution), ("mass-temperature", grayness_mass_temperature)]:
            draw(report).savefig(output / f"grayness-{name}.pdf", bbox_inches="tight", pad_inches=.005)
        if all("history" in row for row in report["stages"]):
            with rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}):
                animate_distribution(report, output)
                animate_mass_temperature(report, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", action="store_true", help="Export only the projection continuation figure")
    parser.add_argument("--results", type=Path, default=REFERENCE_RESULTS)
    parser.add_argument("--property-profile", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "example_04_graded_insulation/plots") / "figures"
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.results.read_text(encoding="utf-8"))
    if "limits" in data and "stages" in data:
        export_grayness(data, output)
        return
    if args.projection:
        projection = data["projection_continuation"]
        uniform = next(row for row in projection["layouts"] if row["layout"] == "Uniform")
        knots = uniform["stages"][0].get("knots")
        if knots is None:
            knots = data["independent_verification"]["layouts"][0]["knots"]
        benchmark = data.get("benchmark", {}).get("3")
        seed = args.results.with_name("refinement_seed.json")
        if benchmark is None and seed.is_file():
            original = json.loads(seed.read_text(encoding="utf-8"))["discrete"]["3"]["best"]
            benchmark = dict(materials=original["sequence"], thickness_mm=original["thickness_mm"],
                             mass_kg_m2=original["insulation_mass"])
        for layout in projection["layouts"]:
            row = layout["recovered_discrete"]
            if "mass_kg_m2" not in row:
                row.update(mass_kg_m2=row["insulation_mass_kg_m2"], source_beta=projection["beta_schedule"][-1],
                           edges_mm=np.r_[0., np.cumsum(row["region_thickness_mm"])].tolist())
        with rc_context(STYLE):
            export(projection_figure(projection, benchmark, knots,
                                     replay=data.get("projection_uniform_replay", {"stages": uniform["stages"]})),
                   output, "projection")
        return
    stages = data["parameterization_refinement"]
    layouts = data["independent_verification"]["layouts"]
    if ([stage["control_count"] for stage in stages] != [6, 9, 15]
            or [row["layout"].split()[0] for row in layouts] != ["Uniform", "Hot-face"]
            or data["material_order"] != list(NAMES)
            or not all("final_refined_sqp" in row for row in layouts)):
        raise ValueError("The verified Example 4 results must be complete before plotting")
    properties = data.get("benchmark_property_profile")
    if properties is None:
        profile = args.property_profile or args.results.with_name("benchmark_properties.json")
        properties = json.loads(profile.read_text(encoding="utf-8"))
    with rc_context(STYLE):
        export(refinement_figure(stages), output, "refinement")
        export(comparison_figure(data["benchmark"]["3"], layouts, properties), output, "graded_comparison")


if __name__ == "__main__":
    main()
