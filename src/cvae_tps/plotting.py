"""Shared figure styles and exporters.

Import ``plt`` here before constructing figures. Rendering requires a working
LaTeX installation (and dvipng for Agg); there is no mathtext fallback.
"""

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
import numpy as np


FAMILY_COLORS = {
    "F1": "#218B83",  # Ceramics and glasses
    "F2": "#3577A2",  # Metals and alloys
    "F3": "#5D894E",  # Polymers
    "F4": "#A25A91",  # Polymer-matrix composites
    "F5": "#38434B",  # Carbon and graphite
}
FONT_SIZE = 12  # annotations and other text
LABEL_SIZE = 16
TICK_SIZE = LEGEND_SIZE = 13
FIGURE_SIZE_3D = (7, 7)
PANE_COLOR = "#F4F7F9"
GRID_COLOR = "#BCC8D2"
GRID_WIDTH = 0.6
TRAJECTORY_WIDTH = 1.8
REFERENCE_PLANE_STYLE = dict(facecolors=GRID_COLOR, alpha=0.08,
                             edgecolors="none", linewidths=0)
SUPPORT_BOUNDARY_STYLE = dict(color="#38434B", linewidth=1.5)
SDF_CMAP = LinearSegmentedColormap.from_list(
    "signed_distance", ["#7EA6B8", "#F5F3EF", "#C5A184"], N=257)
PROPERTY_CMAP = "viridis"
PNG_DPI = 300
OUTPUT_FORMATS = ("pdf",)
EXPORT_PADDING = 0.03  # allowance for glyphs/strokes at the crop boundary

# Region-first preset used only by the two final-catalog Ashby figures.
ASHBY_STYLE = dict(
    family_colors={"F1": "#B88710", "F2": "#0072B2", "F3": "#009E73",
                   "F4": "#AA4499", "F5": "#D55E00"},
    reference_temperature=300., elevation=20, azimuth=-63,
    envelope_alpha=0.055, source_linewidth=0.65, augmented_linewidth=1.28,
    reference_linewidth=1.4,
    grid_color="#D9E0E5", grid_linewidth=0.35, pane_color="#FCFDFE",
)

JOURNAL_STYLE = {
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.usetex": True,
    "text.latex.preamble": "",
    "font.size": FONT_SIZE,
    "axes.labelsize": LABEL_SIZE,
    "axes.titlesize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "legend.title_fontsize": LEGEND_SIZE,
    "legend.frameon": False,
    "axes.edgecolor": GRID_COLOR,
    "axes.linewidth": GRID_WIDTH,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": mpl.cycler(color=list(FAMILY_COLORS.values())),
    "grid.color": GRID_COLOR,
    "grid.linewidth": GRID_WIDTH,
    "figure.figsize": FIGURE_SIZE_3D,
    "figure.constrained_layout.use": True,
    "lines.linewidth": TRAJECTORY_WIDTH,
    "lines.markersize": 6,
    "image.cmap": PROPERTY_CMAP,
    "savefig.format": "pdf",
    "savefig.dpi": PNG_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": EXPORT_PADDING,
    "savefig.facecolor": "white",
    "savefig.edgecolor": "none",
}


def configure_plots():
    """Apply/reset project-wide defaults before creating figures."""
    mpl.rcParams.update(JOURNAL_STYLE)


configure_plots()

# Re-export pyplot so project scripts have one standard plotting entry point.
from matplotlib import pyplot as plt  # noqa: E402


def style_3d_axes(ax):
    """Use on Ashby, encoded-space, and decoded-field axes; add no title."""
    ax.set_proj_type("ortho")
    ax.view_init(elev=25, azim=-55)
    ax.set_box_aspect((1, 1, 1), zoom=0.88)
    ax.tick_params(labelsize=TICK_SIZE, pad=2)
    ax.grid(True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_size(LABEL_SIZE)
        axis.labelpad = 12
        axis.set_pane_color(mpl.colors.to_rgba(PANE_COLOR))
        axis.pane.set_edgecolor(GRID_COLOR)
        axis.line.set_color(GRID_COLOR)
        axis.line.set_linewidth(GRID_WIDTH)
        # Matplotlib has no public per-axis 3D grid-style setter.
        axis._axinfo["grid"].update(color=GRID_COLOR, linewidth=GRID_WIDTH)
    return ax


def legend_above(ax, handles, *, ncols=2):
    """Compact frameless legend included in layout and tight PDF export."""
    return ax.legend(handles=handles, loc="lower center",
                     bbox_to_anchor=(0.5, 1.02), ncols=ncols,
                     handlelength=1.5, handletextpad=0.4, columnspacing=1,
                     borderaxespad=0, borderpad=0, labelspacing=0.3)


def trajectory_style(family, *, source_supported):
    """Line only; plot source observations separately, never sampling markers."""
    return dict(color=FAMILY_COLORS[family], linewidth=TRAJECTORY_WIDTH,
                linestyle="-" if source_supported else "--")


def source_observation_style(family):
    """Scatter kwargs for actual source observations, not interpolated knots."""
    return dict(marker="o", s=25, facecolors="none",
                edgecolors=FAMILY_COLORS[family], linewidths=0.8, depthshade=False)


def encoded_point_style(family, *, source_supported):
    """Scatter kwargs: filled source diamonds, open augmented diamonds."""
    color = FAMILY_COLORS[family]
    return dict(marker="D", s=36, facecolors=color if source_supported else "none",
                edgecolors=color, linewidths=0.8, depthshade=False)


def envelope_style(family):
    """plot_surface kwargs; supply a smooth, sufficiently sampled surface."""
    return dict(color=FAMILY_COLORS[family], alpha=0.18, edgecolor="none",
                linewidth=0, antialiased=False, shade=False, rstride=1, cstride=1)


def envelope_outline_style(family):
    return dict(color=FAMILY_COLORS[family], linewidth=0.8)


def signed_distance_style(vmin, vmax):
    """Keep zero off-white even when the negative/positive ranges differ."""
    return dict(cmap=SDF_CMAP, norm=TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax))


def property_field_styles(limits_by_property):
    """Build once, reuse per-property cmap/norm across *all* temperatures.

    Supply {property: (global_min, global_max)} in display units, determined
    over the complete temperature series, not separately for each slice.
    Explicit limits prevent accidental per-temperature autoscaling.
    """
    styles = {}
    for prop, (lower, upper) in limits_by_property.items():
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError(f"Expected finite increasing global limits for {prop}")
        styles[prop] = dict(cmap=PROPERTY_CMAP, norm=Normalize(lower, upper))
    return styles


def save_figure(figure, path):
    """Write one tightly cropped PDF, retaining legends and outward 3D labels.

    Returns a one-element tuple of paths. The caller owns closing the figure.
    """
    stem = Path(path)
    if stem.suffix.lower() in {".png", ".pdf"}:
        stem = stem.with_suffix("")
    output = stem.parent / f"{stem.name}.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    extra = list(figure.get_default_bbox_extra_artists())
    for ax in figure.axes:
        extra.extend(axis.label for axis in (ax.xaxis, ax.yaxis))
        if hasattr(ax, "zaxis"):
            extra.append(ax.zaxis.label)
        if ax.get_legend() is not None:
            extra.append(ax.get_legend())
    figure.savefig(output, format="pdf", bbox_inches="tight",
                   bbox_extra_artists=extra, pad_inches=EXPORT_PADDING)
    return (output,)
