"""Compare raw and source-anchored CVAE conductivity on a latent plane at 900 K.

Run from the repository root with python -m workflows.cvae.plot_rbf_correction and a working LaTeX installation.
"""

import argparse
from pathlib import Path
from cvae_tps.paths import output_directory

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import patheffects as pe
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter

from cvae_tps.optimization.layered_insulation import NAMES, load_case


TEMPERATURE = 900.0
PLANE_NAMES = ("LI-900", "AETB-8", "AETB-12")
GRID_CELLS = 128
FONT_SIZE = 12
TITLE_SIZE = 14
INK = "#15202e"
CMAP = LinearSegmentedColormap.from_list(
    "navy_to_aqua", ["#112748", "#214C71", "#1D7692", "#39A7B4", "#87D6CF", "#DAF4E7"], 512,
)


def plane_grid(anchors):
    """Return the display grid and its coordinates in the original latent space."""
    origin, aetb8, aetb12 = anchors
    u = aetb12 - origin
    u /= np.linalg.norm(u)
    v = aetb8 - origin
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    basis = np.stack((u, v))
    offsets = (anchors - origin) @ basis.T
    np.testing.assert_allclose(origin + offsets @ basis, anchors, rtol=0, atol=1e-14)

    # Use a rectangular window with 25% padding along each in-plane coordinate.
    pad = 0.25 * np.ptp(offsets, axis=0)
    lower = offsets.min(axis=0) - pad
    span = offsets.max(axis=0) + pad - lower
    axis = np.linspace(0, 1, GRID_CELLS + 1)
    x, y = np.meshgrid(axis, axis)
    latent = origin + (lower + np.stack((x, y), axis=-1) * span) @ basis
    return x, y, latent, (offsets - lower) / span


def conductivity_fields(decoder, latent):
    """Evaluate both fields at 3D coordinates, in W/(m K)."""
    temperature = jnp.asarray(TEMPERATURE)
    query = jnp.broadcast_to(temperature, (len(latent), 1))
    original = jnp.exp(decoder.original_log_thermal(latent, query)[:, 0, 0])
    corrected = jax.vmap(decoder.thermal, in_axes=(0, None))(latent, temperature)[:, 0]
    fields = np.asarray(jnp.stack((original, corrected)))
    if not np.isfinite(fields).all():
        raise ValueError("Expected finite conductivity at every latent coordinate")
    return fields


def project(x, y, z):
    """Use the same orthographic projection for both panels."""
    return np.stack((x - 0.82 * y, 0.34 * x + 0.415 * y + 0.86 * z), axis=-1)


def label(ax, x, y, text, size=FONT_SIZE, **kwargs):
    ax.text(x, y, text, va="center", ha="center", fontsize=size, color=INK, **kwargs)


def draw_surface(ax, points, conductivity, scale):
    corners = np.stack((points[:-1, :-1], points[:-1, 1:],
                        points[1:, 1:], points[1:, :-1]), axis=2)
    mean = 0.25 * (conductivity[:-1, :-1] + conductivity[:-1, 1:]
                   + conductivity[1:, 1:] + conductivity[1:, :-1])
    faces = CMAP(scale(mean))

    # Paint faces and grid lines from back to front so crests hide the far grid.
    for row in reversed(range(GRID_CELLS)):
        ax.add_collection(PolyCollection(corners[row, ::-1], facecolors=faces[row, ::-1],
                                         edgecolors="face", linewidths=0.19, zorder=2,
                                         joinstyle="round"))
        if row % 8 == 7:
            edge = row == GRID_CELLS - 1
            ax.plot(*points[row + 1].T, color=INK, alpha=0.90 if edge else 0.56,
                    lw=0.56 if edge else 0.42, zorder=2)
        if row == 0:
            ax.plot(*points[0].T, color=INK, alpha=0.78, lw=0.48, zorder=2)
        for column in range(0, GRID_CELLS + 1, 8):
            edge = column in (0, GRID_CELLS)
            ax.plot(*points[row:row + 2, column].T, color=INK, alpha=0.78 if edge else 0.38,
                    lw=0.48 if edge else 0.30, zorder=2, solid_capstyle="butt")


def draw_panel(ax, x, y, field, scale, anchors, original, reference, *, show_arrows):
    ax.set(xlim=(-1.12, 1.055), ylim=(-0.14, 1.48))
    ax.set_axis_off()

    def line(x, y, z, **kwargs):
        ax.plot(*project(*map(np.asarray, (x, y, z))).T, **kwargs)

    line([0, 1], [0, 0], 0, lw=0.68, color=INK, zorder=1)
    line([0, 0], [0, 1], 0, lw=0.68, color=INK, zorder=1)
    line([0, 0], [1, 1], [0, 1.07], lw=0.68, color=INK, zorder=1)
    for edge_x, edge_y in (([0, 1], [1, 1]), ([1, 1], [0, 1])):
        line(edge_x, edge_y, 0, lw=0.42, color="#97a1ab", ls=(0, (3, 2)), zorder=1)
    label(ax, 0.555, 0.097, r"$u$")
    label(ax, -0.466, 0.125, r"$v$")
    label(ax, -0.82, 1.40, r"$k$")
    for tick in (scale.vmin, (scale.vmin + scale.vmax) / 2, scale.vmax):
        tick_x, tick_y = project(0, 1, scale(tick))
        ax.plot([tick_x - 0.023, tick_x], [tick_y, tick_y], lw=0.55, color=INK)
        ax.annotate(f"{tick:g}", (tick_x, tick_y), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=FONT_SIZE, color=INK)

    draw_surface(ax, project(x, y, scale(field)), field, scale)
    # Offset the arrows sideways so the markers do not hide their short shafts.
    arrow_coords = mpl.transforms.offset_copy(ax.transData, fig=ax.figure, x=-7, units="points")
    for name, (u, v), predicted, source in zip(PLANE_NAMES, anchors, original, reference):
        start = project(u, v, scale(predicted))
        end = project(u, v, scale(source))
        if show_arrows:
            arrow = ax.annotate(
                "", xy=end, xytext=start, xycoords=arrow_coords, textcoords=arrow_coords,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=9.5, color=INK,
                                shrinkA=0, shrinkB=0, lw=1.35),
                zorder=4,
            )
            arrow.arrow_patch.set_path_effects([pe.withStroke(linewidth=3.25, foreground="white")])
            ax.scatter(*start, s=12, facecolors="white", edgecolors=INK, linewidth=0.72, zorder=5)
        ax.scatter(*end, s=24, facecolors=INK, edgecolors="white", linewidth=0.72, zorder=6)
        below = name == "AETB-12"
        ax.annotate(
            name, end, xytext=(0, -12) if below else (8, 3), textcoords="offset points",
            ha="center" if below else "left", va="center",
            fontsize=FONT_SIZE, color=INK, zorder=7,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white",
                      edgecolor="#b8c6ce", linewidth=0.45),
        )


def plot_fields(x, y, fields, anchors, original, reference):
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.unicode_minus": False,
    })
    step = 0.01  # Round out to hundredths of W/(m K).
    scale = Normalize(step * np.floor(fields.min() / step), step * np.ceil(fields.max() / step))
    fig = plt.figure(figsize=(7.06, 3.5))
    titles = ("(a)  CVAE prediction", "(b)  RBF-corrected prediction")
    for panel, (field, title) in enumerate(zip(fields, titles)):
        ax = fig.add_axes([0.005 + panel * 0.495, 0.185, 0.49, 0.735])
        draw_panel(ax, x, y, field, scale, anchors, original, reference, show_arrows=panel == 0)
        label(ax, 0.5, 1.015, title, TITLE_SIZE, transform=ax.transAxes)

    bar = fig.add_axes([0.516, 0.142, 0.352, 0.036])
    ticks = np.linspace(scale.vmin, scale.vmax, round((scale.vmax - scale.vmin) / step) + 1)
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=scale, cmap=CMAP), cax=bar,
                            orientation="horizontal", ticks=ticks,
                            format=FormatStrFormatter("%.2f"))
    colorbar.outline.set_visible(False)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    bar.tick_params(length=2, width=0.55, color=INK, labelcolor=INK, labelsize=FONT_SIZE, pad=2)
    colorbar.set_label(r"Thermal conductivity at $900\,\mathrm{K}$  [$\mathrm{W\,m^{-1}\,K^{-1}}$]",
                       fontsize=FONT_SIZE, color=INK, labelpad=2)

    key = fig.add_axes([0.095, 0.034, 0.30, 0.135])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.set_axis_off()
    for y, face, text in ((0.75, "white", "CVAE prediction"), (0.24, INK, "Database value")):
        key.scatter(0.085, y, s=24, facecolors=face, edgecolors=INK, linewidth=0.78)
        key.text(0.158, y, text, ha="left", va="center", fontsize=FONT_SIZE, color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-plots", action="store_true")
    mode.add_argument("--from-data", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "cvae/rbf_correction")
    output.mkdir(parents=True, exist_ok=True)
    if args.from_data:
        with np.load(args.from_data, allow_pickle=False) as data:
            render(output, *(data[key] for key in ("x", "y", "fields", "anchors", "raw_on_plane", "source_on_plane")))
        return
    _, sites, decoder, materials, *_ = load_case()
    if not decoder.bounds[0] <= TEMPERATURE <= decoder.bounds[1]:
        raise ValueError("900 K is outside the common insulation support")
    plane_indices = [NAMES.index(name) for name in PLANE_NAMES]
    x, y, latent, anchors = plane_grid(sites[plane_indices])
    fields = conductivity_fields(decoder, latent.reshape(-1, 3)).reshape(2, *x.shape)

    reference = np.asarray([material.conductivity(TEMPERATURE) for material in materials])
    original, corrected = conductivity_fields(decoder, sites)
    np.testing.assert_allclose(corrected, reference, rtol=32 * np.finfo(float).eps, atol=0)
    print("Conductivity and signed errors at 900 K [W/(m K)]")
    print(f"{'Material':<10} {'Database':>15} {'CVAE':>15} {'RBF-corrected':>15} "
          f"{'CVAE error':>15} {'RBF error':>15}")
    for name, source, before, after in zip(NAMES, reference, original, corrected):
        print(f"{name:<10} {source:15.12f} {before:15.12f} {after:15.12f} "
              f"{before - source:+15.8e} {after - source:+15.8e}")

    np.savez_compressed(output / "conductivity.npz", x=x, y=y, fields=fields, latent=latent, anchors=anchors,
                        raw_on_plane=original[plane_indices], source_on_plane=reference[plane_indices],
                        sites=sites, materials=NAMES, plane_materials=PLANE_NAMES, temperature_K=TEMPERATURE,
                        source_W_mK=reference, raw_W_mK=original, corrected_W_mK=corrected)
    if not args.no_plots:
        render(output, x, y, fields, anchors, original[plane_indices], reference[plane_indices])


def render(output, x, y, fields, anchors, raw, source):
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig = plot_fields(x, y, fields, anchors, raw, source)
    for extension in (".pdf", ".png"):
        path = figures / ("rbf_correction" + extension)
        fig.savefig(path, dpi=600)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
