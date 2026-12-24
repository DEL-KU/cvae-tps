"""Temperature strips: a 1D field displayed across a rectangular stack.

The runnable fixed-property stack examples live in workflows.verification.verify_linear
and workflows.verification.verify_nonlinear.
"""

import numpy as np


def plot_temperature_strip(mesh, temperature, *, time=None, temperature_limits=None):
    """Return a figure with magma colors varying only along thickness x.

    The vertical dimension is illustrative, not a second spatial coordinate.
    Interpolate the nodal FE temperatures linearly in physical x, then apply
    the colormap; this preserves nonuniform element and layer thicknesses.
    Supply temperature_limits=(Tmin, Tmax) to share a scale across snapshots.
    """
    from cvae_tps.plotting import plt
    from matplotlib.colors import Normalize

    x = np.asarray(mesh.coords)
    temperature = np.asarray(temperature)
    if temperature.shape != x.shape or not np.all(np.isfinite(temperature)):
        raise ValueError("Supply one finite temperature per mesh node")
    limits = (float(temperature.min()), float(temperature.max())) if temperature_limits is None else temperature_limits
    vmin, vmax = map(float, limits)
    if not np.isfinite([vmin, vmax]).all() or vmin > vmax:
        raise ValueError("Temperature limits must be finite and increasing")
    if vmin == vmax:
        vmin, vmax = vmin - .5, vmax + .5

    # Pixel centers are placed at their true x positions within the image extent.
    edges = np.linspace(x[0], x[-1], 2049)
    sample_x = (edges[:-1] + edges[1:]) / 2
    strip = np.interp(sample_x, x, temperature)[None, :]
    fig, (ax, colorbar_ax) = plt.subplots(
        2, 1, figsize=(7.2, 3.4), height_ratios=(1, .13))
    image = ax.imshow(strip, extent=(x[0], x[-1], 0, 1), origin="lower",
                      aspect="auto", interpolation="nearest", cmap="magma",
                      norm=Normalize(vmin=vmin, vmax=vmax))
    ax.set(xlim=(x[0], x[-1]), ylim=(0, 1), yticks=[], xlabel=r"Thickness $x$ [m]")
    boundaries = np.r_[x[0], x[0] + np.cumsum([layer.thickness for layer in mesh.layers])]
    for interface in boundaries[1:-1]:
        ax.axvline(interface, color="white", linestyle="--", linewidth=1.1, alpha=.85)
    centers = (boundaries[:-1] + boundaries[1:]) / 2
    labels = [layer.name or f"Layer {i + 1}" for i, layer in enumerate(mesh.layers)]
    narrow_layers = np.any(np.diff(boundaries)/(x[-1]-x[0]) < .1)
    if narrow_layers:
        # Spread labels evenly, with leaders to the true locations of thin films.
        for i, (center, label) in enumerate(zip(centers, labels)):
            ax.annotate(label, xy=(center, 1), xycoords=("data", "axes fraction"),
                        xytext=((i+.5)/len(labels), 1.18), textcoords="axes fraction",
                        ha="center", va="bottom", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="0.35", linewidth=.8))
    else:
        layer_axis = ax.secondary_xaxis("top")
        layer_axis.set_xticks(centers)
        layer_axis.set_xticklabels(labels)
        layer_axis.tick_params(length=0, pad=7)
    title = "Temperature through the stack" if time is None else rf"Temperature at $t = {time:g}\,\mathrm{{s}}$"
    ax.set_title(title, pad=52 if narrow_layers else 34)
    colorbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal")
    colorbar.set_label(r"Temperature $T$ [K]")
    return fig
