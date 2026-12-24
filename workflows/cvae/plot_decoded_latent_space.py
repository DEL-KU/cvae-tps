"""Render vector PDFs of the final CVAE fields within estimated latent support.

For each temperature, support is the convex hull of encoded catalog materials
whose inclusive intervals contain that temperature. Density uses the full
catalog hull. The hull limits the display of model estimates.
"""

import argparse
import json
from cvae_tps.paths import ROOT

from itertools import zip_longest
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull


from workflows.cvae.plot_encoded_latent_space import (
    FAMILY_COLORS, SLICE_XI_3, draw_hull, encode_catalog,
)
from cvae_tps.cvae.persistence import load_model
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.plotting import (
    ASHBY_STYLE, PROPERTY_CMAP, SUPPORT_BOUNDARY_STYLE, plt, save_figure, style_3d_axes,
)


TEMPERATURES = (300, 600, 900, 1200)
GRID_SIZE = 65
SUPPORT_COLOR = SUPPORT_BOUNDARY_STYLE["color"]
SURFACE_ALPHA = 0.22

# Shared color ranges, ticks and physical isovalues for each property.
FIELDS = {
    "k": (r"$k\;[\mathrm{W\,m^{-1}\,K^{-1}}]$", LogNorm(0.03, 200),
          (0.1, 1, 10, 100), (0.35, 2, 10)),
    "cp": (r"$c_p\;[\mathrm{J\,kg^{-1}\,K^{-1}}]$", Normalize(100, 1800),
           (200, 600, 1000, 1400, 1800), (750, 900, 1050)),
    "rho": (r"$\rho\;[\mathrm{kg\,m^{-3}}]$", LogNorm(50, 20000),
            (100, 1000, 10000), (300, 1500, 6500)),
}

# Six tetrahedra along the 000--111 diagonal of each regular grid cell.
CUBE_CORNERS = np.array(list(np.ndindex(2, 2, 2)))
TETRAHEDRA = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7),
              (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))


def decode_grid(checkpoint, axes):
    """Decode the regular 3D grid and a separate exact xi_3=0 slice in SI units."""
    model, parameters, normalization, _ = checkpoint
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    section = np.stack(np.meshgrid(*axes[:2], [SLICE_XI_3], indexing="ij"), axis=-1)
    latent = np.concatenate((grid.reshape(-1, 3), section.reshape(-1, 3)))
    temperature = normalization.normalize_temperature(TEMPERATURES)
    bounds = normalization.normalize_temperature(normalization.temperature_bounds)
    # Bounds here gate the decoder's temperature input. Each plot separately
    # clips geometry to the hull of materials whose intervals contain its T.
    thermal, density, valid = model.decode(
        parameters, latent, np.broadcast_to(temperature, (len(latent), len(TEMPERATURES))),
        np.broadcast_to(bounds, (len(latent), 2)),
    )
    thermal, density = map(np.asarray, normalization.inverse_properties(thermal, density))
    if not np.asarray(valid).all() or not np.isfinite(thermal).all() or not np.isfinite(density).all():
        raise ValueError("Expected finite decoder values at all requested temperatures")
    fields = {"k": thermal[..., 0], "cp": thermal[..., 1], "rho": density}
    split = grid.size // 3
    for key, values in fields.items():
        volume, plane = np.split(values, [split])
        fields[key] = (volume.reshape((*grid.shape[:-1], *values.shape[1:])),
                       plane.reshape((*section.shape[:2], *values.shape[1:])))
    return fields


def isosurface(axes, field, level):
    """Yield batches of planar triangles or quads from marching tetrahedra."""
    cells = np.indices(np.array(field.shape) - 1).reshape(3, -1).T
    corners = cells[:, None, :] + CUBE_CORNERS
    values = field[tuple(corners.transpose(2, 0, 1))]
    crossing = (values.min(axis=1) < level) & (values.max(axis=1) >= level)
    corners, values = corners[crossing], values[crossing]
    coordinates = np.stack([axis[corners[..., i]] for i, axis in enumerate(axes)], axis=-1)

    for tetrahedron in TETRAHEDRA:
        tetra_values = values[:, tetrahedron]
        order = np.argsort(tetra_values, axis=1)
        sorted_values = np.take_along_axis(tetra_values, order, axis=1)
        vertices = np.take_along_axis(coordinates[:, tetrahedron], order[..., None], axis=1)
        below = (sorted_values < level).sum(axis=1)
        for count in (1, 2, 3):
            selected = below == count
            lo, hi = sorted_values[selected, :count, None], sorted_values[selected, None, count:]
            start, end = vertices[selected, :count, None], vertices[selected, None, count:]
            fraction = ((level - lo) / (hi - lo))[..., None]
            polygons = (start + fraction * (end - start)).reshape(-1, count * (4 - count), 3)
            yield polygons[:, [0, 1, 3, 2]] if count == 2 else polygons


def clip_polygon(polygon, planes):
    """Clip a polygon to the intersection of the given 3D half-spaces."""
    for plane in planes:
        distance = polygon @ plane[:3] + plane[3]
        inside = distance <= 0
        if inside.all():
            continue
        vertices = []
        previous = len(polygon) - 1
        for current, point in enumerate(polygon):
            if inside[previous] != inside[current]:
                fraction = distance[previous] / (distance[previous] - distance[current])
                vertices.append(polygon[previous] + fraction * (point - polygon[previous]))
            if inside[current]:
                vertices.append(point)
            previous = current
        if len(vertices) < 3:
            return np.empty((0, 3))
        polygon = np.asarray(vertices)
    return polygon


def clip_surface(polygons, planes):
    """Keep interior faces and trim boundary faces at the exact hull planes."""
    distance = polygons @ planes[:, :3].T + planes[:, 3]
    completely_inside = (distance <= 0).all(axis=(1, 2))
    completely_outside = (distance > 0).all(axis=1).any(axis=1)
    yield from polygons[completely_inside]
    for polygon in polygons[~(completely_inside | completely_outside)]:
        clipped = clip_polygon(polygon, planes)
        if len(clipped):
            yield clipped


def draw_isosurfaces(ax, axes, field, hull, cmap, norm, levels):
    # From the elevated camera, the portion above the slice is in front of it.
    sections = [(np.vstack((hull.equations, [0, 0, side, -side * SLICE_XI_3])), [], [])
                for side in (1, -1)]
    scaled = np.asarray(norm(field.ravel())).reshape(field.shape)
    for level in levels:
        color = to_rgba(cmap(norm(level)), SURFACE_ALPHA)
        for batch in isosurface(axes, scaled, norm(level)):
            for planes, faces, colors in sections:
                clipped = list(clip_surface(batch, planes))
                faces.extend(clipped)
                colors.extend([color] * len(clipped))
    for (_, faces, colors), zorder in zip(sections, (2, 4)):
        ax.add_collection3d(Poly3DCollection(faces, facecolors=colors, edgecolors="none",
                                            antialiaseds=False, zorder=zorder))


def draw_slice(ax, axes, values, hull, cmap, norm):
    x, y = axes[:2]
    rectangle = np.array([(x[0], y[0], SLICE_XI_3), (x[-1], y[0], SLICE_XI_3),
                          (x[-1], y[-1], SLICE_XI_3), (x[0], y[-1], SLICE_XI_3)])
    section = clip_polygon(rectangle, hull.equations)
    perimeter = np.vstack((section, section[0]))
    projected = np.asarray(proj3d.proj_transform(*perimeter.T, ax.get_proj())[:2]).T
    clip = PlotPath(projected, closed=True)
    levels = norm.inverse(np.linspace(0, 1, 19))
    kwargs = dict(zdir="z", offset=SLICE_XI_3, levels=levels)
    fill = ax.contourf(x, y, values.T, **kwargs, cmap=cmap, norm=norm, alpha=0.60,
                       extend="both", antialiased=False, zorder=3)
    lines = ax.contour(x, y, values.T, **kwargs, colors=[to_rgba(SUPPORT_COLOR, 0.32)],
                       linewidths=0.38, zorder=3.1)
    for contour in (fill, lines):
        contour.set_clip_path(clip, ax.transData)
    ax.plot(*perimeter.T, color=SUPPORT_COLOR, linewidth=0.85, alpha=0.68, zorder=3.2)


def draw_materials(ax, materials, points, eligible):
    families = np.asarray([material["family_id"] for material in materials])
    for family, color in FAMILY_COLORS.items():
        members = families == family
        ax.scatter(*points[members & eligible].T, s=31, color=color, edgecolors="white",
                   linewidths=0.65, depthshade=False, zorder=6)
        ax.scatter(*points[members & ~eligible].T, s=27, facecolors="none", edgecolors=color,
                   linewidths=0.85, depthshade=False, zorder=5)


def legend_handles(*, thermal, temperature=None):
    families = [Line2D([], [], color=color, marker="o", linestyle="none", markersize=5.5,
                       label=FAMILIES[family]) for family, color in FAMILY_COLORS.items()]
    support_label = "Estimated support" if temperature is None else (
        rf"Estimated support at ${temperature}\,\mathrm{{K}}$")
    support = Patch(facecolor=to_rgba(SUPPORT_COLOR, 0.055), edgecolor=to_rgba(SUPPORT_COLOR, 0.45),
                    label=support_label)
    geometry = [support, Patch(facecolor=to_rgba("#61918B", 0.60), edgecolor=SUPPORT_COLOR,
                               linewidth=0.6, label=rf"$\xi_3={SLICE_XI_3:g}$ contour slice"),
                Patch(facecolor=to_rgba("#61918B", SURFACE_ALPHA), label="Decoded isosurfaces")]
    markers = []
    if thermal:
        geometry.insert(0, Line2D([], [], color=SUPPORT_COLOR, alpha=0.38, linewidth=0.8,
                                  linestyle="--", label="Catalog hull"))
        markers = [Line2D([], [], color=SUPPORT_COLOR, marker="o", linestyle="none", markersize=5.4,
                          markerfacecolor=face, label=label)
                   for face, label in ((SUPPORT_COLOR, "Within interval"), ("none", "Outside interval"))]
    return families, geometry, markers


def draw_legends(fig, temperature):
    families, geometry, markers = legend_handles(thermal=temperature is not None,
                                                temperature=temperature)
    legend_style = dict(loc="upper center", fontsize=10.5, handlelength=1.15, handletextpad=0.45,
                        columnspacing=0.9, borderaxespad=0, borderpad=0)
    fig.legend(handles=families, bbox_to_anchor=(0.5, 0.99), ncols=5, **legend_style)
    if markers:
        fig.legend(handles=markers, bbox_to_anchor=(0.5, 0.907), ncols=2, **legend_style)
    fig.legend(handles=geometry, bbox_to_anchor=(0.5, 0.948), ncols=len(geometry), **legend_style)


def style_field_axes(ax, limits, *, compact=False):
    style_3d_axes(ax)
    ax.view_init(elev=25, azim=-150)  # Keep the heat-capacity surfaces in view.
    ax.set_box_aspect(np.ptp(limits, axis=1), zoom=1.1 if compact else 1.18)
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
           xlabel=r"$\xi_1$", ylabel=r"$\xi_2$", zlabel=r"$\xi_3$")
    ax.tick_params(labelsize=9 if compact else 12, pad=0 if compact else 2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(ASHBY_STYLE["pane_color"])
        axis._axinfo["grid"].update(color=ASHBY_STYLE["grid_color"],
                                   linewidth=ASHBY_STYLE["grid_linewidth"])
        axis.set_major_locator(MultipleLocator(1))
        axis.labelpad = 2 if compact else 6
        axis.label.set_fontsize(11 if compact else 14)


def draw_field(ax, axes, materials, points, catalog_hull, hull, eligible, prop, field, section):
    _, norm, _, isovalues = FIELDS[prop]
    cmap = plt.get_cmap(PROPERTY_CMAP)
    if hull is not catalog_hull:
        vertices = catalog_hull.points[catalog_hull.vertices]
        projection = np.asarray(proj3d.proj_transform(*vertices.T, ax.get_proj())[:2]).T
        outline = vertices[ConvexHull(projection).vertices]
        ax.plot(*np.vstack((outline, outline[0])).T, color=SUPPORT_COLOR, alpha=0.38,
                linewidth=0.8, linestyle="--", zorder=1.1)
    draw_hull(ax, hull, SUPPORT_COLOR, face_alpha=0.028, edge_alpha=0.19)
    draw_isosurfaces(ax, axes, field, hull, cmap, norm, isovalues)
    draw_slice(ax, axes, section, hull, cmap, norm)
    draw_materials(ax, materials, points, eligible)


def add_colorbar(fig, position, prop):
    label, norm, ticks, isovalues = FIELDS[prop]
    color_axes = fig.add_axes(position)
    mappable = plt.cm.ScalarMappable(cmap=PROPERTY_CMAP, norm=norm)
    colorbar = fig.colorbar(mappable, cax=color_axes, ticks=ticks)
    colorbar.set_label(label, size=14)
    colorbar.ax.tick_params(labelsize=11)
    colorbar.add_lines(isovalues, ["0.28"] * len(isovalues), [0.7] * len(isovalues))
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")  # Cover hairline seams in vector viewers.


def plot_field(axes, limits, materials, points, catalog_hull, eligible, prop, temperature, field, section):
    hull = catalog_hull if temperature is None else ConvexHull(points[eligible])
    fig = plt.figure(figsize=(7.6, 6.1), layout="none")
    ax = fig.add_axes((-0.04, -0.028, 0.97, 0.91), projection="3d", computed_zorder=False)
    style_field_axes(ax, limits)
    draw_field(ax, axes, materials, points, catalog_hull, hull, eligible, prop, field, section)
    draw_legends(fig, temperature)
    add_colorbar(fig, (0.855, 0.245, 0.023, 0.46), prop)
    return fig


def plot_combined(axes, limits, materials, points, catalog_hull, eligible, fields):
    fig = plt.figure(figsize=(14.6, 8.0), layout="none")
    width, height = 0.215, 0.407
    columns = 0.010 + 0.224 * np.arange(len(TEMPERATURES))
    hulls = [ConvexHull(points[mask]) for mask in eligible]
    for index, (left, temperature) in enumerate(zip(columns, TEMPERATURES)):
        fig.text(left + width / 2, 0.902, rf"${temperature}\,\mathrm{{K}}$",
                 ha="center", va="center", fontsize=14)
        for prop, bottom in (("k", 0.473), ("cp", 0.052)):
            ax = fig.add_axes((left, bottom, width, height), projection="3d", computed_zorder=False)
            style_field_axes(ax, limits, compact=True)
            field, section = fields[prop]
            draw_field(ax, axes, materials, points, catalog_hull, hulls[index], eligible[index],
                       prop, field[..., index], section[..., index])
    for prop, bottom in (("k", 0.473), ("cp", 0.052)):
        add_colorbar(fig, (0.903, bottom + 0.10, 0.011, 0.21), prop)

    families, geometry, markers = legend_handles(thermal=True)
    # Matplotlib fills legend columns top to bottom.
    rows = (families + geometry[:1], geometry[1:] + markers)
    handles = [item for column in zip_longest(*rows) for item in column if item is not None]
    fig.legend(handles=handles, ncols=6, loc="upper center", bbox_to_anchor=(0.45, 0.988),
               fontsize=11, borderaxespad=0, handlelength=1.3, handletextpad=0.45,
               columnspacing=1.6, labelspacing=0.55)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--evaluate-only", action="store_true", help="Save evaluated fields without figures")
    source.add_argument("--from-data", type=Path, help="Render a previously evaluated grid")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/cvae")
    parser.add_argument("--combined-only", action="store_true", help="Export only the two-row comparison")
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    output = output_directory(args.output, "cvae/decoded_latent_space")
    output.mkdir(parents=True, exist_ok=True)
    if args.from_data:
        with np.load(args.from_data, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["temperatures_K"], TEMPERATURES)
            materials = json.loads(saved["materials"].item())
            points, limits, axes = (saved[key] for key in ("sites", "limits", "axes"))
            fields = {prop: (saved[prop], saved[prop+"_slice"]) for prop in ("k", "cp", "rho")}
    else:
        checkpoint = load_model(args.checkpoint / "model.pt")
        materials, points = encode_catalog(args.checkpoint, checkpoint)
        pad = 0.09 * np.ptp(points, axis=0)
        limits = np.column_stack((points.min(axis=0) - pad, points.max(axis=0) + pad))
        axes = [np.linspace(*bounds, GRID_SIZE) for bounds in limits]
        fields = decode_grid(checkpoint, axes)
        arrays = {key: value for prop, (full, cut) in fields.items()
                  for key, value in ((prop, full), (prop+"_slice", cut))}
        np.savez_compressed(output / "decoded_fields.npz", sites=points, limits=limits, axes=axes,
                            materials=json.dumps(materials), temperatures_K=TEMPERATURES, **arrays)
        if args.evaluate_only:
            return
    args.output = output / "figures"
    intervals = np.asarray([material["temperature_range_K"] for material in materials])
    catalog_hull = ConvexHull(points)
    eligible = [(intervals[:, 0] <= t) & (t <= intervals[:, 1]) for t in TEMPERATURES]
    if not args.combined_only:
        export_individual(args.output, axes, limits, materials, points, catalog_hull, eligible, fields)
    fig = plot_combined(axes, limits, materials, points, catalog_hull, eligible, fields)
    (path,) = save_figure(fig, args.output / "decoded_k_cp_combined.pdf")
    plt.close(fig)
    print(path)


def export_individual(output, axes, limits, materials, points, catalog_hull, eligible, fields):
    for prop, (field, section) in fields.items():
        queries = (None,) if prop == "rho" else TEMPERATURES
        for index, temperature in enumerate(queries):
            if temperature is None:
                mask = np.ones(len(points), dtype=bool)
                values, slice_values = field, section
                suffix = ""
            else:
                mask = eligible[index]
                values, slice_values = field[..., index], section[..., index]
                suffix = f"_{temperature}K"
            fig = plot_field(axes, limits, materials, points, catalog_hull, mask,
                             prop, temperature, values, slice_values)
            (path,) = save_figure(fig, output / f"decoded_{prop}{suffix}.pdf")
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    main()
