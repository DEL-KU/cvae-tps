"""Plot the final CVAE codes, decoded family similarity, and support distance."""

import argparse
import json
from cvae_tps.paths import ROOT

from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax

from cvae_tps.cvae.final import prepare_data
from cvae_tps.cvae.persistence import load_model, sha256
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.plotting import (
    ASHBY_STYLE, SUPPORT_BOUNDARY_STYLE, plt, save_figure, signed_distance_style,
    style_3d_axes,
)

FAMILY_COLORS = ASHBY_STYLE["family_colors"]
FAMILY_BANDWIDTH = 0.40  # Gaussian kernel width in normalized property units.
FAMILY_ANCHOR_WIDTH = 0.34  # Latent units.
FIELD_SUPPORT_WIDTH = 0.46  # Latent units.
FIELD_OPACITY = 0.30
SLICE_MIN_OPACITY = 0.035
SLICE_EDGE_COLOR = to_rgba("#637785", 0.44)
SLICE_EDGE_WIDTH = 0.43
SOURCE_ENVELOPE_RADIUS = 0.065  # Latent units.
SLICE_XI_3 = 0.0  # Near the catalog mean in this coordinate.
ENCODED_FONT_SIZE = 12
MARKERS = {True: ("o", "Fully source-supported"), False: ("D", "Family-guided")}
MATERIAL_LABELS = (
    ("myers2000_saffil", "Saffil", (-22, 7)),
    ("myers2000_nomex_rtv", "RTV-coated Nomex", (16, 23)),
    ("kurz2021_peek_plate", "PEEK", (-20, 16)),
    ("jardin2020_42crmo4", "42CrMo4 steel", (-24, 17)),
    ("hay2022_refractory_004", "Graphite", (-19, -12)),
)


def encode_catalog(directory, checkpoint=None):
    """Use the saved model and preprocessing to encode one mean per identity."""
    if checkpoint is None:
        checkpoint = load_model(directory / "model.pt")
    model, parameters, normalization, metadata = checkpoint
    catalog_path = directory / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    materials = catalog["materials"]
    if (sha256(catalog_path) != metadata["catalog_sha256"]
            or [m["model_id"] for m in materials] != metadata["preprocessing"]["fitted_material_ids"]
            or model.latent_dim != 3):
        raise ValueError("Expected the saved three-dimensional CVAE and its frozen catalog")
    _, batch = prepare_data(catalog, normalization)
    mean, _ = model.encode(parameters, batch["samples"], batch["density"], batch["valid_mask"])
    return materials, np.asarray(mean)


def signed_distance(points, hull):
    """Euclidean distance to the closest 3D face, edge, or vertex of the hull."""
    distance = np.full(len(points), np.inf)
    for triangle in hull.points[hull.simplices]:
        a, b, c = triangle
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        projection_in_face = np.ones(len(points), dtype=bool)
        for start, end in zip(triangle, (b, c, a)):
            edge = end - start
            offset = points - start
            projection_in_face &= offset @ np.cross(normal, edge) >= 0
            fraction = np.clip((offset @ edge) / (edge @ edge), 0, 1)
            distance = np.minimum(distance, np.linalg.norm(offset - fraction[:, None] * edge, axis=1))
        # When the orthogonal projection lies on the triangle, check its face too.
        plane_distance = np.abs((points - a) @ normal)
        distance = np.minimum(distance, np.where(projection_in_face, plane_distance, np.inf))

    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    inside = np.all(points @ normals.T + offsets <= 0, axis=1)
    return np.where(inside, -distance, distance)


def style_encoded_axes(ax, limits, *, with_colorbar=False):
    """Apply the encoded-space camera, latent axes, and grid to an existing panel."""
    style_3d_axes(ax)
    ax.view_init(elev=25, azim=-122)
    ax.set_box_aspect(np.ptp(limits, axis=1), zoom=1.18)
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2],
           xlabel=r"$\xi_1$", ylabel=r"$\xi_2$", zlabel=r"$\xi_3$")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(ASHBY_STYLE["pane_color"] if with_colorbar else "white")
        axis._axinfo["grid"].update(color=ASHBY_STYLE["grid_color"] if with_colorbar else "0.87",
                                   linewidth=ASHBY_STYLE["grid_linewidth"])
        axis.set_major_locator(MultipleLocator(1))
        axis.labelpad = 6


def make_axes(limits, *, with_colorbar=False):
    fig = plt.figure(figsize=(7.6, 6.1), layout="none")
    left = -0.06 if with_colorbar else -0.01
    ax = fig.add_axes((left, 0.00, 0.98, 0.90), projection="3d", computed_zorder=False)
    style_encoded_axes(ax, limits, with_colorbar=with_colorbar)
    return fig, ax


def draw_hull(ax, hull, color, *, face_alpha, edge_alpha):
    ax.add_collection3d(Poly3DCollection(
        hull.points[hull.simplices], facecolors=to_rgba(color, face_alpha),
        edgecolors=to_rgba(color, edge_alpha), linewidths=0.65, zorder=1,
    ))


def decoded_family_weights(materials, points, samples, decoder, bandwidth=FAMILY_BANDWIDTH):
    """Normalize family-mean Gaussian affinities to decoded catalog signatures."""
    model, parameters, normalization = decoder
    bounds = np.asarray([m["temperature_range_K"] for m in materials])
    lower, upper = bounds[:, 0].max(), bounds[:, 1].min()
    if lower >= upper:
        raise ValueError("The catalog needs a common temperature interval for family comparison")
    temperature = np.asarray(normalization.normalize_temperature(np.linspace(lower, upper, 16)))
    latent = np.vstack((points, samples))
    thermal, density, _ = model.decode(
        parameters, latent, np.broadcast_to(temperature, (len(latent), temperature.size)),
        np.broadcast_to(temperature[[0, -1]], (len(latent), 2)),
    )

    # Decoder outputs already use the fit's standardized log-property units.
    # Give each property equal weight, averaging k and cp across temperature.
    curves = np.asarray(thermal).reshape(len(latent), -1) / np.sqrt(3 * temperature.size)
    signatures = np.column_stack((curves, np.asarray(density) / np.sqrt(3)))
    catalog, grid = np.split(signatures, [len(points)])
    log_affinity = -cdist(grid, catalog, metric="sqeuclidean") / (2 * bandwidth**2)
    family_ids = np.asarray([m["family_id"] for m in materials])
    log_scores = []
    for family in FAMILY_COLORS:
        members = family_ids == family
        log_scores.append(logsumexp(log_affinity[:, members], axis=1) - np.log(members.sum()))
    return softmax(np.column_stack(log_scores), axis=1)


def anchor_family_weights(decoded, family_ids, squared_distances):
    """Blend in local family labels with Gaussian-tapered inverse-square weights.

    Scale all terms by the nearest squared distance to evaluate the exact
    limit at a catalog point. There the decoder term vanishes and its own
    family has unit weight. Away from the catalog the decoder term dominates.
    """
    width_squared = FAMILY_ANCHOR_WIDTH**2
    nearest_squared = squared_distances.min(axis=1, keepdims=True)
    relative = np.divide(nearest_squared, squared_distances,
                         out=np.ones_like(squared_distances), where=squared_distances > 0)
    anchors = relative * np.exp(-squared_distances / (2 * width_squared))
    membership = np.equal.outer(family_ids, list(FAMILY_COLORS))
    decoded_scale = nearest_squared / width_squared
    blended = decoded_scale * decoded + anchors @ membership
    return blended / (decoded_scale + anchors.sum(axis=1, keepdims=True))


def marker_clearance(projection, samples, points, squared_distances, own_weights):
    """Soften conflicting slice colors that overlap a marker only in projection."""
    sample_xy = np.asarray(proj3d.proj_transform(*samples.T, projection)[:2]).T
    marker_xy = np.asarray(proj3d.proj_transform(*points.T, projection)[:2]).T
    projected_scale = np.linalg.norm(projection[0, :3]) / abs(projection[3, 3])
    screen_width = 0.11 * projected_scale
    near_marker = np.exp(-cdist(sample_xy, marker_xy, "sqeuclidean") / (2 * screen_width**2))
    off_slice = 1 - np.exp(-squared_distances / (2 * 0.24**2))
    return np.prod(1 - 0.94 * near_marker * off_slice * (1 - own_weights), axis=1)


def draw_family_field(ax, materials, points, limits, decoder):
    """Draw three outlined horizontal cross-sections of the latent field."""
    grid_size, slice_count = 65, 3
    fraction = (np.arange(grid_size) + 0.5) / grid_size
    heights = limits[2, 0] + np.ptp(limits[2]) * (np.arange(slice_count) + 0.5) / slice_count
    x, y = limits[:2, :1] + np.ptp(limits[:2], axis=1)[:, None] * fraction
    z_grid, y_grid, x_grid = np.meshgrid(heights, y, x, indexing="ij")
    samples = np.column_stack((x_grid.ravel(), y_grid.ravel(), z_grid.ravel()))
    decoded = decoded_family_weights(materials, points, samples, decoder)
    squared_distances = cdist(samples, points, metric="sqeuclidean")
    family_ids = [m["family_id"] for m in materials]
    weights = anchor_family_weights(decoded, family_ids, squared_distances)
    palette = np.asarray([to_rgb(color) for color in FAMILY_COLORS.values()])
    rgb = (weights @ palette).reshape((*x_grid.shape, 3))

    # Keep the full planes visible while emphasizing data-supported regions.
    proximity = np.exp(-squared_distances / (2 * FIELD_SUPPORT_WIDTH**2))
    support = 1 - np.prod(1 - proximity, axis=1)
    projection = ax.get_proj()
    family_columns = [list(FAMILY_COLORS).index(family) for family in family_ids]
    clearance = marker_clearance(projection, samples, points, squared_distances, weights[:, family_columns])
    alpha = SLICE_MIN_OPACITY + (FIELD_OPACITY - SLICE_MIN_OPACITY) * support * clearance
    alpha = alpha.reshape(x_grid.shape)
    (xlo, xhi), (ylo, yhi) = limits[:2]
    for height, colors, opacity in zip(heights, rgb, alpha):
        corners = np.array([[xlo, ylo, height], [xhi, ylo, height],
                            [xhi, yhi, height], [xlo, yhi, height]])
        origin, right, top = np.asarray(proj3d.proj_transform(*corners[[0, 1, 3]].T, projection)[:2]).T
        # An orthographic slice is an affine image on the 3D axes.
        affine = Affine2D.from_values(*(right - origin), *(top - origin), *origin)
        image = AxesImage(ax, origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear",
                          transform=affine + ax.transData, zorder=1)
        image.set_data(np.dstack((colors, opacity)))
        ax.add_image(image)
        outline = np.vstack((corners, corners[0]))
        ax.plot(*outline.T, color=SLICE_EDGE_COLOR, linewidth=SLICE_EDGE_WIDTH, zorder=1.5)
        label_position = right + 0.36 * (top - origin)
        ax.annotate(rf"$\xi_3 = {height:.3f}$", label_position, xytext=(-4, -2),
                    textcoords="offset points", ha="right", va="top", annotation_clip=False,
                    color="0.42", fontsize=ENCODED_FONT_SIZE, zorder=6)


def rounded_outline(projected, radius):
    """Trace the disk offset of a planar convex hull, including points and segments."""
    if len(projected) >= 3 and np.linalg.matrix_rank(projected - projected[0]) == 2:
        corners = projected[ConvexHull(projected).vertices]
    else:
        coordinate = projected[:, np.argmax(np.ptp(projected, axis=0))]
        corners = projected[[coordinate.argmin(), coordinate.argmax()]]
        if np.array_equal(corners[0], corners[1]):
            circle = PlotPath.unit_circle()
            return PlotPath(corners[0] + radius * circle.vertices, circle.codes)

    edges = np.roll(corners, -1, axis=0) - corners
    angles = np.degrees(np.arctan2(-edges[:, 0], edges[:, 1]))
    vertices, codes = [], []
    for corner, start, end in zip(corners, np.roll(angles, 1), angles):
        arc = PlotPath.arc(start, start + (end - start) % 360)
        vertices.extend(corner + radius * arc.vertices)
        codes.extend([PlotPath.LINETO, *arc.codes[1:]])
    codes[0] = PlotPath.MOVETO
    return PlotPath([*vertices, vertices[0]], [*codes, PlotPath.CLOSEPOLY])


class SourceEnvelopeOutline(PathPatch):
    """Silhouette of a source-sample 3D convex hull offset by a sphere.

    Equal-scale orthographic projection commutes with the convex hull and
    maps the spherical offset to a disk, including for lower-rank hulls.
    """

    def __init__(self, points, color):
        super().__init__(PlotPath(np.empty((0, 2))), facecolor="none", edgecolor=color,
                         alpha=0.78, linewidth=0.8, zorder=3)
        self.points = points

    def do_3d_projection(self):
        projection = self.axes.get_proj()
        x, y, depth = proj3d.proj_transform(*self.points.T, projection)
        scale = np.linalg.norm(projection[0, :3]) / abs(projection[3, 3])
        outline = rounded_outline(np.column_stack((x, y)), SOURCE_ENVELOPE_RADIUS * scale)
        self.set_path(outline)
        return depth.min()


def visible_envelope_features(hull, view):
    """Trace visible face-to-rounding transitions near the outer contour."""
    normals = hull.equations[:, :3]
    facing = normals @ view
    segments = []
    for face in np.flatnonzero(facing > 0.5):
        # Trace only edges toward a back face. Coplanar triangulation edges
        # have matching normals and cannot satisfy this visibility condition.
        for opposite in np.flatnonzero(facing[hull.neighbors[face]] < 0):
            edge = np.delete(hull.simplices[face], opposite)
            segments.append(hull.points[edge] + SOURCE_ENVELOPE_RADIUS * normals[face])
    return segments


def draw_source_envelopes(ax, materials, points):
    """Show geometric extents of source-supported samples in each family."""
    projection = ax.get_proj()
    view = np.cross(projection[0, :3], projection[1, :3])
    view /= np.linalg.norm(view)
    families = np.asarray([m["family_id"] for m in materials])
    source = np.asarray([not m["reconstructed_properties"] for m in materials])
    for family, color in FAMILY_COLORS.items():
        members = np.unique(points[(families == family) & source], axis=0)
        if not len(members):
            continue
        ax.add_patch(SourceEnvelopeOutline(members, color))
        if np.linalg.matrix_rank(members - members[0]) == 3:
            segments = visible_envelope_features(ConvexHull(members), view)
            if segments:
                ax.add_collection3d(Line3DCollection(segments, colors=[to_rgba(color, 0.40)],
                                                      linewidths=0.5, zorder=2))


def draw_materials(ax, materials, points, *, guided_size=37, guided_width=1.0):
    families = np.asarray([m["family_id"] for m in materials])
    source_supported = np.asarray([not m["reconstructed_properties"] for m in materials])
    for family, color in FAMILY_COLORS.items():
        for source, (marker, _) in MARKERS.items():
            selected = (families == family) & (source_supported == source)
            if selected.any():
                ax.scatter(*points[selected].T, marker=marker, depthshade=False,
                           s=37 if source else guided_size,
                           facecolors=color if source else "none",
                           edgecolors="white" if source else color,
                           linewidths=0.65 if source else guided_width, zorder=5)


def draw_legend(fig, *, support=False):
    if support:
        families = [Patch(facecolor=color, edgecolor="none", label=FAMILIES[family])
                    for family, color in FAMILY_COLORS.items()]
    else:
        families = [Line2D([], [], color=color, marker="o", linestyle="none",
                           markersize=5.8, markeredgewidth=0, label=FAMILIES[family])
                    for family, color in FAMILY_COLORS.items()]
    marker_color = SUPPORT_BOUNDARY_STYLE["color"]
    handles = [Line2D([], [], color=marker_color, linestyle="none", marker=marker,
                      markerfacecolor=marker_color if source else "none", label=label)
               for source, (marker, label) in MARKERS.items()]
    if support:
        handles.extend([
            Patch(facecolor=to_rgba(marker_color, 0.08), edgecolor=to_rgba(marker_color, 0.43),
                  label="Support hull"),
            Line2D([], [], **SUPPORT_BOUNDARY_STYLE, label=r"$d=0$"),
        ])
    else:
        handles[1].set(markersize=5.4, markeredgewidth=0.75)
        handles.append(Patch(facecolor="#DCE5E9", edgecolor=SLICE_EDGE_COLOR,
                             linewidth=SLICE_EDGE_WIDTH,
                             label="Decoded family similarity"))
        envelope = Line2D([], [], color=marker_color, linewidth=0.8, alpha=0.78,
                          label="Source-supported envelope")
    style = dict(loc="upper center", fontsize=11.5, handlelength=1.15, handletextpad=0.5,
                 columnspacing=1.05, borderaxespad=0, borderpad=0)
    if support:
        fig.legend(handles=families, bbox_to_anchor=(0.5, 0.985), ncols=len(families),
                   **dict(style, fontsize=10.5, columnspacing=0.85))
        fig.legend(handles=handles, bbox_to_anchor=(0.5, 0.942), ncols=len(handles), **style)
        return

    bounds = fig.axes[0].get_position()
    center = bounds.x0 + bounds.width / 2
    style.update(fontsize=ENCODED_FONT_SIZE, handlelength=0.9, handletextpad=0.45, columnspacing=0.65)
    rows = ([families[0], families[1], families[4]], [families[2], families[3], envelope], handles)
    for row, height in zip(rows, (0.985, 0.945, 0.905)):
        fig.legend(handles=row, bbox_to_anchor=(center, height), ncols=len(row), **style)


def label_materials(ax, materials, points, labels=MATERIAL_LABELS):
    by_id = {m["model_id"]: (p, m["family_id"]) for m, p in zip(materials, points)}
    for material_id, label, offset in labels:
        point, family = by_id[material_id]
        x, y, _ = proj3d.proj_transform(*point, ax.get_proj())
        dark_color = tuple(0.58 * channel for channel in to_rgb(FAMILY_COLORS[family]))
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", va="center", zorder=6,
                    color=dark_color, fontsize=ENCODED_FONT_SIZE,
                    arrowprops=dict(arrowstyle="-", color="#63717B", linewidth=0.6,
                                    shrinkA=2, shrinkB=3.5))


def plot_encoded(materials, points, limits, decoder):
    fig, ax = make_axes(limits)
    ax.tick_params(labelsize=ENCODED_FONT_SIZE)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_fontsize(14)
    draw_family_field(ax, materials, points, limits, decoder)
    draw_source_envelopes(ax, materials, points)
    draw_materials(ax, materials, points, guided_size=29, guided_width=0.75)
    label_materials(ax, materials, points)
    draw_legend(fig)
    return fig


def plot_support(materials, points, limits):
    fig, ax = make_axes(limits, with_colorbar=True)
    hull = ConvexHull(points)
    draw_hull(ax, hull, SUPPORT_BOUNDARY_STYLE["color"], face_alpha=0.055, edge_alpha=0.30)

    x, y = np.meshgrid(*(np.linspace(*bounds, 161) for bounds in limits[:2]))
    z = np.full_like(x, SLICE_XI_3)
    distance = signed_distance(np.column_stack((x.ravel(), y.ravel(), z.ravel())), hull).reshape(x.shape)
    style = signed_distance_style(distance.min(), distance.max())
    surface = plt.cm.ScalarMappable(**style)
    cell_distance = (distance[:-1, :-1] + distance[:-1, 1:]
                     + distance[1:, :-1] + distance[1:, 1:]) / 4
    ax.plot_surface(x, y, z, facecolors=surface.to_rgba(cell_distance), rstride=1, cstride=1,
                    alpha=0.91, shade=False, antialiased=False, linewidth=0,
                    rasterized=True, zorder=2)
    ax.contour(x, y, distance, levels=[0], zdir="z", offset=SLICE_XI_3,
               colors=[SUPPORT_BOUNDARY_STYLE["color"]], linewidths=1.8, zorder=4)

    draw_materials(ax, materials, points)
    draw_legend(fig, support=True)
    color_axes = fig.add_axes((0.90, 0.24, 0.023, 0.46))
    colorbar = fig.colorbar(surface, cax=color_axes, ticks=MultipleLocator(0.5))
    colorbar.set_label(rf"Signed distance at $\xi_3={SLICE_XI_3:g}$")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encoded-only", action="store_true", help="Export only the encoded-space PDF")
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output = output_directory(args.output, "cvae/encoded_latent_space") / "figures"
    directory = ROOT / "artifacts/cvae"
    checkpoint = load_model(directory / "model.pt")
    materials, points = encode_catalog(directory, checkpoint)
    pad = 0.09 * np.ptp(points, axis=0)
    limits = np.column_stack((points.min(axis=0) - pad, points.max(axis=0) + pad))
    outputs = [(plot_encoded(materials, points, limits, checkpoint[:3]), "encoded_latent_space.pdf")]
    if not args.encoded_only:
        outputs.append((plot_support(materials, points, limits), "latent_space_sdf.pdf"))
    for fig, filename in outputs:
        (path,) = save_figure(fig, args.output / filename)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
