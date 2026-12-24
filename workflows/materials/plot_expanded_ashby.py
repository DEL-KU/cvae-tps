"""Plot the final 35-material catalog as two 3D Ashby charts."""

import argparse
import os
from cvae_tps.paths import ROOT

from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory


import jax
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.artist import Artist
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PlotPath
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject, RectangleObject
from scipy.spatial import ConvexHull, Delaunay, QhullError

from workflows.materials.plot_ashby_temperature import LABELS, set_log_coordinates, source_markers
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.material_models.table_curves import evaluate_curve
from cvae_tps.plotting import ASHBY_STYLE, plt, save_figure, style_3d_axes

from cvae_tps.material_models.catalog import evaluate_material, load_catalog

KEYS = {"rho": "rho_kg_m3", "k": "k_W_mK", "cp": "cp_J_kgK"}
PROJECTIONS = (("expanded_ashby_rho_k_T", "rho", "k"), ("expanded_ashby_k_cp_T", "k", "cp"))
COMBINED_NAME = "expanded_ashby_combined"
FIGURE_SIZE = (8.6, 6.6)
FAMILY_COLORS = ASHBY_STYLE["family_colors"]
REFERENCE_T = ASHBY_STYLE["reference_temperature"]
OCCUPANCY_STEP_K = 5
ENVELOPE_STEP_K = 15
GUIDED_DASHES = (0, (3.4, 2.1))


def projection_source_supported(material, properties):
    return not set(properties).intersection(material["reconstructed_properties"])


class CatalogMaterial:
    """Evaluate frozen source laws or frozen reconstructed laws, without refits."""

    def __init__(self, record, sources):
        self.record = record
        self.bounds = tuple(record["temperature_range_K"])
        self.source = (sources[record["model_id"]]
                       if record["population"] == "original" else None)

    def values(self, temperature):
        temperature = np.asarray(temperature, dtype=float)
        lo, hi = self.bounds
        if not np.isfinite(temperature).all() or np.any((temperature < lo) | (temperature > hi)):
            raise ValueError("No extrapolation outside the final catalog interval")
        if self.source is not None:
            evaluated = evaluate_material(self.source, temperature)
            values = {prop: evaluated[key] for prop, key in KEYS.items()}
        else:
            values = {prop: np.asarray(evaluate_curve(self.record["properties"][prop], temperature))
                      for prop in KEYS}
        if any(not np.isfinite(v).all() or np.any(v <= 0) for v in values.values()):
            raise ValueError(f"Invalid logarithmic property: {self.record['model_id']}")
        # Match the original Ashby display units, without changing catalog data.
        return {**values, "cp": values["cp"] * 1e-3}

    def knots(self):
        if self.source is not None:
            return np.unique(np.r_[self.source.conductivity.knots, self.source.enthalpy.knots])
        return np.unique(np.concatenate([
            np.asarray(self.record["properties"][p].get("temperature_K", [])) for p in ("k", "cp")]))

    def observation_temperatures(self, properties):
        """Use displayed source tables or target anchors, excluding the 300 K marker."""
        if self.source is not None:
            temperatures, _, _ = source_markers(self.source, *(KEYS[p] for p in properties))
        else:
            temperatures = []
            source_supported = projection_source_supported(self.record, properties)
            for prop in properties:
                evidence = self.record["property_provenance"][prop]
                if source_supported and evidence["method"] == "source_interpolation":
                    source_table = evidence["source"]["record"]["temperature_C"]
                    temperatures.extend(np.asarray(source_table, dtype=float) + 273.15)
                elif evidence["method"] == "family_guided_reconstruction":
                    temperatures.append(evidence["target_anchor"]["record"]["T"])
            temperatures = np.unique(temperatures)
        lo, hi = self.bounds
        temperatures = temperatures[(lo <= temperatures) & (temperatures <= hi)
                                    & (np.abs(temperatures - REFERENCE_T) > 1e-8)]
        if len(temperatures) > 1:
            temperatures = temperatures[np.r_[True, np.diff(temperatures) > 1e-8]]
        return temperatures


def load_materials(path):
    catalog = json.loads(path.read_text(encoding="utf-8"))
    source_paths = dict(database="data/properties_thermal_nonablative.json",
                        manifest="data/material_model_manifest.json",
                        library="artifacts/materials/donor_library.json",
                        settings="configs/cvae_studies.json",
                        references="data/material_reference_properties.json")
    for name, relative in source_paths.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != catalog["input_sha256"][name]:
            raise ValueError(f"Frozen catalog source hash mismatch: {name}")
    sources = load_catalog()
    materials = [CatalogMaterial(m, sources) for m in catalog["materials"]]
    if len(materials) != 35 or len({m.record["model_id"] for m in materials}) != 35:
        raise ValueError("Expected the final 35 unique material identities")
    for material in materials:
        samples = material.record["samples"]
        if not np.asarray(samples["valid_mask"]).all():
            raise ValueError("Missing samples require explicit disconnected support handling")
        evaluated = material.values(samples["temperature_K"])
        for prop, key in KEYS.items():
            expected = np.asarray(samples[key]) * (1e-3 if prop == "cp" else 1)
            np.testing.assert_allclose(evaluated[prop], expected, rtol=1e-10, atol=1e-12)
    return materials


def section_hull(points):
    """No envelope for fewer than three distinct, non-collinear materials."""
    points = np.unique(points, axis=0)
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(axis=0), tol=1e-10) < 2:
        return None
    try:
        return points[ConvexHull(points).vertices]
    except QhullError:
        return None


def log_points(material, temperatures, x, y):
    values = material.values(temperatures)
    return np.log10(np.column_stack((values[x], values[y])))


def family_sections(members, temperatures, x, y):
    """Find a hull at each temperature using just the members supported there."""
    points = np.full((len(temperatures), len(members), 2), np.nan)
    for index, member in enumerate(members):
        lo, hi = member.bounds
        supported = (lo <= temperatures) & (temperatures <= hi)
        if supported.any():
            points[supported, index] = log_points(member, temperatures[supported], x, y)
    return [section_hull(row[np.isfinite(row[:, 0])]) for row in points]


def family_envelope(members, x, y):
    """Loft neighboring hulls without bridging changes in material support."""
    boundaries = sorted({t for member in members for t in member.bounds})
    faces, audit = [], []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        active = [m for m in members if m.bounds[0] <= lo and hi <= m.bounds[1]]
        slab_count = 0
        if len(active) >= 3:
            count = int(np.ceil((hi - lo) / ENVELOPE_STEP_K)) + 1
            temperatures = np.linspace(lo, hi, count)
            sections = family_sections(active, temperatures, x, y)
            for t0, t1, bottom, top in zip(
                temperatures[:-1], temperatures[1:], sections[:-1], sections[1:]
            ):
                if bottom is None or top is None:
                    continue
                # Scale the local temperature increment for the convex hull calculation.
                vertices = np.vstack((np.column_stack((bottom, np.zeros(len(bottom)))),
                                      np.column_stack((top, np.ones(len(top))))))
                try:
                    sides = ConvexHull(vertices).simplices
                except QhullError:
                    continue
                sides = sides[np.ptp(vertices[sides, 2], axis=1) > 0]
                vertices[:, 2] = np.where(vertices[:, 2] == 0, t0, t1)
                faces.extend(vertices[sides])
                slab_count += 1
        audit.append(dict(interval_K=[lo, hi], members=len(active), valid_slabs=slab_count))
    return np.asarray(faces), audit


def closed_path(points):
    return PlotPath(np.vstack((points, points[0])), closed=True)


def reference_occupancy(hull, sections):
    """Count slice membership at vertices of a mesh confined to the 300 K hull."""
    lower, upper = hull.min(axis=0), hull.max(axis=0)
    coordinates = np.linspace(lower, upper, 82)[1:-1]
    grid = np.stack(np.meshgrid(*coordinates.T), axis=-1).reshape(-1, 2)
    inside = closed_path(hull).contains_points(grid)
    boundary = np.concatenate([
        np.linspace(a, b, 82, endpoint=False)
        for a, b in zip(hull, np.roll(hull, -1, axis=0))
    ])
    points = np.unique(np.vstack((grid[inside], boundary)), axis=0)
    triangles = Delaunay((points - lower) / (upper - lower)).simplices

    occupancy = np.zeros(len(points), dtype=int)
    for section in sections:
        if section is not None:
            occupancy += closed_path(section).contains_points(points, radius=1e-10)
    low, high = int(occupancy.min()), int(occupancy.max())
    normalized = (occupancy - low) / (high - low) if high > low else np.ones(len(points))
    return points, triangles, 0.1 + 0.9 * normalized, (low, high)


def project(ax, points):
    projected = proj3d.proj_transform(*points.reshape(-1, 3).T, ax.get_proj())
    return np.stack(projected, axis=-1).reshape(points.shape)


class ReferenceFill(Artist):
    """Draw the projected 3D mesh with interpolated alpha in the vector backend."""

    def __init__(self, points, triangles, alpha, color):
        super().__init__()
        self.vertices = np.column_stack((points, np.full(len(points), REFERENCE_T)))
        self.triangles = triangles
        self.colors = np.column_stack((np.tile(to_rgb(color), (len(points), 1)), alpha))
        self.set_zorder(3)

    def draw(self, renderer):
        if self.get_visible():
            vertices = project(self.axes, self.vertices)[self.triangles, :2]
            gc = renderer.new_gc()
            renderer.draw_gouraud_triangles(gc, vertices, self.colors[self.triangles],
                                           self.axes.transData.frozen())
            gc.restore()


class FamilyEnvelope(PathPatch):
    """Fill the projected sides once so translucent triangles leave no seams."""

    def __init__(self, faces, color):
        super().__init__(PlotPath(np.empty((0, 2))), facecolor=color, edgecolor="none",
                         alpha=ASHBY_STYLE["envelope_alpha"], zorder=1)
        self.faces = faces

    def do_3d_projection(self):
        projected = project(self.axes, self.faces)
        vertices = projected[..., :2].copy()
        a, b, c = np.moveaxis(vertices, 1, 0)
        ab, ac = b - a, c - a
        clockwise = ab[:, 0] * ac[:, 1] < ab[:, 1] * ac[:, 0]
        vertices[clockwise] = vertices[clockwise, ::-1]
        self.set_path(PlotPath.make_compound_path_from_polys(vertices))
        return projected[..., 2].min()


def draw_family(ax, members, x, y, temperatures, color):
    faces, audit = family_envelope(members, x, y)
    if len(faces):
        ax.add_patch(FamilyEnvelope(faces, color))
    sections = family_sections(members, temperatures, x, y)
    reference_index = np.searchsorted(temperatures, REFERENCE_T)
    hull = sections[reference_index]
    occupancy_range = None
    if hull is not None:
        points, triangles, alpha, occupancy_range = reference_occupancy(hull, sections)
        ax.add_artist(ReferenceFill(points, triangles, alpha, color))
        closed = np.vstack((hull, hull[0]))
        ax.plot(*closed.T, zs=REFERENCE_T, color=color,
                linewidth=ASHBY_STYLE["reference_linewidth"], zorder=4)
    return audit, occupancy_range


def draw_trajectories(ax, materials, sampled, x, y):
    for material, (temperatures, values) in zip(materials, sampled):
        color = FAMILY_COLORS[material.record["family_id"]]
        source = projection_source_supported(material.record, (x, y))
        ax.plot(np.log10(values[x]), np.log10(values[y]), temperatures, color=color,
                linewidth=ASHBY_STYLE["source_linewidth" if source else "augmented_linewidth"],
                linestyle="-" if source else GUIDED_DASHES, alpha=0.66 if source else 1.0,
                zorder=2)
        observations = material.observation_temperatures((x, y))
        if len(observations):
            points = log_points(material, observations, x, y)
            ax.plot(*points.T, observations, linestyle="none", marker="o" if source else "D",
                    markersize=1.85 if source else 2.55,
                    markerfacecolor=color if source else "white", markeredgecolor=color,
                    markeredgewidth=0 if source else 0.55, alpha=0.58 if source else 0.8,
                    zorder=2.3)
        if material.bounds[0] <= REFERENCE_T <= material.bounds[1]:
            point = log_points(material, np.array([REFERENCE_T]), x, y)[0]
            ax.plot(*point, REFERENCE_T, linestyle="none", marker="o" if source else "D",
                    markersize=3.8 if source else 4.4, markerfacecolor=color if source else "white",
                    markeredgecolor="white" if source else color, markeredgewidth=0.45 if source else 0.85,
                    zorder=5)


def format_axes(ax, x, y, limits):
    style_3d_axes(ax)
    ax.view_init(elev=ASHBY_STYLE["elevation"], azim=ASHBY_STYLE["azimuth"])
    ax.set_box_aspect((1.35, 1.20, 0.92), zoom=1.13)
    ax.tick_params(labelsize=11.5, pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.labelpad = 8
        axis.set_pane_color(matplotlib.colors.to_rgba(ASHBY_STYLE["pane_color"]))
        axis.pane.set_edgecolor("#E5E9EC")
        axis.line.set_color("#B1BCC4")
        axis.line.set_linewidth(0.6)
        axis._axinfo["grid"].update(color=ASHBY_STYLE["grid_color"],
                                   linewidth=ASHBY_STYLE["grid_linewidth"])
    for axis, prop in (("x", x), ("y", y)):
        set_log_coordinates(ax, axis, limits[prop])
        getattr(ax, f"set_{axis}label")(LABELS[KEYS[prop]])
        if prop == "rho":
            ticks = np.arange(np.ceil(ax.get_xlim()[0]), np.floor(ax.get_xlim()[1]) + 1)
            ax.set_xticks(ticks, [rf"$10^{{{int(t)}}}$" for t in ticks])
    ax.set_zlim(0, limits["T"])
    ax.set_zticks(np.arange(0, limits["T"] + 1, 500))
    ax.set_zlabel(r"$T\;[\mathrm{K}]$")
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("left")


def draw_reference_plane(ax, *, label=True):
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    plane = [(xlo, ylo, REFERENCE_T), (xhi, ylo, REFERENCE_T),
             (xhi, yhi, REFERENCE_T), (xlo, yhi, REFERENCE_T)]
    ax.add_collection3d(Poly3DCollection([plane], facecolors="#64798712",
                                        edgecolors="#AAB7C1", linewidths=0.55,
                                        clip_on=False, zorder=0.5))
    if label:
        ax.text(xlo + 0.18 * (xhi - xlo), ylo - 0.025 * (yhi - ylo), REFERENCE_T,
                r"$T=300\,\mathrm{K}$", ha="center", va="top",
                fontsize=10.5, color="#50616D", zorder=6)


def label_material(ax, material, x, y, temperature, label, offset, *, fontsize=9.3):
    point = np.r_[log_points(material, [temperature], x, y)[0], temperature]
    color = FAMILY_COLORS[material.record["family_id"]]
    ax.annotate(label, project(ax, point)[:2], xytext=offset, textcoords="offset points",
                ha="left" if offset[0] > 0 else "right", va="center",
                fontsize=fontsize, color=color,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.8),
                arrowprops=dict(arrowstyle="-", color=color, linewidth=0.5,
                                shrinkA=2, shrinkB=2), zorder=7)


def draw_material_labels(ax, materials, x, y):
    by_id = {material.record["model_id"]: material for material in materials}
    labels = (
        ("myers2000_li900", 680, "LI-900", (-35, -7), (-37, -12)),
        ("myers2000_nomex_rtv", 820, "RTV-coated Nomex", (-45, 24), (-38, 18)),
        ("myers2000_in617", 1050, "Inconel 617", (29, 13), (-33, 15)),
        ("hay2022_refractory_004", 1420, "Graphite", (25, 14), (15, 26)),
    )
    for model_id, temperature, label, rho_offset, cp_offset in labels:
        label_material(ax, by_id[model_id], x, y, temperature, label,
                       rho_offset if x == "rho" else cp_offset)


def panel_position(bounds, panel):
    """Place an axes inside a horizontal panel while keeping its height."""
    x, y, width, height = bounds
    left, span = panel
    return left + x * span, y, width * span, height


def draw_polymer_inset(fig, materials, sampled, x, y, temperatures, panel):
    selected = [(material, sample) for material, sample in zip(materials, sampled)
                if material.record["family_id"] == "F3"]
    members, samples = zip(*selected)
    position = panel_position((0.045, 0.595, 0.27, 0.255), panel)
    ax = fig.add_axes(position, projection="3d", computed_zorder=False)
    ax.set_zorder(8)
    ranges = {"rho": (1200, 1450), "k": (0.19, 0.46), "cp": (0.85, 2.05), "T": 550}
    format_axes(ax, x, y, ranges)
    ax.set_box_aspect((1.35, 1.20, 0.92), zoom=0.98)
    ax.tick_params(labelsize=7.5, pad=0)
    ticks = {"rho": (1200, 1300, 1400), "k": (0.2, 0.3, 0.4), "cp": (0.9, 1.3, 1.8)}
    for axis, prop in (("x", x), ("y", y)):
        axis_obj = getattr(ax, f"{axis}axis")
        axis_obj.set_ticks(np.log10(ticks[prop]), [rf"${v:g}$" for v in ticks[prop]])
        getattr(ax, f"set_{axis}lim")(*np.log10(ranges[prop]))
    ax.set_zlim(150, 550)
    ax.set_zticks([200, 300, 400, 500])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_size(7.7)
        axis.labelpad = 2
    ax.text2D(0.5, 0.98, "Polymers (zoom)", transform=ax.transAxes,
              fontsize=9.8, color="#333F47", ha="center", va="top")
    draw_reference_plane(ax, label=False)
    draw_family(ax, members, x, y, temperatures, FAMILY_COLORS["F3"])
    draw_trajectories(ax, members, samples, x, y)
    by_id = {material.record["model_id"]: material for material in members}
    label_material(ax, by_id["kurz2021_peek_plate"], x, y, 500, "PEEK",
                   (-13, 12) if x == "rho" else (7, 12), fontsize=7.8)


def draw_legend(fig, *, center=0.5):
    families = [Patch(facecolor=color, edgecolor="none", label=FAMILIES[family])
                for family, color in FAMILY_COLORS.items()]
    styles = [
        Line2D([], [], color="#404951", linewidth=ASHBY_STYLE["source_linewidth"],
               marker="o", markersize=4.2, label="Source-supported (filled)"),
        Line2D([], [], color="#404951", linewidth=ASHBY_STYLE["augmented_linewidth"],
               linestyle=GUIDED_DASHES, marker="D", markerfacecolor="white",
               markersize=4.7, label="Family-guided (open)"),
        Patch(facecolor="none", edgecolor="none", label="Darker fill = more occupied slices"),
    ]
    legend = dict(loc="upper center", fontsize=10.8, borderaxespad=0, handletextpad=0.45,
                  columnspacing=0.9, borderpad=0)
    fig.legend(handles=families, bbox_to_anchor=(center, 0.915), ncols=len(families),
               handlelength=0.85, **legend)
    fig.legend(handles=styles, bbox_to_anchor=(center, 0.878), ncols=len(styles),
               handlelength=1.85, **legend)


def draw_projection(fig, materials, sampled, x, y, limits, panel=(0.0, 1.0)):
    position = panel_position((0.015, -0.03, 0.90, 0.88), panel)
    ax = fig.add_axes(position, projection="3d", computed_zorder=False)
    format_axes(ax, x, y, limits)
    draw_reference_plane(ax)
    temperatures = np.unique(np.r_[np.arange(0, limits["T"] + 1, OCCUPANCY_STEP_K), REFERENCE_T])
    envelope_audit, occupancy_audit = {}, {}
    for family, color in FAMILY_COLORS.items():
        members = [m for m in materials if m.record["family_id"] == family]
        envelope_audit[family], occupancy_audit[family] = draw_family(
            ax, members, x, y, temperatures, color
        )
    draw_trajectories(ax, materials, sampled, x, y)
    draw_material_labels(ax, materials, x, y)
    draw_polymer_inset(fig, materials, sampled, x, y, temperatures, panel)

    provenance = [dict(model_id=m.record["model_id"], family=m.record["family_id"],
        temperature_range_K=m.bounds,
        property_status={p: "source_supported" if projection_source_supported(m.record, (p,))
                         else "family_guided" for p in (x, y)},
        observation_temperatures_K=m.observation_temperatures((x, y)).tolist(),
        reference_marker=("filled_circle" if projection_source_supported(m.record, (x, y)) else "open_diamond")
                         if m.bounds[0] <= REFERENCE_T <= m.bounds[1] else None)
        for m in materials]
    return dict(materials=provenance, envelopes=envelope_audit,
                occupancy_count_ranges=occupancy_audit,
                axis_limits_log10={x: list(ax.get_xlim()), y: list(ax.get_ylim())},
                temperature_limits_K=list(ax.get_zlim()))


def make_figure(materials, sampled, x, y, limits):
    fig = plt.figure(figsize=FIGURE_SIZE, layout="none")
    audit = draw_projection(fig, materials, sampled, x, y, limits)
    draw_legend(fig)
    return fig, audit


def make_combined_figure(materials, sampled, limits):
    panel_width, height = FIGURE_SIZE
    panel_offset = 7.7  # The single-panel layout already includes side margins.
    width = panel_width + panel_offset
    fig = plt.figure(figsize=(width, height), layout="none")
    for index, (_, x, y) in enumerate(PROJECTIONS):
        panel = (index * panel_offset / width, panel_width / width)
        draw_projection(fig, materials, sampled, x, y, limits, panel)
    # The inset and temperature label give the tight crop unequal side margins.
    draw_legend(fig, center=0.5 - 6 / (72 * width))
    return fig


def fix_pdf_shading_masks(path):
    """Keep the vector occupancy gradient independent of clipping and marker opacity."""
    writer = PdfWriter(clone_from=PdfReader(BytesIO(path.read_bytes())))
    for page in writer.pages:
        for state in page["/Resources"]["/ExtGState"].values():
            state = state.get_object()
            mask = state.get("/SMask")
            if mask is None:
                continue
            # The soft mask supplies the entire shading opacity.
            state[NameObject("/ca")] = NumberObject(1)
            group = mask["/G"]
            # Matplotlib writes a unit-square form around a shading in PDF points.
            # PDF readers clip the mask to the form, so the gradient would disappear.
            if group["/BBox"] == [0, 0, 1, 1]:
                group[NameObject("/BBox")] = RectangleObject(page.mediabox)
    with path.open("wb") as stream:
        writer.write(stream)


def export_figure(fig, stem, preview_width):
    (pdf,) = save_figure(fig, stem)
    plt.close(fig)
    fix_pdf_shading_masks(pdf)
    subprocess.run(["pdftoppm", "-png", "-scale-to", str(preview_width), "-singlefile",
                    str(pdf), str(stem)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=ROOT / "artifacts/cvae/catalog.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preview-dir", type=Path, help="PNG destination (defaults to the PDF directory)")
    parser.add_argument("--combined-only", action="store_true",
                        help="Export only the side-by-side figure")
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output_dir = output_directory(args.output_dir, "materials/expanded_ashby")
    output = args.output_dir
    args.output_dir = output / "figures"
    preview_dir = output_directory(args.preview_dir, "materials/expanded_ashby") if args.preview_dir else args.output_dir
    jax.config.update("jax_enable_x64", True)
    materials = load_materials(args.catalog)
    sampled = []
    for material in materials:
        temperatures = np.unique(np.r_[np.linspace(*material.bounds, 301),
                                       material.knots(), material.observation_temperatures(("k", "cp")),
                                       REFERENCE_T])
        lo, hi = material.bounds
        temperatures = temperatures[(lo <= temperatures) & (temperatures <= hi)]
        sampled.append((temperatures, material.values(temperatures)))
    limits = {p: np.concatenate([values[p] for _, values in sampled]) for p in KEYS}
    limits["T"] = 500 * np.ceil(max(m.bounds[1] for m in materials) / 500)
    report = dict(
        catalog=Path(os.path.relpath(args.catalog.resolve(), output)).as_posix(),
        catalog_sha256=hashlib.sha256(args.catalog.read_bytes()).hexdigest(),
        material_count=len(materials), families=dict(Counter(m.record["family_id"] for m in materials)),
        reference_temperature_K=REFERENCE_T, style=ASHBY_STYLE, occupancy_step_K=OCCUPANCY_STEP_K,
        occupancy_policy="Count 5 K slices containing each mesh vertex in the 300 K hull. "
                         "Scale from each family's minimum and maximum count, then interpolate alpha. "
                         "A constant count gives full opacity.",
        marker_policy="Large filled circles and open diamonds mark 300 K. "
                      "Small circles mark source table rows of displayed properties. "
                      "Small open diamonds mark documented family-guided anchors of displayed properties.",
        envelope_policy="Loft convex hulls between supported slices in log-property space. "
                        "Split at every support boundary and require three distinct non-collinear points.",
        density_policy="Fixed nominal density from the catalog.",
        display_units=dict(rho="kg/m3", k="W/(m K)", cp="kJ/(kg K)", T="K"),
        projections={},
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as directory:
        staging = Path(directory)
        names = []
        if not args.combined_only:
            for name, x, y in PROJECTIONS:
                fig, report["projections"][name] = make_figure(materials, sampled, x, y, limits)
                export_figure(fig, staging / name, preview_width=1800)
                names.append(name)
        fig = make_combined_figure(materials, sampled, limits)
        export_figure(fig, staging / COMBINED_NAME, preview_width=3400)
        names.append(COMBINED_NAME)
        for name in names:
            copyfile(staging / f"{name}.pdf", args.output_dir / f"{name}.pdf")
            copyfile(staging / f"{name}.png", preview_dir / f"{name}.png")
            print(f"Saved {name}.pdf and {name}.png", flush=True)
    report["figures"] = [Path(os.path.relpath(folder / f"{name}.{ext}", output)).as_posix()
                         for name in names for folder, ext in ((args.output_dir, "pdf"), (preview_dir, "png"))]
    if not args.combined_only:
        (output / "expanded_index.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
