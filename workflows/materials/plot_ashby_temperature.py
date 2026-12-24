"""Generalized Ashby charts: two log property axes and linear temperature z.

Family coverage is the union/intersection of included model intervals, never a
general family service limit. Uses the production catalog and real LaTeX fonts.
"""

import argparse
from matplotlib.backends.backend_pdf import PdfPages
import json
from cvae_tps.paths import ROOT

from pathlib import Path


from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.plotting import (
    FAMILY_COLORS as COLORS, FIGURE_SIZE_3D, REFERENCE_PLANE_STYLE,
    legend_above, plt, save_figure, source_observation_style, style_3d_axes,
    trajectory_style,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from cvae_tps.material_models.catalog import evaluate_material, load_catalog


LABELS = {
    "rho_kg_m3": r"$\rho\;[\mathrm{kg\,m^{-3}}]$",
    "k_W_mK": r"$k\;[\mathrm{W\,m^{-1}\,K^{-1}}]$",
    "cp_J_kgK": r"$c_p\;[\mathrm{kJ\,kg^{-1}\,K^{-1}}]$",
}
ROOM_TEMPERATURE_K = 298.15
PROPERTY_KEYS = {"rho_kg_m3": "rho", "k_W_mK": "k", "cp_J_kgK": "cp"}
SHORT_NAMES = {
    "myers2000_aetb12": "AETB-12 tile", "myers2000_aetb8": "AETB-8 tile",
    "myers2000_cerrachrome": "Cerrachrome, 6 lb/ft3", "myers2000_li900": "LI-900 silica tile",
    "myers2000_qfelt6_tabi": "Q-felt, 6 lb/ft3 (TABI model)", "myers2000_rcg": "RCG coating",
    "myers2000_saffil": "Saffil, 3.12 lb/ft3", "myers2000_tufi": "TUFI coating",
    "williams1992_li2200": "LI-2200 silica tile", "jardin2020_42crmo4": "42CrMo4 steel",
    "jardin2020_m4": "M4 steel (DED)", "myers2000_in617": "Inconel 617",
    "myers2000_ti64": "Ti-6Al-4V", "williams1992_al2024": "Aluminum 2024-T8XX",
    "williams1992_al2219": "Aluminum 2219-T8XX", "hanemann2025_pekk_a": "PEKK-A, printed quasi-amorphous",
    "kurz2021_peek_plate": "PEEK, NASA THERMIC plate", "myers2000_rtv": "RTV silicone adhesive",
    "myers2000_nomex_rtv": "RTV-coated Nomex felt",
    "stegelmann2018_ultem_1000": "ULTEM 1000",
    "stegelmann2018_ultem_9075": "ULTEM 9075",
    "stegelmann2018_ultem_crs_5001": "ULTEM CRS 5001",
    "ohlhorst1997_boeing_rohr_t300_hybrid": "C/C T-300/1k, Boeing/Rohr hybrid",
    "ohlhorst1997_larc7a": "C/C T-300/3k, LaRC 7A",
    "ohlhorst1997_larc7c": "C/C T-300/3k, LaRC 7C",
}


def family_coverage(catalog):
    result = {}
    for family in COLORS:
        members = [(key, model) for key, model in catalog.items()
                   if model.provenance["definition"]["family_id"] == family]
        intervals = sorted(model.bounds for _, model in members)
        merged = []
        for lo, hi in intervals:
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(hi, merged[-1][1])
            else:
                merged.append([lo, hi])
        common = [max(lo for lo, hi in intervals), min(hi for lo, hi in intervals)]
        result[family] = {"name": FAMILIES[family], "color": COLORS[family],
                          "model_ids": [key for key, _ in members], "count": len(members),
                          "union_K": merged, "common_K": common if common[0] <= common[1] else None,
                          "span_K": [intervals[0][0], max(hi for lo, hi in intervals)]}
    return result


def sample_models(catalog):
    samples = {}
    for model_id, material in catalog.items():
        lo, hi = material.bounds
        temperature = np.unique(np.r_[np.linspace(lo, hi, 301), material.conductivity.knots,
                                      material.enthalpy.knots])
        values = evaluate_material(material, temperature)
        values["cp_J_kgK"] = values["cp_J_kgK"] * 1e-3  # display kJ/(kg K)
        for key in LABELS:
            if np.any(values[key] <= 0) or not np.all(np.isfinite(values[key])):
                raise ValueError(f"Logarithmic plotting requires positive finite {key}: {model_id}")
        samples[model_id] = values
    return samples


def set_log_coordinates(ax, axis, values):
    # Explicit log10 coordinates avoid Matplotlib's 3D log-axis limitations.
    lower, upper = np.log10([min(values), max(values)])
    bounds = (np.floor(lower * 2) / 2 - 0.05, np.ceil(upper * 2) / 2 + 0.05)
    multipliers = [1, 3] if upper - lower < 2.7 else [1]
    ticks = [float(m) * 10.0 ** exponent
             for exponent in range(int(np.floor(bounds[0])), int(np.ceil(bounds[1])) + 1)
             for m in multipliers if bounds[0] <= np.log10(m) + exponent <= bounds[1]]
    getattr(ax, f"set_{axis}lim")(*bounds)
    getattr(ax, f"set_{axis}ticks")(np.log10(ticks))
    getattr(ax, f"set_{axis}ticklabels")([rf"${value:g}$" for value in ticks])


def chart_legend(ax):
    handles = [Line2D([], [], **trajectory_style(f, source_supported=True),
                      label=FAMILIES[f]) for f in COLORS]
    legend_above(ax, handles)


def audit_endpoints(catalog):
    """Check model ends against original source ranges, including unseen knots."""
    audit = {}
    for model_id, material in catalog.items():
        audit[model_id] = {}
        for prop in ("k", "cp"):
            definition = material.provenance["definition"]["property_definitions"][prop]
            record = definition["source_record"]
            rule = definition["representation"]
            if rule == "piecewise_linear":
                source_t = np.asarray(record["temperature_C"]) + 273.15
                if material.bounds[0] < source_t[0] or material.bounds[1] > source_t[-1]:
                    raise ValueError(f"Source extrapolation: {model_id}/{prop}")
                ends = []
                for temperature in material.bounds:
                    if temperature in source_t:
                        classification, bracket = "source table temperature", [temperature, temperature]
                    else:
                        i = np.searchsorted(source_t, temperature)
                        classification, bracket = "interpolated model limit", source_t[i-1:i+1].tolist()
                    ends.append({"temperature_K": temperature, "classification": classification,
                                 "source_bracket_K": bracket})
                audit[model_id][prop] = ends
            else:
                bounds = definition["source_temperature_range_K"]
                if bounds is not None and (material.bounds[0] < bounds[0] or material.bounds[1] > bounds[1]):
                    raise ValueError(f"Source extrapolation: {model_id}/{prop}")
                audit[model_id][prop] = {"representation": rule, "source_range_K": bounds}
    return audit


def coverage_figure(coverage, t_limits):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (family, record) in enumerate(coverage.items()):
        for lo, hi in record["union_K"]:
            ax.barh(i, hi - lo, left=lo, height=0.62, color=COLORS[family], alpha=0.22)
        if record["common_K"] is not None:
            lo, hi = record["common_K"]
            ax.barh(i, hi - lo, left=lo, height=0.24, color=COLORS[family], alpha=0.95)
    ax.set_xlim(*t_limits)
    ax.set_ylim(4.55, -0.55)
    ax.set_yticks(range(5), ["Ceramics and\nglasses", "Metals and alloys", "Polymers",
                           "Polymer-matrix\ncomposites", "Carbon and graphite"])
    ax.set_xticks(np.arange(t_limits[0], t_limits[1] + 1, 500))
    ax.set_xlabel(r"$T\;[\mathrm{K}]$", labelpad=3)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    legend_above(ax, [Patch(facecolor="#8a969f", alpha=0.22, label="At least one material"),
                      Patch(facecolor="#8a969f", alpha=0.95, label="All included materials")])
    return fig


def source_markers(material, x_key, y_key):
    """Return actual source table temperatures for the displayed properties.

    The other coordinate may be interpolated at that temperature. All displayed
    points use open circles; measured/evaluated origins remain in the metadata.
    Constants and equations supply no invented temperature observations.
    """
    lo, hi = material.bounds
    definitions = material.provenance["definition"]["property_definitions"]
    by_temperature = {}
    for key in (x_key, y_key):
        prop = PROPERTY_KEYS[key]
        definition = definitions[prop]
        if definition["representation"] != "piecewise_linear":
            continue
        record = definition["source_record"]
        for temperature in np.asarray(record["temperature_C"]) + 273.15:
            if lo <= temperature <= hi:
                by_temperature.setdefault(float(temperature), []).append(
                    {"property": prop, "origin": record.get("origin"),
                     "record": definition["record_reference"]})
    temperatures = np.array(sorted(by_temperature), dtype=float)
    measured = np.array([any(p["origin"] == "measured" for p in by_temperature[t])
                         for t in temperatures], dtype=bool)
    return temperatures, measured, by_temperature


def ashby_figure(catalog, samples, coverage, x_key, y_key, t_limits):
    fig = plt.figure(figsize=FIGURE_SIZE_3D)
    ax = style_3d_axes(fig.add_subplot(projection="3d", computed_zorder=False))
    set_log_coordinates(ax, "x", np.concatenate([v[x_key] for v in samples.values()]))
    set_log_coordinates(ax, "y", np.concatenate([v[y_key] for v in samples.values()]))
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    plane = Poly3DCollection([[(xlo, ylo, ROOM_TEMPERATURE_K), (xhi, ylo, ROOM_TEMPERATURE_K),
                              (xhi, yhi, ROOM_TEMPERATURE_K), (xlo, yhi, ROOM_TEMPERATURE_K)]],
                             **REFERENCE_PLANE_STYLE, zorder=0.5)
    ax.add_collection3d(plane)
    for model_id, material in catalog.items():
        values = samples[model_id]
        family = material.provenance["definition"]["family_id"]
        x, y, z = np.log10(values[x_key]), np.log10(values[y_key]), values["temperature_K"]
        # This production catalog contains source-supported models only.
        ax.plot(x, y, z, **trajectory_style(family, source_supported=True), zorder=2)
        data_t, _, _ = source_markers(material, x_key, y_key)
        if len(data_t):
            data = evaluate_material(material, data_t)
            data["cp_J_kgK"] = data["cp_J_kgK"] * 1e-3
            ax.scatter(np.log10(data[x_key]), np.log10(data[y_key]), data_t,
                       **source_observation_style(family), zorder=3)
    # Keep the two tick labels at the front corner from merging visually.
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("left")
    ax.set_zlim(*t_limits)
    # Replace the nearby 400 K tick to keep the exact room-temperature label legible.
    z_ticks = [0, ROOM_TEMPERATURE_K, 800, 1200, 1600, 2000]
    ax.set_zticks(z_ticks)
    ax.set_zticklabels([rf"${t:g}$" for t in z_ticks])
    ax.set_xlabel(LABELS[x_key])
    ax.set_ylabel(LABELS[y_key])
    ax.set_zlabel(r"$T\;[\mathrm{K}]$")
    # Additional outward padding shifts this long label clear of the z-axis.
    ax.zaxis.get_major_ticks()[z_ticks.index(ROOM_TEMPERATURE_K)].set_pad(3)
    chart_legend(ax)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output_dir = output_directory(args.output_dir, "materials/temperature")
    output = args.output_dir
    args.output_dir = output / "figures"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog(database_path=ROOT / "data/properties_thermal_nonablative.json")
    coverage = family_coverage(catalog)
    samples = sample_models(catalog)
    endpoint_audit = audit_endpoints(catalog)
    t_limits = (0, 400 * int(np.ceil(max(m.bounds[1] for m in catalog.values()) / 400)))
    charts = [
        ("density_conductivity_temperature", "rho_kg_m3", "k_W_mK"),
        ("density_heat_capacity_temperature", "rho_kg_m3", "cp_J_kgK"),
        ("conductivity_heat_capacity_temperature", "k_W_mK", "cp_J_kgK"),
    ]
    with PdfPages(args.output_dir / "ashby_temperature_atlas.pdf") as atlas:
        for stem, x, y in charts + [("family_temperature_coverage", None, None)]:
            fig = (ashby_figure(catalog, samples, coverage, x, y, t_limits)
                   if x else coverage_figure(coverage, t_limits))
            save_figure(fig, args.output_dir / stem)
            fig.savefig(args.output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
            atlas.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"Rendered {stem}", flush=True)
    report = {"families": coverage, "model_count": len(catalog),
              "nominal_canvas_width_inches": FIGURE_SIZE_3D[0],
              "crop": "Shared tight PDF export, including legends and all axis labels.",
              "endpoint_audit": endpoint_audit,
              "room_temperature_plane_K": ROOM_TEMPERATURE_K,
              "room_temperature_intersections": [key for key, m in catalog.items()
                                                   if m.bounds[0] <= ROOM_TEMPERATURE_K <= m.bounds[1]],
              "marker_policy": "All source table temperatures use open circles, without a legend entry. Measured/evaluated/calculated origin is preserved in provenance. The other coordinate may be interpolated. No invented points for equations or constants. Interpolated model limits need not carry a marker.",
              "axes": "Two log10-transformed property coordinates, labeled in physical units; linear temperature in K.",
              "heat_capacity_display_unit": "kJ/(kg K)",
              "coverage_scope": "Included complete database models only; not general family service ranges.",
              "family_union": "Temperatures supported by at least one included model; gaps preserved.",
              "family_common": "Intersection of all included model intervals in each family.",
              "font": "Actual LaTeX Computer Modern; PDF fonts embedded.",
              "models": [{"model_id": key, "material": m.name, "temperature_range_K": m.bounds,
                          "family": m.provenance["definition"]["family_id"],
                          "condition": m.provenance["definition"]["condition"],
                          "conductivity_direction": m.provenance["definition"].get("resolved_conductivity_direction"),
                          "conductivity_pressure_Pa": m.provenance["definition"].get("conductivity_pressure_Pa"),
                          "chart_source_markers": {stem: source_markers(m, x, y)[2] for stem, x, y in charts}}
                         for key, m in catalog.items()]}
    report["figures"] = [path.relative_to(output).as_posix() for path in sorted(args.output_dir.iterdir())]
    (output / "temperature_index.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
