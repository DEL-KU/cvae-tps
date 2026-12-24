"""Compare interface-seeded refinement and independently initialized projection."""

import json

from studies.comparison import Metric

REQUIRED_CASES = {f"refinement/{n} controls" for n in (6, 9, 15)} | {
    f"projection/{layout}/{stage}" for layout in ("Uniform", "Hot-face clustered (s^1.8)")
    for stage in ("beta=1", "beta=2", "beta=4", "beta=8", "beta=16", "beta=32", "source recovery")
}

def response(row):
    return {
        "mass": Metric(row["mass_kg_m2"], "kg/m²", 1e-5),
        "thickness": Metric(row["thickness_mm"], "mm", 1e-3),
        "rear_peak": Metric(row["rear_peak_K"], "K", 1e-3),
        "thermal_feasibility": Metric(row["thermal_feasible"]),
    }


def measurements(directory):
    data = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    result = {}
    for item in data.get("parameterization_refinement", []):
        key = f'refinement/{item["control_count"]} controls'
        morphology = item["best"]["profile"]["morphology"]
        refined = item["best"]["refined"]
        result[key] = dict(response(refined), seed=Metric("discrete interfaces"),
                           knots=Metric(item["knots"], "x/L", 1e-12),
                           order=Metric(morphology["sequence"]),
                           interfaces=Metric([row["x_over_L"] * refined["thickness_mm"]
                                              for row in morphology["transitions"]], "mm", 1e-3),
                           feasible=Metric(refined["feasible"]))
    for layout in data.get("independent_verification", {}).get("layouts", []):
        if "final_refined_sqp" in layout:
            result[f'independent/{layout["layout"]}'] = response(layout["final_refined_sqp"]["verification"])
    for layout in data.get("projection_continuation", {}).get("layouts", []):
        key = f'projection/{layout["layout"]}'
        for stage in layout["stages"]:
            profile = stage["dominant_profile"]
            result[f'{key}/beta={stage["beta"]}'] = dict(
                response(dict(stage, **{"rear_peak_K": stage["refined_grid"]["rear_peak_K"],
                                        "thermal_feasible": stage["refined_grid"]["thermal_feasible"]})),
                order=Metric(profile["materials"]),
                interfaces=Metric(profile["interface_locations_mm"], "mm", 1e-3))
        if row := layout.get("recovered_discrete"):
            values = {
                "order": Metric(row["materials"]),
                "interfaces": Metric(row["interface_locations_mm"], "mm", 1e-3),
                "mass": Metric(row.get("insulation_mass_kg_m2", row.get("mass_kg_m2")), "kg/m²", 1e-5),
                "geometry_feasibility": Metric(row.get("geometry_feasible", row.get("all_regions_meet_minimum"))),
            }
            checks = row.get("source_checks") or [row["benchmark_grid"], row["refined_grid"]]
            for check in checks:
                grid = f'{check["space_factor"]}x space {check["time_factor"]}x time'
                values[f"{grid} peak"] = Metric(check["rear_peak_K"], "K", 1e-3)
                values[f"{grid} feasible"] = Metric(check["thermal_feasible"])
            result[f"{key}/source recovery"] = values
    return result
