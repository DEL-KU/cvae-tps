"""Compare the spline refinement and grayness studies with the paper results."""

import json

from studies.comparison import Metric
from .grayness import LIMITS
from .run import REFINEMENT_CONTROLS

REQUIRED_CASES = {f"refinement/{n} controls" for n in REFINEMENT_CONTROLS} | {
    f"grayness/{limit:g}" for limit in LIMITS
}


# Compare mass, thickness and rear temperature on the refined grid.
def response(row):
    return {
        "mass": Metric(row["mass_kg_m2"], "kg/m²", 1e-5),
        "thickness": Metric(row["thickness_mm"], "mm", 1e-3),
        "rear_peak": Metric(row["rear_peak_K"], "K", 1e-3),
        "thermal_feasibility": Metric(row["thermal_feasible"]),
    }


# Read spline refinement and grayness results from a run or the reference files.
def measurements(directory):
    data = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    result = {}
    for item in data.get("parameterization_refinement", []):
        key = f'refinement/{item["control_count"]} controls'
        morphology = item["best"]["profile"]["morphology"]
        refined = item["best"]["refined"]
        result[key] = dict(response(refined),
                           optimized_mass=Metric(item["best"]["optimization"]["mass_kg_m2"], "kg/m²", 1e-5),
                           fraction=Metric(100*morphology["near_pure_fraction"], "%", .005),
                           knots=Metric(item["knots"], "x/L", 1e-12),
                           order=Metric(morphology["sequence"]),
                           interfaces=Metric([row["x_over_L"] * refined["thickness_mm"]
                                              for row in morphology["transitions"]], "mm", 1e-3),
                           feasible=Metric(refined["feasible"]))
    path = directory / "grayness" / "results.json"
    if not path.is_file():
        path = directory / "grayness.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
        for row in report["stages"]:
            refined = row["refined"]
            result[f"grayness/{row['limit']:g}"] = {
                "order": Metric(row["materials"]),
                "interfaces": Metric(row["interfaces_mm"], "mm", 1e-3),
                "widths": Metric(row["widths_10_90_mm"], "mm", 1e-3),
                "fraction": Metric(row["discreteness_percent"], "%", .005),
                "mass": Metric(refined["mass_kg_m2"], "kg/m²", 1e-5),
                "rear_peak": Metric(refined["rear_peak_K"], "K", 1e-3),
                "feasible": Metric(refined["feasible"]),
            }
    return result
