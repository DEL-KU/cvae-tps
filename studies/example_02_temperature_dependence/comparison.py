"""Compare the selected source-reevaluated design for each loading/model pair."""

import json

from studies.comparison import Metric, indexed

PROFILES = ("A", "B", "C")
MODELS = ("constant", "dependent")
REQUIRED_CASES = {f"{profile}/{model}" for profile in PROFILES for model in MODELS} | {
    f"coarse/{profile}_{model}_300_A{i}" for profile in PROFILES for model in MODELS for i in range(1, 4)
}


def measurements(directory):
    rows = json.loads((directory / "selected.json").read_text(encoding="utf-8"))
    cases = indexed(rows, lambda row: f'{row["profile"]}/{row["model"]}')
    result = {}
    for key, row in cases.items():
        source = row["source"]
        result[key] = {
            "selected_start_and_method": Metric(row["key"]),
            "catalog_materials": Metric(source["material_ids"]),
            "source_thickness": Metric(source["thickness_mm"], "mm", 1e-4),
            "optimized_mass": Metric(row["mass_kg_m2"], "kg/m²", 1e-5),
            "source_mass": Metric(source["mass_kg_m2"], "kg/m²", 1e-5),
            "source_rear_peak": Metric(source["peak_rear_K"], "K", 1e-3),
            "source_violation": Metric(source["actual_violation_K"], "K", 1e-3),
            "source_thermal_feasibility": Metric(source["actual_thermal_feasible"]),
        }
    coarse = json.loads((directory / "coarse_starts.json").read_text(encoding="utf-8"))
    for key, row in coarse.items():
        result[f"coarse/{key}"] = {"termination_success": Metric(row["success"])}
    return result
