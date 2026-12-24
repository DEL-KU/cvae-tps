"""Compare screening, optimization and verification for each design strategy."""

import csv
import json

from studies.comparison import Metric, indexed

REQUIRED_CASES = {f"screening/A{i}" for i in range(1, 6)} | {
    f"{phase}/A{i}/{strategy}"
    for phase in ("optimization", "combined_refinement", "extended_duration", "verification")
    for i in range(1, 4)
    for strategy in ("Size only", "Material only", "Simultaneous")
}


def measurements(directory):
    with (directory / "design_summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = indexed(csv.DictReader(stream), lambda row: "/".join(
            filter(None, (row["phase"], row["start_id"], row["strategy"]))))
    fields = {
        "initial_mass_kg_m2": ("kg/m²", 1e-5),
        "final_mass_kg_m2": ("kg/m²", 1e-5),
        "thickness_mm": ("mm", 1e-4),
        "peak_rear_K": ("K", 1e-3),
        "selected_material_ids": ("", None),
        "selection": ("", None),
        "physical_feasible": ("", None),
        "thermal_feasible": ("", None),
        "geometric_feasible": ("", None),
        "verified_physical_feasible": ("", None),
        "stationary": ("", None),
        "termination_reason": ("", None),
    }
    def metric(row, field, unit, tolerance):
        value = row[field]
        if tolerance is not None or field == "selected_material_ids":
            value = json.loads(value)
        return Metric(value, unit, tolerance)

    return {case: values for case, row in rows.items()
            if (values := {field: metric(row, field, unit, tolerance)
                           for field, (unit, tolerance) in fields.items() if row[field] != ""})}
