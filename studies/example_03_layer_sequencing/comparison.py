"""Compare layer designs with the reference results."""

from itertools import accumulate
import json

from studies.comparison import Metric

REQUIRED_CASES = {"baseline"} | {f"N={n}/enumeration" for n in (1, 2, 3, 4)} | {
    f"N={n}/continuous/start={start}" for n in (2, 3, 4, 6, 8) for start in range(1, 6)
}


# Extract the interfaces, mass and peak temperature of a design.
def design(row):
    result = {}
    if not row:
        return result
    if "error" in row:
        result["evaluation"] = Metric("failed")
    elif "merged" in row:
        names, lengths = zip(*row["merged"])
        result.update(material_order=Metric(list(names)),
                      interfaces=Metric(list(accumulate(lengths))[:-1], "mm", 1e-3),
                      thickness=Metric(sum(lengths), "mm", 1e-3))
    for field, unit, tolerance in [
        ("insulation_mass", "kg/m²", 1e-5), ("tps_mass", "kg/m²", 1e-5),
        ("peak_K", "K", 1e-3), ("thermal_feasible", "", None), ("geometry_feasible", "", None),
    ]:
        if field in row:
            result[field] = Metric(row[field], unit, tolerance)
    return result


# Collect the baseline, discrete designs and CVAE runs.
def measurements(directory):
    data = json.loads((directory / "scalability.json").read_text(encoding="utf-8"))
    result = {"baseline": design(data.get("baseline_source_check"))}
    for n, section in data["discrete"].items():
        if "best" in section:
            result[f"N={n}/enumeration"] = dict(design(section["best"]),
                sequences=Metric(section["incremental"]["sequences"]),
                search_time=Metric(section["incremental"]["wall_s"], "s"))
    for n, section in data["continuous"].items():
        for start, run in section.get("runs", {}).items():
            endpoint = run["endpoint"]
            case = f"N={n}/continuous/start={start}"
            result[case] = dict(design(endpoint), search_time=Metric(run["wall_s"], "s"),
                                continuation_complete=Metric(run["completed_continuation"]),
                                termination=Metric(run["status"]))
            for grid in ("source", "source_merged", "source_merged_matched_element_count"):
                if values := design(endpoint.get(grid)):
                    result[f"{case}/{grid}"] = values
        if "best_source_verified" in section:
            winner = section["best_source_verified"]
            result[f"N={n}/continuous/selection"] = {"start": Metric(winner)}
            if winner is not None and n in data["discrete"]:
                sized = data["discrete"][n]["best"]["insulation_mass"]
                optimized = section["runs"][str(winner)]["endpoint"]["source"]["insulation_mass"]
                result[f"N={n}/continuous/discrete_gap"] = {
                    "insulation_mass_gap": Metric(100 * (optimized / sized - 1), "%", 3e-4),
                }
    return {case: values for case, values in result.items() if values}
