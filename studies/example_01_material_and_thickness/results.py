import csv
import json
from time import perf_counter


DESIGN_FIELDS = """
phase start_id strategy sampling selection initial_mass_kg_m2 final_mass_kg_m2 baseline_mass_kg_m2
normalized_mass thickness_mm weights latent_coordinates discreteness material_ids_by_layer
selected_material_ids selected_materials peak_rear_K peak_rear_time_s end_rear_K final_time_s
allowable_rear_K ks_reserve_K rear_KS_with_reserve constraints thermal_feasible geometric_feasible
physical_feasible reported_iteration terminal_mass_kg_m2 terminal_feasible converged stationary
stationarity_residual stationarity_tolerance termination_reason spatial_refinement time_refinement
delta_peak_vs_base_K late_peak_rear_K peak_captured refinement_feasible refinement_reserve_feasible
source_status source_peak_difference_K verified_physical_feasible size_only_kg_m2 material_only_kg_m2
simultaneous_kg_m2 savings_over_size_pct savings_over_material_pct mass_range_kg_m2 thickness_range_mm
latent_coordinate_range max_pairwise_latent_distance
""".split()
HISTORY_FIELDS = """
start_id strategy iteration status trial_fraction normalized_mass areal_mass_kg_m2
constraint_feasible reported termination_reason thickness_mm weights latent_coordinates
""".split()
TIMING_FIELDS = """
task start_id strategy elapsed_s elapsed_from_start_s mma_iterations forward_solves adjoint_evaluations
jax_compilation status
""".split()


class Results:
    """Flush each completed task to the requested CSV files."""

    def __init__(self, output, stack):
        self.started = perf_counter()
        self.csv_seconds = 0.
        self.outputs = {}
        for name, fields in (("design_summary", DESIGN_FIELDS), ("optimization_history", HISTORY_FIELDS),
                             ("timing_summary", TIMING_FIELDS)):
            stream = stack.enter_context((output / f"{name}.csv").open("x", newline="", encoding="utf-8"))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            stream.flush()
            self.outputs[name] = stream, writer

    def write(self, name, rows):
        started = perf_counter()
        stream, writer = self.outputs[name]
        writer.writerows({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v
                          for k, v in row.items()} for row in rows)
        stream.flush()
        if name != "timing_summary":
            self.csv_seconds += perf_counter() - started

    def done(self, task, started, *, key=None, evaluator=None, iterations=None, status="completed",
             compilation="none", seconds=None):
        now = perf_counter()
        elapsed = now - started if seconds is None else seconds
        total = now - self.started
        key = key or {}
        work = {}
        if evaluator is not None:
            work = dict(forward_solves=evaluator.solves, adjoint_evaluations=evaluator.adjoints)
        if iterations is not None:
            work["mma_iterations"] = iterations
        self.write("timing_summary", [dict(task=task, elapsed_s=elapsed, elapsed_from_start_s=total,
                                           jax_compilation=compilation, status=status, **key, **work)])
        label = " / ".join([task, *key.values()])
        counts = ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in work.items())
        details = f" | {counts}" if counts else ""
        print(f"{label} | {elapsed:.2f} s ({total:.2f} s total){details} | {status}", flush=True)
