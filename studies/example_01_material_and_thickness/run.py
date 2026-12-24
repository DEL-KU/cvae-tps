"""Run the material and thickness optimization study.

Run from the repository root with `python -m studies.example_01_material_and_thickness.run`.
Use --output to run again in a fresh directory.
"""

import argparse
from cvae_tps.paths import ROOT

from contextlib import ExitStack
import csv
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from cvae_tps.optimization.multistart import (
    ScreenedStart, describe, forward, latent_diameters, reported_iteration, sample_starts, select_starts,
)
from cvae_tps.optimization.tps_design import (
    MATERIAL_ONLY, ROOT, SIMULTANEOUS, THICKNESS_ONLY, evaluator_factory, optimize,
)
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, MMAResult, _stationarity
from cvae_tps.optimization.tps_optimization import RejectedDesign


STRATEGIES = {THICKNESS_ONLY: "Size only", MATERIAL_ONLY: "Material only", SIMULTANEOUS: "Simultaneous"}
SEED, MAX_ITERATIONS, MAX_SOLVES = 42, 40, 50
# Catalog identification only. Keep the optimized weights for thermal evaluation.
VERTEX_WEIGHT_TOL = 1e-8
TOLERANCE = FEASIBILITY_TOLERANCE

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


def design_data(evaluator, x):
    design = evaluator.variables.design(x)
    return dict(thickness_mm=(np.asarray(design.thickness) * 1000.).tolist(),
                weights=[np.asarray(w).tolist() for w in evaluator.variables.weights(x)],
                latent_coordinates=np.asarray(design.latent).tolist())


def summarize(evaluator, x, evaluation, groups, labels):
    row = describe(evaluator, x, evaluation, TOLERANCE)
    ids = []
    for group, weights in zip(groups, row["weights"]):
        index = np.argmax(weights)
        vertex = np.arange(len(weights)) == index
        ids.append(group[index] if np.max(np.abs(weights - vertex)) <= VERTEX_WEIGHT_TOL else None)
    row.update(material_ids_by_layer=[list(group) for group in groups], selected_material_ids=ids,
               selected_materials=[labels[key] if key else "Fractional" for key in ids],
               normalized_mass=row["final_mass_kg_m2"] / evaluator.mass_scale,
               final_time_s=evaluator.times[-1], allowable_rear_K=evaluator.allowable_K,
               physical_feasible=False)
    if evaluation is not None:
        rear = evaluation.history.temperature[:, -1]
        peak = np.argmax(rear)
        row.update(peak_rear_time_s=evaluator.times[peak], end_rear_K=rear[-1],
                   physical_feasible=bool(row["geometric_feasible"] and rear[peak] <= evaluator.allowable_K
                                          and np.all(evaluation.values[2:] <= TOLERANCE)))
    return row


def screen(results, evaluator, groups, baseline, labels):
    started = perf_counter()
    variables = evaluator.variables
    n = len(groups)
    samples = list(sample_starts(variables, groups, baseline, np.ones(n), SEED, vary_thickness=True))
    results.done("Initial design generation", started)
    starts = []
    for i, (kind, x) in enumerate(samples, 1):
        started = perf_counter()
        evaluator.reset_evaluations()
        evaluation, reason = forward(evaluator, x)
        row = summarize(evaluator, x, evaluation, groups, labels)
        row.update(phase="screening", start_id=f"A{i}", sampling=kind,
                   initial_mass_kg_m2=row["final_mass_kg_m2"], termination_reason=reason)
        starts.append(ScreenedStart(x, evaluation, row))
        results.done("Initial thermal screening", started, key={"start_id": row["start_id"]},
                     evaluator=evaluator, status=reason, compilation="included if triggered")
    started = perf_counter()
    spans = (variables.upper[:n] - variables.lower[:n]) * variables.baseline_m * 1000.
    selected = select_starts(starts, latent_diameters(variables.coordinates), spans)
    for start, reason in selected:
        start.row["selection"] = reason
    results.write("design_summary", [start.row for start in starts])
    results.done("Feasible start selection", started,
                 status=", ".join(start.row["start_id"] for start, _ in selected) or "No feasible starts")
    return [start for start, _ in selected]


def stationarity(evaluator, x, evaluation, mode, tolerance):
    if evaluation is None or evaluation.jacobian is None:
        return None
    variables = evaluator.variables
    n = len(variables.baseline_m)
    free = {THICKNESS_ONLY: slice(n), MATERIAL_ONLY: slice(n, None), SIMULTANEOUS: slice(None)}[mode]
    lower, upper = variables.lower[free], variables.upper[free]
    restricted = replace(evaluation, jacobian=evaluation.jacobian[:, free])
    return max(0., _stationarity(x[free], restricted, lower, upper, upper - lower, tolerance))


def run_optimization(results, evaluator, start, mode, options, groups, labels):
    started = perf_counter()
    key = dict(start_id=start.row["start_id"], strategy=STRATEGIES[mode])
    evaluator.reset_evaluations()
    try:
        result = optimize(evaluator, start.x, mode,
                          evaluation_limit_reached=lambda: evaluator.solves >= MAX_SOLVES, **options)
    except RejectedDesign as error:
        result = MMAResult(start.x, False, str(error), [], [])
    index = reported_iteration(result, TOLERANCE)
    history = []
    if result.iterates:
        history.append((0, 0., *result.iterates[0], "initial"))
    history.extend(result.trials)
    accepted, trace = 0, []
    for iteration, fraction, x, values, reason in history:
        entry = dict(**key, iteration=iteration, trial_fraction=fraction, **design_data(evaluator, x))
        if values is None:
            entry.update(status="rejected", termination_reason=reason)
        else:
            entry.update(status=reason, normalized_mass=values[0], areal_mass_kg_m2=values[0] * evaluator.mass_scale,
                         constraint_feasible=bool(np.all(values[1:] <= TOLERANCE)), reported=accepted == index)
            accepted += 1
        trace.append(entry)

    # MMA already evaluated each accepted iterate in this run.
    x = result.iterates[index][0] if index is not None else result.x
    evaluation = evaluator.evaluate(x) if result.iterates else None
    row = summarize(evaluator, x, evaluation, groups, labels)
    tolerance = options["step_tolerance"]
    residual = stationarity(evaluator, x, evaluation, mode, tolerance)
    terminal = result.iterates[-1][1] if result.iterates else None
    row.update(phase="optimization", **key, sampling=start.row["sampling"], selection=start.row["selection"],
               initial_mass_kg_m2=start.row["initial_mass_kg_m2"], converged=result.success,
               stationary=residual is not None and residual <= tolerance, stationarity_residual=residual,
               stationarity_tolerance=tolerance, termination_reason=result.message,
               reported_iteration=next((item["iteration"] for item in trace if item.get("reported")), None),
               terminal_mass_kg_m2=None if terminal is None else terminal[0] * evaluator.mass_scale,
               terminal_feasible=bool(terminal is not None and np.all(terminal[1:] <= TOLERANCE)))
    finished = perf_counter()
    results.write("optimization_history", trace)
    results.write("design_summary", [row])
    results.done("MMA optimization", started, key=key, evaluator=evaluator, iterations=result.nit,
                 status=result.message, compilation="included if triggered", seconds=finished - started)
    return x, row, trace


def verify_case(results, evaluator, x, base, groups, labels, phase, spatial, temporal, horizon, started):
    key = {k: base[k] for k in ("start_id", "strategy")}
    evaluator.reset_evaluations()
    evaluation, reason = forward(evaluator, x)
    row = summarize(evaluator, x, evaluation, groups, labels)
    row.update(phase=phase, **key, spatial_refinement=spatial, time_refinement=temporal,
               termination_reason=reason)
    if row["peak_rear_K"] is not None and base["peak_rear_K"] is not None:
        row["delta_peak_vs_base_K"] = row["peak_rear_K"] - base["peak_rear_K"]
    if evaluator.times[-1] > horizon:
        row["peak_captured"] = False
        if evaluation is not None:
            rear = evaluation.history.temperature[:, -1]
            inside = evaluator.times <= horizon
            row["late_peak_rear_K"] = float(rear[~inside].max())
            row["peak_captured"] = bool(row["peak_rear_time_s"] < horizon
                                        and row["late_peak_rear_K"] < row["peak_rear_K"] - 1e-6
                                        and rear[-1] < rear[inside][-1])
    finished = perf_counter()
    results.write("design_summary", [row])
    results.done(phase.replace("_", " ").capitalize(), started, key=key, evaluator=evaluator,
                 compilation="included if triggered", seconds=finished - started,
                 status=f"{reason}; physical feasibility {'pass' if row['physical_feasible'] else 'fail'}")
    return row


def verify(results, make_evaluator, completed, groups, labels, horizon):
    grids = (("spatial_refinement", 2, 1, None), ("temporal_refinement", 1, 2, None),
             ("combined_refinement", 2, 2, None), ("extended_duration", 2, 2, 2 * horizon))
    checks = {key: {} for key in completed}
    for phase, spatial, temporal, final_time in grids:
        started = perf_counter()
        evaluator = make_evaluator(spatial_refinement=spatial, time_refinement=temporal,
                                   final_time=final_time, verification=True)
        for key, (x, base, _) in completed.items():
            checks[key][phase] = verify_case(results, evaluator, x, base, groups, labels,
                                            phase, spatial, temporal, horizon, started)
            started = perf_counter()
    sources = {}
    for key, (x, base, _) in completed.items():
        started = perf_counter()
        ids = tuple(base["selected_material_ids"])
        if None not in ids:
            if ids not in sources:
                sources[ids] = make_evaluator(ids, source=True, spatial_refinement=2, time_refinement=2,
                                              final_time=2 * horizon, verification=True)
            evaluator = sources[ids]
            source_x = evaluator.variables.pack(x[:len(ids)], [[1.]] * len(ids))
            checks[key]["source_properties"] = verify_case(
                results, evaluator, source_x, base, [(key,) for key in ids], labels,
                "source_properties", 2, 2, horizon, started)
    for (start_id, mode), cases in checks.items():
        extended = cases["extended_duration"]
        source = cases.get("source_properties")
        refined = [cases[phase] for phase, *_ in grids]
        feasible = all(row["physical_feasible"] for row in refined)
        source_status, source_delta = "Fractional design", None
        if source is not None:
            source_status = "Pass" if source["physical_feasible"] and source["peak_captured"] else "Fail"
            if source["peak_rear_K"] is not None and extended["peak_rear_K"] is not None:
                source_delta = source["peak_rear_K"] - extended["peak_rear_K"]
        verified = feasible and extended["peak_captured"] and source_status != "Fail"
        completed[start_id, mode][1]["verified_physical_feasible"] = verified
        results.write("design_summary", [dict(phase="verification", start_id=start_id, strategy=STRATEGIES[mode],
            refinement_feasible=feasible, refinement_reserve_feasible=all(r["thermal_feasible"] for r in refined),
            peak_captured=extended["peak_captured"], source_status=source_status,
            source_peak_difference_K=source_delta,
            verified_physical_feasible=verified)])


def compare(results, starts, completed):
    rows = []
    for start in starts:
        key = start.row["start_id"]
        size, material, simultaneous = [completed[key, mode][1]["final_mass_kg_m2"] for mode in STRATEGIES]
        rows.append(dict(phase="comparison", start_id=key, initial_mass_kg_m2=start.row["initial_mass_kg_m2"],
                         size_only_kg_m2=size, material_only_kg_m2=material, simultaneous_kg_m2=simultaneous,
                         savings_over_size_pct=100 * (1 - simultaneous / size),
                         savings_over_material_pct=100 * (1 - simultaneous / material)))
    designs = [row for (_, mode), (_, row, _) in completed.items() if mode == SIMULTANEOUS]
    if designs:
        latent = np.array([row["latent_coordinates"] for row in designs])
        thickness = np.array([row["thickness_mm"] for row in designs])
        rows.append(dict(phase="simultaneous_variation", strategy=STRATEGIES[SIMULTANEOUS],
                         mass_range_kg_m2=np.ptp([row["final_mass_kg_m2"] for row in designs]),
                         thickness_range_mm=np.ptp(thickness, axis=0).tolist(),
                         latent_coordinate_range=np.ptp(latent, axis=0).tolist(),
                         max_pairwise_latent_distance=np.linalg.norm(
                             latent[:, None] - latent[None, :], axis=-1).max(axis=(0, 1)).tolist()))
    results.write("design_summary", rows)


def main(argv=None):
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Run the three strategies for the first selected start")
    parser.add_argument("--plots", action="store_true", help="Also export convergence and latent trajectories")
    args = parser.parse_args(argv)
    args.output = output_directory(args.output, "example_01_material_and_thickness")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use an empty output directory for a fresh run")

    with ExitStack() as stack:
        results = Results(args.output, stack)
        print("Wall-clock timings include JAX compilation when triggered. Compiled code can be reused.", flush=True)
        try:
            started = perf_counter()
            config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
            make_evaluator, groups, sites, _ = evaluator_factory(config)
            evaluator = make_evaluator()
            labels = {key: entry["label"] for role in config["roles"].values() for key, entry in role.items()}
            baseline = [layer["baseline_material"] for layer in config["layers"]]
            jax.effects_barrier()
            results.done("Model loading and RBF preparation", started, compilation="included if triggered")
            starts = screen(results, evaluator, groups, baseline, labels)
            if args.quick:
                starts = starts[:1]
            options = {k: v for k, v in config["optimizer"].items() if k != "enthalpy_order"}
            options["max_iterations"] = MAX_ITERATIONS
            completed = {}
            for start in starts:
                for mode in STRATEGIES:
                    completed[start.row["start_id"], mode] = run_optimization(
                        results, evaluator, start, mode, options, groups, labels)
            compare(results, starts, completed)
            verify(results, make_evaluator, completed, groups, labels, evaluator.times[-1])
            if completed and args.plots:
                started = perf_counter()
                from studies.example_01_material_and_thickness.plot import plot_results

                figures = args.output / "figures"
                figures.mkdir()
                plot_results(figures, starts, completed, ROOT / config["checkpoint_directory"],
                             groups, sites, STRATEGIES, MAX_ITERATIONS)
                results.done("Figure generation", started)
            results.done("Incremental numerical CSV export", results.started, seconds=results.csv_seconds)
        except Exception:
            results.done("Total execution time", results.started, status="interrupted by error")
            raise
        results.done("Total execution time", results.started)
    (args.output / "configuration.json").write_text(
        json.dumps(dict(config, reduced=args.quick), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
