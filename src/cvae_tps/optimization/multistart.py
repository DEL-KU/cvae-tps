"""Run bounded material-only or simultaneous TPS optimization from sampled starts."""

import csv
from dataclasses import dataclass
from itertools import product
import json
from time import perf_counter

import numpy as np

from cvae_tps.optimization.tps_design import MATERIAL_ONLY, SIMULTANEOUS, optimize
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE
from cvae_tps.optimization.tps_optimization import Evaluation, RejectedDesign


FIELDS = (
    "phase", "start_id", "sampling", "selection", "material_ids_by_layer",
    "initial_mass_kg_m2", "final_mass_kg_m2", "baseline_mass_kg_m2", "thickness_mm",
    "weights", "latent_coordinates", "discreteness", "peak_rear_K", "ks_reserve_K", "rear_KS_with_reserve",
    "constraints", "thermal_feasible", "geometric_feasible", "stationary", "termination_reason",
    "last_rejected_trial", "mma_iterations", "forward_solves", "adjoint_evaluations", "elapsed_s",
    "spatial_refinement", "time_refinement",
)


@dataclass
class ScreenedStart:
    x: np.ndarray
    evaluation: Evaluation | None
    row: dict


def sample_starts(variables, groups, baseline_ids, thickness_ratios, seed, *,
                  vary_thickness=False, baseline_only=False):
    """Sample two other vertices and two independent products of uniform simplexes."""
    rng = np.random.default_rng(seed)
    baseline_ids = tuple(baseline_ids)
    def pack_catalog(ids):
        weights = [np.asarray(group) == key for group, key in zip(groups, ids)]
        return variables.pack(thickness_ratios, weights)

    yield "baseline_catalog", pack_catalog(baseline_ids)
    if baseline_only:
        return
    alternatives = [ids for ids in product(*groups) if ids != baseline_ids]
    starts = [("alternative_catalog", pack_catalog(alternatives[index]))
              for index in rng.choice(len(alternatives), size=2, replace=False)]
    for _ in range(2):
        weights = [rng.dirichlet(np.ones(len(group))) for group in groups]
        starts.append(("fractional", variables.pack(thickness_ratios, weights)))
    if vary_thickness:
        # Draw thicknesses after material sampling to preserve the seeded material starts.
        n = len(groups)
        for _, x in starts:
            for _ in range(1000):
                x[:n] = rng.uniform(variables.lower[:n], variables.upper[:n])
                if np.all(variables.linear_constraints(x) <= 0.):
                    break
            else:
                raise ValueError("Could not sample thicknesses within the geometric constraints")
    yield from starts


def latent_diameters(coordinates):
    return np.array([np.linalg.norm(z[:, None] - z[None, :], axis=-1).max() for z in coordinates])


def latent_distance(a, b, diameters):
    varying = diameters > 0
    return np.linalg.norm((a[varying] - b[varying]) / diameters[varying, None])


def design_distance(a, b, diameters, thickness_spans_mm=None):
    latent = latent_distance(np.asarray(a["latent_coordinates"]), np.asarray(b["latent_coordinates"]), diameters)
    if thickness_spans_mm is None:
        return latent
    varying = thickness_spans_mm > 0
    delta = np.asarray(a["thickness_mm"]) - np.asarray(b["thickness_mm"])
    return np.hypot(latent, np.linalg.norm(delta[varying] / thickness_spans_mm[varying]))


def select_starts(screened, diameters, thickness_spans_mm=None):
    """Prefer the feasible baseline, then minimum mass, then maximin design distance."""
    remaining = [start for start in screened
                 if start.row["thermal_feasible"] and start.row["geometric_feasible"]]
    selected = []

    def select(start, reason):
        selected.append((start, reason))
        remaining[:] = [other for other in remaining
                        if not np.allclose(start.x, other.x, rtol=0., atol=1e-12)]

    if remaining and remaining[0].row["sampling"] == "baseline_catalog":
        select(remaining[0], "baseline")
    if remaining:
        select(min(remaining, key=lambda start: start.row["initial_mass_kg_m2"]), "lightest")
    def distance(start):
        return min(design_distance(start.row, other.row, diameters, thickness_spans_mm)
                   for other, _ in selected)

    # When the baseline is infeasible, use the lightest design as the first distance reference.
    while remaining and len(selected) < 3:
        select(max(remaining, key=distance), "maximin")
    return selected


def forward(evaluator, x):
    try:
        return evaluator.evaluate(x), "Forward evaluation completed"
    except RejectedDesign as error:
        return None, str(error)


def describe(evaluator, x, evaluation, tolerance):
    variables = evaluator.variables
    design = variables.design(x)
    weights = [np.asarray(w) for w in variables.weights(x)]
    n = len(weights)
    affine = variables.linear_constraints(x)
    constraints = dict(zip(variables.linear_names, affine.tolist()))
    constraints["thickness_lower"] = (variables.lower[:n] - x[:n]).tolist()
    constraints["thickness_upper"] = (x[:n] - variables.upper[:n]).tolist()
    for i, w in enumerate(weights, 1):
        constraints[f"layer_{i}_weight_lower"] = (-w).tolist()
        constraints[f"layer_{i}_weight_upper"] = (w - 1.).tolist()
    geometric_feasible = (np.all(affine <= tolerance)
                          and np.all(x >= variables.lower - tolerance)
                          and np.all(x <= variables.upper + tolerance)
                          and all(np.all(w >= -tolerance) for w in weights))
    thermal_names = evaluator.constraint_names
    thermal = [None] * len(thermal_names)
    peak = None
    mass = evaluator.areal_mass(x) if evaluation is None else evaluation.values[0] * evaluator.mass_scale
    if evaluation is not None:
        thermal = evaluation.values[1:1 + len(thermal_names)].tolist()
        peak = float(np.max(evaluation.history.temperature[:, -1]))
    constraints.update(zip(thermal_names, thermal))
    return dict(final_mass_kg_m2=mass, baseline_mass_kg_m2=evaluator.mass_scale,
                thickness_mm=(np.asarray(design.thickness) * 1000.).tolist(),
                weights=[w.tolist() for w in weights], latent_coordinates=np.asarray(design.latent).tolist(),
                discreteness=[float(1. - w @ w) for w in weights], peak_rear_K=peak,
                ks_reserve_K=evaluator.reserve_K, rear_KS_with_reserve=thermal[0], constraints=constraints,
                thermal_feasible=bool(evaluation is not None and max(thermal) <= tolerance),
                geometric_feasible=bool(geometric_feasible))


def optimize_start(evaluator, start, mode, solve_limit, options):
    evaluator.reset_evaluations()
    try:
        result = optimize(evaluator, start.x, mode,
                          evaluation_limit_reached=lambda: evaluator.solves >= solve_limit, **options)
    except RejectedDesign as error:
        return start.x, start.evaluation, False, str(error), None, 0
    tolerance = options.get("feasibility_tolerance", FEASIBILITY_TOLERANCE)
    index = reported_iteration(result, tolerance)
    x = result.iterates[index][0] if index is not None else start.x
    rejected = next((reason for _, _, _, values, reason in reversed(result.trials) if values is None), None)
    # The chosen iterate was already evaluated by MMA.
    return x, evaluator.evaluate(x), result.success, result.message, rejected, result.nit


def reported_iteration(result, tolerance):
    """Keep the converged endpoint or the lightest feasible accepted iterate."""
    if result.success:
        return len(result.iterates) - 1
    feasible = [(values[0], index) for index, (_, values) in enumerate(result.iterates)
                if np.all(values[1:] <= tolerance)]
    return min(feasible)[1] if feasible else None


def run_multistart(make_evaluator, groups, baseline_ids, output, *, mode=MATERIAL_ONLY,
                   thickness_ratios=None, seed=42, max_iterations=40, max_forward_solves=50,
                   baseline_only=False, **options):
    """Screen, optimize, and verify using a fresh evaluator and one incrementally written CSV."""
    if max_forward_solves < 1:
        raise ValueError("The forward solve budget must be positive")
    evaluator = make_evaluator()
    if thickness_ratios is None:
        thickness_ratios = np.ones(len(groups))
    vary_thickness = mode == SIMULTANEOUS
    variables = evaluator.variables
    n = len(groups)
    spans_mm = (variables.upper[:n] - variables.lower[:n]) * variables.baseline_m * 1000.
    tolerance = options.get("feasibility_tolerance", FEASIBILITY_TOLERANCE)
    options["max_iterations"] = max_iterations
    material_ids = json.dumps(groups, separators=(",", ":"))
    screened, completed = [], []

    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        stream.flush()

        def write(row, work, started, *, iterations=0, spatial=1, temporal=1):
            writer.writerow({key: json.dumps(value, separators=(",", ":")) if isinstance(value, (list, dict))
                             else value for key, value in row.items()} | dict(
                material_ids_by_layer=material_ids, mma_iterations=iterations, forward_solves=work.solves,
                adjoint_evaluations=work.adjoints, elapsed_s=perf_counter() - started,
                spatial_refinement=spatial, time_refinement=temporal))
            stream.flush()

        for index, (kind, x) in enumerate(sample_starts(
                variables, groups, baseline_ids, thickness_ratios, seed, vary_thickness=vary_thickness,
                baseline_only=baseline_only), 1):
            started = perf_counter()
            evaluator.reset_evaluations()
            evaluation, reason = forward(evaluator, x)
            row = describe(evaluator, x, evaluation, tolerance)
            row.update(phase="screening", start_id=f"A{index}", sampling=kind,
                       initial_mass_kg_m2=row.pop("final_mass_kg_m2"), termination_reason=reason)
            screened.append(ScreenedStart(x, evaluation, row))
            write(row, evaluator, started)

        selected = select_starts(screened, latent_diameters(variables.coordinates),
                                 spans_mm if vary_thickness else None)
        if not baseline_only and len(selected) < 3:
            print(f"Only {len(selected)} distinct feasible starts among the five samples.", flush=True)
        for start, selection in selected:
            started = perf_counter()
            x, evaluation, stationary, reason, rejected, iterations = optimize_start(
                evaluator, start, mode, max_forward_solves, options)
            row = describe(evaluator, x, evaluation, tolerance)
            row.update(phase="optimization", start_id=start.row["start_id"], sampling=start.row["sampling"],
                       selection=selection, initial_mass_kg_m2=start.row["initial_mass_kg_m2"],
                       stationary=stationary, termination_reason=reason, last_rejected_trial=rejected)
            write(row, evaluator, started, iterations=iterations)
            print(f"{row['start_id']}: {row['final_mass_kg_m2']:.8f} kg/m^2, {reason}", flush=True)
            if stationary and row["thermal_feasible"] and row["geometric_feasible"]:
                completed.append((row["final_mass_kg_m2"], x, start))

        if not completed:
            print("No feasible stationary solution was available for refinement.", flush=True)
            return
        mass, x, winner = min(completed, key=lambda item: item[0])
        for spatial, temporal in ((2, 1), (1, 2), (2, 2)):
            started = perf_counter()
            refined = make_evaluator(spatial_refinement=spatial, time_refinement=temporal, verification=True)
            evaluation, reason = forward(refined, x)
            row = describe(refined, x, evaluation, tolerance)
            row.update(phase="refinement", start_id=winner.row["start_id"], sampling=winner.row["sampling"],
                       initial_mass_kg_m2=mass, termination_reason=reason)
            write(row, refined, started, spatial=spatial, temporal=temporal)

