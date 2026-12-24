"""Evaluate fixed-material thickness optima on the Example 1 backing slice."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from studies.example_01_material_and_thickness.run import MAX_ITERATIONS, MAX_SOLVES
from cvae_tps.optimization.multistart import reported_iteration
from cvae_tps.optimization.tps_design import ROOT, THICKNESS_ONLY, evaluator_factory, optimize
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE
from cvae_tps.optimization.tps_optimization import RejectedDesign
from .field_data import save_field


INSULATION = "myers2000_aetb8"
PLANE_IDS = ("williams1992_al2219", "myers2000_ti64", "hanemann2025_pekk_a")
SLICE_TOLERANCE = 1e-9


def backing_plane(sites):
    al, ti, pekk = (sites[key] for key in PLANE_IDS)
    u = ti - al
    u /= np.linalg.norm(u)
    v = pekk - al
    v -= np.dot(v, u) * u
    v /= np.linalg.norm(v)
    return al, np.column_stack((u, v)), np.cross(u, v)


def slice_boundary(anchors, origin, basis, normal):
    """Intersect the 3D admissible hull with the slice before projecting."""
    relative = anchors - origin
    signed = relative @ normal
    points = [point for point, distance in zip(relative, signed) if abs(distance) <= SLICE_TOLERANCE]
    edges = {tuple(sorted(pair)) for face in ConvexHull(anchors).simplices for pair in combinations(face, 2)}
    for i, j in sorted(edges):
        if signed[i] * signed[j] < 0 and min(abs(signed[i]), abs(signed[j])) > SLICE_TOLERANCE:
            fraction = signed[i] / (signed[i] - signed[j])
            points.append(relative[i] + fraction * (relative[j] - relative[i]))
    projected = np.asarray(points) @ basis
    return projected[ConvexHull(projected).vertices]


def sample_points(boundary, subdivisions):
    """Fan-triangulate the polygon and sample a nested barycentric grid."""
    center = boundary.mean(axis=0)
    if subdivisions == 0:
        midpoints = (boundary + np.roll(boundary, -1, axis=0)) / 2
        return np.vstack((boundary, midpoints, center))
    points = {tuple(center)}
    for left, right in zip(boundary, np.roll(boundary, -1, axis=0)):
        for i in range(subdivisions + 1):
            for j in range(subdivisions + 1 - i):
                point = center + (i * (left - center) + j * (right - center)) / subdivisions
                points.add(tuple(point.round(12)))
    # Traverse from the boundary to the interior. Keep node coordinates stable on resume.
    points = np.unique(np.asarray([*points]).round(12), axis=0)
    return sorted(points, key=lambda point: (-np.linalg.norm(point - center), *point))


def backing_weights(anchors, floors, latent):
    """Eliminate non-unique weights by retaining the least restrictive valid floor."""
    matches = np.linalg.norm(anchors - latent, axis=1) < SLICE_TOLERANCE
    if matches.any():
        return matches.astype(float)
    offsets = np.vstack((np.ones(len(anchors)), (anchors - latent).T))
    weights = linprog(floors, A_eq=offsets, b_eq=[1., 0., 0., 0.], bounds=(0., 1.), method="highs")
    if not weights.success:
        raise ValueError(f"No admissible weights for backing latent coordinate {latent}")
    result = np.maximum(weights.x, 0.)
    result /= result.sum()
    np.testing.assert_allclose(result @ anchors, latent, rtol=0, atol=SLICE_TOLERANCE)
    return result


def evaluate_point(evaluator, fixed, start_mm, options):
    variables = evaluator.variables
    lower = variables.lower[:2] * variables.baseline_m * 1000
    upper = variables.upper[:2] * variables.baseline_m * 1000
    ratio = np.clip(start_mm, lower, upper) / (1000 * variables.baseline_m)
    start = variables.roundoff(variables.pack(ratio, fixed))
    evaluator.reset_evaluations()
    try:
        result = optimize(evaluator, start, THICKNESS_ONLY,
                          evaluation_limit_reached=lambda: evaluator.solves >= MAX_SOLVES, **options)
    except RejectedDesign as error:
        return dict(mass=None, thickness_mm=None, stationary=False, status=str(error),
                    solves=evaluator.solves, adjoints=evaluator.adjoints)
    reported = reported_iteration(result, FEASIBILITY_TOLERANCE)
    feasible = reported is not None
    if feasible:
        x, values = result.iterates[reported]
        mass = float(values[0])
        thickness = (x[:2] * variables.baseline_m * 1000).tolist()
        assert np.max(values[1:]) <= FEASIBILITY_TOLERANCE
    else:
        mass, thickness = None, None
    return dict(mass=mass, thickness_mm=thickness, stationary=result.success, status=result.message,
                solves=evaluator.solves, adjoints=evaluator.adjoints)


def run_samples(config, cache, subdivisions, *, retry_nonstationary=False):
    started = perf_counter()
    make_evaluator, groups, sites, _ = evaluator_factory(config)
    evaluator = make_evaluator()
    origin, basis, normal = backing_plane(sites)
    anchors = evaluator.variables.coordinates[1]
    boundary = slice_boundary(anchors, origin, basis, normal)
    options = {key: value for key, value in config["optimizer"].items() if key != "enthalpy_order"}
    options["max_iterations"] = MAX_ITERATIONS
    fixed_insulation = np.asarray(groups[0]) == INSULATION
    entry = config["roles"][config["layers"][1]["role"]]
    minimum = config["layers"][1]["thickness_bounds_mm"][0]
    floors = np.array([max(minimum, entry[key].get("minimum_thickness_mm", 0.)) for key in groups[1]])
    saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else []
    if retry_nonstationary:
        pending = [(np.asarray(row["point"]), i) for i, row in enumerate(saved) if not row["stationary"]]
    else:
        pending = [(point, None) for point in sample_points(boundary, subdivisions)
                   if not any(np.allclose(point, row["point"], rtol=0, atol=1e-10) for row in saved)]
    print(f"Prepared {len(pending)} slice points in {perf_counter() - started:.2f} s", flush=True)
    print(f"Admissible slice vertices (2D): {boundary.tolist()}", flush=True)
    for point, previous_index in pending:
        point_started = perf_counter()
        fixed_backing = backing_weights(anchors, floors, origin + basis @ point)
        feasible = [row for row in saved if row["mass"] is not None]
        if feasible:
            nearest = min(feasible, key=lambda row: np.linalg.norm(point - row["point"]))
            start = np.asarray(nearest["thickness_mm"])
        else:
            start = np.array([24., 2.])
        start[1] = max(start[1], fixed_backing @ floors)
        start[0] = min(start[0], config["constraints"]["maximum_total_thickness_mm"] - start[1])
        result = evaluate_point(evaluator, (fixed_insulation, fixed_backing), start, options)
        if result["mass"] is None and not np.allclose(start, [24., 2.]):
            retry = evaluate_point(evaluator, (fixed_insulation, fixed_backing), [24., 2.], options)
            retry["solves"] += result["solves"]
            retry["adjoints"] += result["adjoints"]
            result = retry
        row = dict(point=point.tolist(), seconds=perf_counter() - point_started, **result)
        if previous_index is None:
            saved.append(row)
        else:
            previous = saved[previous_index]
            # Preserve the lower feasible mass if the restart fails or takes a worse step.
            improved = row["mass"] is not None and (previous["mass"] is None or row["mass"] <= previous["mass"])
            retained = (row if improved else previous).copy()
            for key in ("solves", "adjoints", "seconds"):
                retained[key] = previous[key] + row[key]
            saved[previous_index] = retained
        temporary = cache.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        temporary.replace(cache)
        print(json.dumps(row), flush=True)
    print(f"Completed in {perf_counter() - started:.2f} s", flush=True)
    save_field(cache, saved, evaluator, groups, 1, INSULATION, origin, basis, boundary, ["thicknesses"])
    return saved


def main(argv=None):
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Run file to write or resume")
    parser.add_argument("--subdivisions", default=0, type=int)
    parser.add_argument("--retry-nonstationary", action="store_true")
    args = parser.parse_args(argv)
    if args.cache is None:
        args.cache = output_directory(None, "example_01_material_and_thickness") / "backing_slice.json"
    else:
        args.cache = output_directory(args.cache, "example_01_material_and_thickness")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    if args.subdivisions < 0:
        parser.error("Use zero subdivisions for the pilot or a positive grid resolution")
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
    run_samples(config, args.cache, args.subdivisions, retry_nonstationary=args.retry_nonstationary)


if __name__ == "__main__":
    main()
