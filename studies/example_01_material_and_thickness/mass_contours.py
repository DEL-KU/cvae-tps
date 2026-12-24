"""Compute the two conditional mass fields for Figure 15."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog, minimize
from scipy.spatial import ConvexHull

from cvae_tps.optimization.tps_design import evaluator_factory
from cvae_tps.optimization.tps_optimization import RejectedDesign
from cvae_tps.paths import ROOT, output_directory


def insulation_projection(sites):
    origin = sites["myers2000_aetb8"]
    u = sites["myers2000_aetb12"] - origin
    u /= np.linalg.norm(u)
    v = sites["myers2000_li900"] - origin
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    c, s = np.cos(np.deg2rad(35)), np.sin(np.deg2rad(35))
    return origin, np.column_stack((u, v)) @ np.array([[c, s], [-s, c]])


def backing_projection(sites):
    origin = sites["williams1992_al2219"]
    u = sites["myers2000_ti64"] - origin
    u /= np.linalg.norm(u)
    v = sites["kurz2021_peek_plate"] - sites["hanemann2025_pekk_a"]
    v -= (v @ u) * u
    return origin, np.column_stack((u, v / np.linalg.norm(v)))


def sample_points(boundary):
    center = boundary.mean(axis=0)
    midpoints = (boundary + np.roll(boundary, -1, axis=0)) / 2
    return np.vstack((boundary, midpoints, center))


class BudgetReached(Exception):
    pass


def conditional_minimum(evaluator, fixed_material, anchors, projected, point, budget=32, *, layer=1):
    """Optimize thicknesses and any material freedom hidden by the projection."""
    equalities = np.vstack((np.ones(len(anchors)), projected.T))
    rhs = np.r_[1., point]
    directions = null_space(equalities)
    # Start at both extremes along the hidden dimension.
    _, _, vh = np.linalg.svd(projected.T @ anchors)
    depth = anchors @ vh[-1]
    starts = [linprog(sign * depth, A_eq=equalities, b_eq=rhs, bounds=(0, 1), method="highs")
              for sign in (1., -1.)]
    candidates, attempts = [], []
    for seed in starts:
        if not seed.success:
            continue
        weights = np.maximum(seed.x, 0)
        weights /= weights.sum()
        if attempts and np.linalg.norm(weights - starts[0].x) < 1e-8:
            continue
        # y contains baseline-normalized thicknesses and any null-space coordinates.
        material_weights = [fixed_material, weights] if layer == 1 else [weights, fixed_material]
        offset = evaluator.variables.pack([1., 1.], material_weights)
        transform = np.zeros((len(offset), 2 + directions.shape[1]))
        transform[:2, :2] = np.eye(2)
        transform[evaluator.variables.weight_slices[layer], 2:] = directions[:-1]
        offset[:2] = 0
        evaluator.reset_evaluations()
        feasible = []

        def evaluate(y):
            if evaluator.solves >= budget:
                raise BudgetReached()
            x = offset + transform @ y
            x = evaluator.variables.roundoff(x)
            result = evaluator.evaluate(x, sensitivities=True)
            jac = result.jacobian @ transform
            w = weights + directions @ y[2:]
            values = np.r_[result.values[1:], -w]
            derivatives = np.vstack((jac[1:], np.column_stack((np.zeros((len(anchors), 2)), -directions))))
            if np.max(values) <= 1e-9:
                feasible.append((float(result.values[0]), y.copy(), x.copy()))
            return result.values[0], jac[0], -values, -derivatives

        last_key, last_result = None, None

        def cached(y):
            nonlocal last_key, last_result
            key = y.tobytes()
            if key != last_key:
                try:
                    last_result = evaluate(y)
                except RejectedDesign:
                    if last_result is None:
                        raise
                    # Penalize rejected trials in the SLSQP line search.
                    return 1e6, last_result[1], last_result[2], last_result[3]
                last_key = key
            return last_result

        y0 = np.r_[24/15, 2/1.5, np.zeros(directions.shape[1])]
        started = perf_counter()
        try:
            result = minimize(lambda y: cached(y)[0], y0, jac=lambda y: cached(y)[1],
                              method="SLSQP", bounds=[*zip(evaluator.variables.lower[:2],
                                                          evaluator.variables.upper[:2]), *[(-2, 2)] * directions.shape[1]],
                              constraints={"type": "ineq", "fun": lambda y: cached(y)[2],
                                           "jac": lambda y: cached(y)[3]},
                              options={"maxiter": 32, "ftol": 1e-10})
            status, success = result.message, bool(result.success)
        except (RejectedDesign, BudgetReached) as error:
            status, success = str(error) or "Forward evaluation budget reached", False
        attempts.append(dict(seconds=perf_counter()-started, solves=evaluator.solves,
                             adjoints=evaluator.adjoints, success=success, status=status))
        candidates.extend(feasible)
    if not candidates:
        return dict(mass=None, x=None, status="No feasible solution found", attempts=attempts)
    mass, y, x = min(candidates, key=lambda item: item[0])
    np.testing.assert_allclose(np.asarray(evaluator.variables.weights(x)[layer]) @ projected, point, atol=1e-8)
    # Check forward feasibility near the Newton tolerance.
    evaluator.reset_evaluations()
    validation_started = perf_counter()
    original = x.copy()
    for increment in (0., 1e-6, 1e-5, 1e-4):
        x = original.copy()
        x[1] += increment
        if np.any(x > evaluator.variables.upper):
            continue
        try:
            checked = evaluator.evaluate(x)
        except RejectedDesign:
            continue
        if np.max(checked.values[1:]) <= 1e-9:
            mass = float(checked.values[0])
            break
    else:
        return dict(mass=None, x=None, status="Forward feasibility unverified", attempts=attempts)
    attempts.append(dict(seconds=perf_counter()-validation_started, solves=evaluator.solves,
                         adjoints=evaluator.adjoints, success=any(a["success"] for a in attempts),
                         status="Independent forward feasibility validated"))
    return dict(mass=mass, x=x.tolist(), status="Feasible conditional optimum candidate", attempts=attempts)


def save_field(path, rows, evaluator, groups, layer, fixed_material, origin, basis, boundary):
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    role = ("insulation", "backing")[layer]
    metadata = dict(
        quantity="Minimum TPS areal mass normalized by the baseline mass",
        units="dimensionless",
        baseline_mass_kg_m2=evaluator.mass_scale,
        latent_role=role,
        fixed_material=fixed_material,
        optimization_variables=["thicknesses", f"{role} weights giving the same projection"],
        material_order=[list(group) for group in groups],
        origin=np.asarray(origin).tolist(),
        basis=np.asarray(basis).tolist(),
        hull=np.asarray(boundary).tolist(),
        feasible=[row["mass"] is not None for row in rows],
    )
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=("backing-projection", "insulation-projection"))
    parser.add_argument("--cache", type=Path, help="Run file to write or resume")
    args = parser.parse_args(argv)
    cache = output_directory(args.cache, "example_01_material_and_thickness")
    if args.cache is None:
        cache = cache / (args.view.replace("-", "_") + ".json")
    cache.parent.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text())
    factory, groups, sites, _ = evaluator_factory(config)
    evaluator = factory()
    if args.view == "backing-projection":
        layer, fixed_id = 1, "myers2000_aetb8"
        origin, basis = backing_projection(sites)
    else:
        layer, fixed_id = 0, "hanemann2025_pekk_a"
        origin, basis = insulation_projection(sites)

    fixed = (np.array(groups[1 - layer]) == fixed_id).astype(float)
    anchors = evaluator.variables.coordinates[layer]
    projected = (anchors - origin) @ basis
    boundary = projected[ConvexHull(projected).vertices]
    samples = sample_points(boundary)
    if layer == 1:
        points = np.unique(np.vstack((projected, samples)).round(11), axis=0)
    else:
        points = np.unique(samples.round(12), axis=0)

    rows = json.loads(cache.read_text()) if cache.exists() else []
    print(f"Target {len(points)} projected points; 32 forward solves per start.", flush=True)
    for point in points:
        if layer == 0:
            if any(np.linalg.norm(point - row["point"]) < 1e-10 for row in rows):
                continue
            previous = None
        else:
            previous = next((row for row in rows if np.linalg.norm(point - row["point"]) < 1e-8), None)
            if previous is not None and any(a["success"] for a in previous["attempts"]):
                continue

        result = conditional_minimum(evaluator, fixed, anchors, projected, point, layer=layer)
        row = dict(point=point.tolist(), **result)
        if previous is not None:
            rows.remove(previous)
            row["attempts"] = previous["attempts"] + row["attempts"]
        rows.append(row)
        save_field(cache, rows, evaluator, groups, layer, fixed_id, origin, basis, boundary)
        print(json.dumps(row), flush=True)
    print(f"Elapsed {perf_counter() - started:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
