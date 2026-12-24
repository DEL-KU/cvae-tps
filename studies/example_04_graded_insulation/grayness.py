"""Optimize clustered insulation at fixed beta using only grayness continuation."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, minimize_mma
from cvae_tps.optimization.tps_optimization import Evaluation
from cvae_tps.paths import output_directory
from . import run as study


LIMITS = (.20, .10, .05, .025, .0125)
BETA = 32
CONTROLS = 15
CELLS_PER_SPAN = 32


def grayness(variables, x):
    """Average 1 - sum(w_projected**2) over normalized thickness, using mass quadrature."""
    raw = variables.integration_basis @ jnp.stack(variables.weights(x))
    projected = study.power_projection(raw, variables.beta)
    return variables.integration_weights @ (1. - jnp.sum(projected**2, axis=1))


class GraynessStage:
    """Keep the nonlinear grayness row before the exact affine simplex constraints."""

    def __init__(self, thermal, limit):
        self.thermal = thermal
        self.variables = thermal.variables
        self.limit = limit
        self.value_grad = jax.jit(jax.value_and_grad(lambda x: grayness(self.variables, x)))

    def evaluate(self, x, *, sensitivities=False):
        response = self.thermal.evaluate(x, sensitivities=sensitivities)
        value, grad = self.value_grad(x)
        values = np.r_[response.values[:2], float(value) - self.limit, response.values[2:]]
        jacobian = None
        if sensitivities:
            jacobian = np.vstack((response.jacobian[:2], grad, response.jacobian[2:]))
        return Evaluation(values, jacobian, response.history, response.layer_extrema_K)


def select_iterate(iterates, tolerances, verify):
    """Check candidates in increasing mass order and require feasibility on both grids."""
    feasible = [(i, y[0]) for i, (_, y) in enumerate(iterates) if np.all(y[1:] <= tolerances)]
    for i, _ in sorted(feasible, key=lambda entry: entry[1]):
        check = verify(iterates[i][0])
        if check["feasible"]:
            return i, check
    raise RuntimeError("No iterate satisfied the grayness and thermal constraints on both grids")


def refined_check(fine, x, limit):
    mass, _, peak, _ = study.response_metrics(fine, x, fine.evaluate(x))
    value = float(grayness(fine.variables, x))
    feasible = peak <= study.CAP + study.THERMAL_TOLERANCE_K and value <= limit + FEASIBILITY_TOLERANCE
    return dict(mass_kg_m2=mass, rear_peak_K=peak, grayness=value, feasible=feasible)


def fixed_grids(case):
    """Construct both meshes from knot spans, independently of any material interfaces."""
    spans = np.linspace(0., 1., CONTROLS-study.DEGREE+1)**1.8
    knots = np.r_[np.zeros(study.DEGREE), spans, np.ones(study.DEGREE)]
    subdivisions = np.full(len(spans)-1, CELLS_PER_SPAN)

    def grid(factor):
        edges = study.sample_spans(spans, factor*subdivisions)
        return study.make_evaluator(case, knots, edges, study.TIME_SEGMENTS, 2*factor, beta=BETA)

    return grid(1), grid(2)


def iteration_history(iterates, coarse, limit, tolerances):
    """Record accepted MMA designs in physical units, with no additional thermal solves."""
    return [dict(variables=x.tolist(), mass_kg_m2=float(values[0]*coarse.mass_scale),
                 rear_peak_K=float(study.CAP*(1.+values[1])), grayness=float(values[2]+limit),
                 feasible=bool(np.all(values[1:] <= tolerances))) for x, values in iterates]


def run(output, *, case=None):
    """Start with equal fractions of every candidate at every control point."""
    if output.exists():
        raise FileExistsError("Choose a fresh output directory for the grayness study")
    output.parent.mkdir(parents=True, exist_ok=True)
    if case is None:
        case = study.load_case()
    tolerance = case[0]["step_tolerance"]
    coarse, fine = fixed_grids(case)
    problem = GraynessStage(coarse, LIMITS[0])
    v = problem.variables
    tolerances = np.r_[study.THERMAL_TOLERANCE_K/study.CAP,
                       np.full(1+len(v.linear_names), FEASIBILITY_TOLERANCE)]
    x = v.pack([1.], np.full((CONTROLS, len(study.NAMES)), 1./len(study.NAMES)))
    # At equal weights the projection multiplies simplex-tangent changes by beta.
    report = dict(layout=study.CLUSTERED, beta=BETA, limits=LIMITS, knots=v.spline.t.tolist(),
                  initial_variables=x.tolist(), baseline_mm=float(v.baseline_m[0]*1000),
                  optimization_grid=study.grid_record(coarse, 2), refined_grid=study.grid_record(fine, 4),
                  material_order=list(study.NAMES), rear_cap_K=study.CAP, stationarity_tolerance=tolerance,
                  max_iterations=study.MAX_MMA_ITERATIONS, move_fraction=case[0]["move_fraction"]/BETA,
                  optimization_cells=len(v.widths), verification_cells=len(fine.variables.widths), stages=[])
    for limit in LIMITS:
        start = perf_counter()
        problem.limit = limit
        first = problem.evaluate(x, sensitivities=True)
        baseline = study.numerical_state(coarse, x, first, tolerance)
        print(f"Limit {limit:g} | initial G={first.values[2]+limit:.8f}", flush=True)
        if baseline["stationary"] and first.values[2] <= FEASIBILITY_TOLERANCE:
            iterates = [(x, first.values)]
            reason = "Starting design satisfies feasibility and stationarity"
        else:
            result = minimize_mma(problem, x, move_fraction=report["move_fraction"],
                                  max_iterations=study.MAX_MMA_ITERATIONS, step_tolerance=FEASIBILITY_TOLERANCE,
                                  feasibility_tolerance=tolerances)
            iterates, reason = result.iterates, result.message
        index, refined = select_iterate(iterates, tolerances, lambda trial: refined_check(fine, trial, limit))
        x = iterates[index][0].copy()
        value = problem.evaluate(x, sensitivities=True)
        state = study.numerical_state(coarse, x, value, tolerance)
        state["grayness"] = value.values[2] + limit
        if not state["feasible"]:
            raise RuntimeError("Selected design failed the geometry or thermal check")
        regions, locations, widths, pure = study.projected_morphology(
            v.spline, np.array(state["control_weights"]), BETA, state["thickness_mm"])
        row = dict(limit=limit, iterations=len(iterates)-1, selected_iteration=index, stop_reason=reason,
                   history=iteration_history(iterates, coarse, limit, tolerances),
                   optimization=state, refined=refined,
                   materials=[study.NAMES[m] for _, _, m in regions], interfaces_mm=locations.tolist(),
                   widths_10_90_mm=widths, discreteness_percent=100*pure, seconds=perf_counter()-start)
        report["stages"].append(row)
        study.save_result(output, report)
        print(f"  {reason} | iterate {index}/{len(iterates)-1} | G={state['grayness']:.8f} | "
              f"mass={state['mass_kg_m2']:.8f} | feasible={state['feasible']} stationary={state['stationary']} | "
              f"refined G={refined['grayness']:.8f} peak={refined['rear_peak_K']:.8f} | "
              f"D={100*pure:.3f}% | {row['materials']} widths={widths} | {row['seconds']:.1f} s", flush=True)
        coarse.reset_evaluations()
        fine.reset_evaluations()

    from .plot import export_grayness
    export_grayness(report, output.parent / "figures")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    folder = output_directory(parser.parse_args().output, study.TASK + "/grayness")
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {folder}", flush=True)
    run(folder / "results.json")
