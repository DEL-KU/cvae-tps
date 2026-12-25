"""Example 4. Optimize continuously graded insulation and limit material mixing."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize

from cvae_tps.optimization.layered_insulation import (
    CAP, NAMES, SETTINGS, THERMAL_TOLERANCE_K, PeakEvaluator,
    load_case, thermal_status,
)
from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.paths import output_directory
from cvae_tps.thermal.cvae_enthalpy import CVAEDesign, CVAEEnthalpy1D
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, _stationarity, minimize_mma
from cvae_tps.optimization.tps_optimization import LayerVariables, check_centered_gradients


CONTROL_COUNT = 6
DEGREE = 3
BASE_CELLS = 30
REFINEMENT_CONTROLS = (6, 9, 15)
ANALYSIS_CELLS = 120
MIN_CELLS_PER_SPAN = 6
SEED = 42
MAX_MMA_ITERATIONS = 80
TASK = "example_04_graded_insulation"
TIME_SEGMENTS = ((180, 1), (3600, 5))
CLUSTERED = "Hot-face clustered (s^1.8)"


class GradedVariables(LayerVariables):
    """Set the insulation thickness and material weights at each control point."""

    def __init__(self, sites, baseline_m, knots, cells):
        count = len(knots) - DEGREE - 1
        self.coordinates = (sites,) * count
        self.baseline_m = np.array([baseline_m])
        free_weights = len(sites) - 1
        offsets = 1 + np.arange(count + 1) * free_weights
        self.weight_slices = tuple(slice(a, b) for a, b in zip(offsets[:-1], offsets[1:]))
        self.lower = np.r_[.001 / baseline_m, np.zeros(offsets[-1] - 1)]
        self.upper = np.r_[.025 / baseline_m, np.ones(offsets[-1] - 1)]
        self.linear_matrix = np.column_stack((np.zeros(count), np.kron(np.eye(count), np.ones(free_weights))))
        self.linear_rhs = np.ones(count)
        self.linear_names = tuple(f"control_{i+1}_weight_sum" for i in range(count))
        self.simplex_count = count
        self.spline = BSpline(knots, np.eye(count), DEGREE, extrapolate=False)
        edges = np.linspace(0., 1., cells + 1) if np.ndim(cells) == 0 else np.asarray(cells, dtype=float)
        self.edges = edges
        self.widths = np.diff(edges)
        self.midpoints = (edges[:-1] + edges[1:]) / 2.
        if edges[0] != 0. or edges[-1] != 1. or np.any(self.widths <= 0.):
            raise ValueError("Insulation cells must partition x/L from 0 to 1")
        basis = self.spline(self.midpoints)
        np.testing.assert_allclose(basis.sum(axis=1), 1., atol=2e-15, rtol=0.)
        if np.any(basis < 0.):
            raise ValueError("The B-spline basis must be nonnegative in the insulation")
        self.basis = jnp.asarray(basis)

    # Interpolate control weights at cell midpoints.
    def design(self, x):
        control_weights = jnp.stack(self.weights(x))
        latent = (self.basis @ control_weights) @ self.coordinates[0]
        thickness = (x[0] * self.baseline_m[0]) * self.widths
        return CVAEDesign(latent, thickness)


# Raise each weight to beta and normalize the result.
def power_projection(weights, beta):
    # The linear numerator also gives the exact beta=1 derivative at zero.
    powered = weights if beta == 1 else weights**beta
    return powered / powered.sum(axis=-1, keepdims=True)


# Map Gauss points and weights to each interval.
def span_quadrature(edges, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    middle, half = (edges[:-1]+edges[1:])/2., np.diff(edges)/2.
    return (middle[:, None]+half[:, None]*nodes).ravel(), (half[:, None]*weights).ravel()


class ProjectedGradedVariables(GradedVariables):
    """Apply the normalized power projection to the material weights."""

    def __init__(self, sites, baseline_m, knots, cells, beta):
        super().__init__(sites, baseline_m, knots, cells)
        self.beta = beta
        edges = np.unique(np.r_[self.edges, self.spline.t])
        points, self.integration_weights = span_quadrature(edges, 8)
        self.integration_basis = jnp.asarray(self.spline(points))

    # Map the projected weights to latent coordinates.
    def latent(self, x, basis):
        return power_projection(basis @ jnp.stack(self.weights(x)), self.beta) @ self.coordinates[0]

    # Build the projected thermal design for each cell.
    def design(self, x):
        return CVAEDesign(self.latent(x, self.basis), (x[0]*self.baseline_m[0])*self.widths)

    # Integrate density through the insulation thickness.
    def integrated_mass(self, decoder, x):
        density = decoder.density(self.latent(x, self.integration_basis))
        return (x[0]*self.baseline_m[0]) * (self.integration_weights @ density)


class ProjectedPeakEvaluator(PeakEvaluator):
    """Integrate the projected density to compute insulation mass."""

    # Pair the integrated mass with the thermal response.
    def _set_response(self, prepare, mass, thermal):
        def prepare_both(x):
            return prepare(x), self.variables.integrated_mass(self.decoder, x)/self.mass_scale

        super()._set_response(prepare_both, lambda result: result[1], lambda result, flux: thermal(result[0], flux))

    # Return the unscaled insulation mass per unit area.
    def areal_mass(self, x):
        return float(self.variables.integrated_mass(self.decoder, x))


# Build the thermal model for the selected spline and mesh.
def make_evaluator(case, knots, cells, segments, time_factor=1, *, beta=None):
    options, sites, decoder, eligible, original, d, elements, times, flux, initial, emissivity = case
    variables = (GradedVariables(sites, d[1], knots, cells) if beta is None else
                 ProjectedGradedVariables(sites, d[1], knots, cells, beta))
    cells = len(variables.widths)
    materials = [original[0], *([None] * cells), *original[2:]]
    fixed = {i: material for i, material in enumerate(materials) if material is not None}
    laws = [None if i in fixed else decoder for i in range(len(materials))]
    bounds = [material.bounds if material is not None else decoder.bounds for material in materials]
    thickness = np.r_[d[0], d[1]*variables.widths, d[2:]]
    # Keep the baseline number of elements per cell.
    counts = np.r_[elements[0], np.full(cells, elements[1] // BASE_CELLS), elements[2:]]
    stack = CVAEEnthalpy1D(
        decoder.model, decoder.parameters, decoder.normalization,
        np.tile(sites[0], (len(materials), 1)), bounds, thickness, counts,
        reference_temperature=initial, enthalpy_order=options["enthalpy_order"],
        database_decoder=laws, fixed_materials=fixed, project_conductivity=True,
        projected_heat_capacity=True, backend="packed", solver_settings=SETTINGS,
    )
    refined_times = time_grid(segments, refinement=time_factor)
    refined_flux = incident_flux(refined_times, segments[0][0], flux.max())
    np.testing.assert_allclose(refined_times[::time_factor], times, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(refined_flux[::time_factor], flux, atol=1e-9, rtol=0.)
    evaluator = PeakEvaluator if beta is None else ProjectedPeakEvaluator
    return evaluator(stack, variables, refined_times, refined_flux, initial, emissivity,
                     eligible[0].density*d[1], tuple(range(1, cells + 1)), decoder)


# Generate the starting material weights for a refinement stage.
def initial_controls(spline, interfaces, material_ids):
    count = len(spline.c)
    vertices = np.eye(len(NAMES))
    greville = np.array([np.mean(spline.t[i+1:i+DEGREE+1]) for i in range(count)])
    s = (np.arange(600) + .5) / 600.
    basis = spline(s)
    target = vertices[np.asarray(material_ids)[np.searchsorted(interfaces, s)]]
    initial = vertices[np.asarray(material_ids)[np.searchsorted(interfaces, greville)]]

    def residual(flat):
        return basis @ flat.reshape(initial.shape) - target

    # Hold the materials at both faces fixed during the fit.
    lower, upper = np.zeros_like(initial), np.ones_like(initial)
    lower[[0, -1]] = upper[[0, -1]] = initial[[0, -1]]
    fit = minimize(lambda x: .5 * np.mean(np.sum(residual(x)**2, axis=1)), initial.ravel(),
                   jac=lambda x: (basis.T @ residual(x)).ravel()/len(s), method="SLSQP",
                   bounds=Bounds(lower.ravel(), upper.ravel()),
                   constraints=LinearConstraint(np.kron(np.eye(count), np.ones(len(NAMES))), 1., 1.),
                   options={"ftol": 1e-13, "maxiter": 150})
    if not fit.success:
        raise RuntimeError(f"Smooth discrete benchmark fit failed: {fit.message}")
    smooth = np.clip(fit.x.reshape(initial.shape), 0., 1.)
    smooth /= smooth.sum(axis=1, keepdims=True)
    transition = (1. - greville[:, None])*vertices[3] + greville[:, None]*vertices[0]
    seed = SEED + count - CONTROL_COUNT
    interior = np.random.default_rng(seed).dirichlet(np.full(len(NAMES), 2.), size=count)
    return (
        ("Uniform LI-900", np.tile(vertices[0], (count, 1))),
        ("Uniform AETB-8", np.tile(vertices[2], (count, 1))),
        ("Smooth approximation of Example 3", smooth),
        ("AETB-12 to LI-900", transition),
        (f"Random interior (seed {seed})", interior),
    )


# Return areal mass, thickness, peak rear temperature and time to peak.
def response_metrics(evaluator, x, evaluation):
    rear = np.asarray(evaluation.history.temperature[:, -1])
    peak_index = rear.argmax()
    return (float(evaluation.values[0])*evaluator.mass_scale,
            float(x[0])*evaluator.variables.baseline_m[0]*1000.,
            float(rear[peak_index]), evaluator.times[peak_index])


# Collect the design, constraint checks and stationarity residual.
def numerical_state(evaluator, x, evaluation, tolerance):
    mass, length, peak, time = response_metrics(evaluator, x, evaluation)
    v = evaluator.variables
    geometry = (np.all(v.linear_constraints(x) <= FEASIBILITY_TOLERANCE)
                and np.all(x >= v.lower-FEASIBILITY_TOLERANCE)
                and np.all(x <= v.upper+FEASIBILITY_TOLERANCE))
    feasible = bool(geometry and thermal_status(peak) != "infeasible")
    residual = (None if evaluation.jacobian is None else
                float(max(0., _stationarity(x, evaluation, v.lower, v.upper, v.upper-v.lower, FEASIBILITY_TOLERANCE))))
    return dict(variables=x.tolist(), control_weights=np.asarray(v.weights(x)).tolist(), thickness_mm=length,
                mass_kg_m2=mass, rear_peak_K=peak, rear_peak_time_s=float(time), rear_margin_K=CAP-peak,
                insulation_temperature_ranges_K=evaluation.layer_extrema_K[1:-4].tolist(),
                geometry_feasible=bool(geometry), thermal_feasible=thermal_status(peak) != "infeasible",
                feasible=feasible, stationarity_residual=residual if residual is not None and np.isfinite(residual) else None,
                stationary=None if residual is None else bool(feasible and residual <= tolerance))


# Record the mesh and time step count.
def grid_record(evaluator, time_factor):
    return dict(edges_x_over_L=evaluator.variables.edges.tolist(), time_factor=time_factor,
                nodes=int(evaluator.stack.mesh.num_nodes), time_steps=len(evaluator.times)-1,
                elements_per_cell=2)


# Check the baseline mass and compare gradients with centered differences.
def check_gradients(evaluator, starts):
    x = starts[0][1]
    mass, thickness, peak, _ = response_metrics(evaluator, x, evaluator.evaluate(x))
    np.testing.assert_allclose(mass, evaluator.mass_scale, rtol=0., atol=2e-12)
    interior = starts[-1][1].copy()
    interior[0] = .96
    exact, centered, passed = check_centered_gradients(evaluator, interior, step=2e-5, atol=5e-7, rtol=4e-4)
    error = np.max(np.abs(exact[:2] - centered[:2]), axis=1)
    if not passed.all():
        raise RuntimeError(f"Gradient check failed at rows and columns {np.argwhere(~passed).tolist()}")
    return dict(homogeneous_mass_kg_m2=mass, homogeneous_thickness_mm=thickness, homogeneous_peak_K=peak,
                gradient_variables=len(interior), step=2e-5, max_normalized_gradient_error=error.tolist(),
                gradients_passed=bool(passed.all()))


# Run MMA from one starting design and select the lightest feasible iterate.
def run_start(evaluator, x, label, options, tolerances, stationarity_tolerance, *, record):
    evaluator.reset_evaluations()
    start = x.copy()
    started = perf_counter()
    initial = evaluator.evaluate(x)
    before_mass, _, before_peak, _ = response_metrics(evaluator, x, initial)
    result = minimize_mma(evaluator, x, feasibility_tolerance=tolerances, **options)
    elapsed = perf_counter() - started
    candidates = [(values[0], i, candidate) for i, (candidate, values) in enumerate(result.iterates)
                  if np.all(values[1:] <= tolerances)]
    best = min(candidates, key=lambda row: row[0], default=None)
    x = result.x if best is None else best[2]
    evaluation = evaluator.evaluate(x, sensitivities=True)
    state = numerical_state(evaluator, x, evaluation, stationarity_tolerance)
    mass = state["mass_kg_m2"]
    print(f"  {label} | {result.nit} iterations | {mass:.8f} kg/m^2 | feasible={state['feasible']}", flush=True)
    record.update(label=label, initial_variables=start.tolist(), initial_mass_kg_m2=before_mass,
                  initial_rear_peak_K=before_peak, iterations=result.nit, mma_converged=bool(result.success),
                  stop_reason=result.message, seconds=elapsed, forwards=evaluator.solves, adjoints=evaluator.adjoints,
                  reported=dict(state, iteration=None if best is None else best[1]),
                  terminal=numerical_state(evaluator, result.x, evaluator.evaluate(result.x, sensitivities=True),
                                           stationarity_tolerance))
    record["lightest_stationary"] = None
    for _, i, candidate in sorted(candidates, key=lambda row: row[0]):
        checked = numerical_state(evaluator, candidate, evaluator.evaluate(candidate, sensitivities=True),
                                  stationarity_tolerance)
        if checked["stationary"]:
            record["lightest_stationary"] = dict(checked, iteration=i)
            break
    return (mass, x.copy(), evaluation) if state["feasible"] else None


# Find crossings of a given weight level inside the insulation.
def spline_roots(spline, coefficients, level=0.):
    polynomial = PPoly.from_spline((spline.t, coefficients, spline.k))
    roots = polynomial.solve(level, discontinuity=False, extrapolate=False)
    return roots[np.isfinite(roots) & (roots > 0.) & (roots < 1.)]


# Merge intervals that share the same material label.
def profile_regions(edges, select):
    edges = np.unique(np.r_[0., edges, 1.])
    edges = edges[np.r_[True, np.diff(edges) > 1e-12]]
    edges[-1] = 1.
    labels = select((edges[:-1] + edges[1:]) / 2.)
    breaks = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [(edges[a], edges[b], labels[a]) for a, b in zip(breaks[:-1], breaks[1:])]


# Find where each material has the largest weight.
def dominant_regions(spline, controls):
    equality = [spline_roots(spline, controls[:, i]-controls[:, j])
                for i in range(len(NAMES)) for j in range(i)]
    return profile_regions(np.r_[spline.t, np.concatenate(equality)], lambda s: (spline(s) @ controls).argmax(axis=1))


def report_transitions(spline, controls, thickness):
    """Locate plateaus and material crossovers from the piecewise cubic polynomials."""
    weight_levels = np.concatenate([spline_roots(spline, w, .95) for w in controls.T])

    def material_at(s):
        w = spline(s) @ controls
        return np.where(w.max(axis=1) >= .95, w.argmax(axis=1), -1)

    regions = profile_regions(weight_levels, material_at)
    near_pure = sum(b-a for a, b, material in regions if material >= 0)
    plateaus = [dict(material=NAMES[m], bounds_x_over_L=[float(a), float(b)], width_mm=float((b-a)*thickness))
                for a, b, m in regions if m >= 0]
    dominant = dominant_regions(spline, controls)
    derivative = spline.derivative()
    transitions = []
    for (_, q, old), (_, _, new) in zip(dominant[:-1], dominant[1:]):
        o, n = controls[:, old], controls[:, new]

        def crossing(level):
            delta = (1.-level)*n - level*o
            roots = spline_roots(spline, delta)
            return roots[((spline(roots) @ (n+o)) > 1e-8) & ((derivative(roots) @ delta) > 0.)]

        lower, upper = crossing(.1), crossing(.9)
        left = lower[lower < q].max(initial=-np.inf)
        right = upper[upper > q].min(initial=np.inf)
        transition = dict(from_material=NAMES[old], to_material=NAMES[new], x_over_L=float(q),
                          pair_weight_bounds_x_over_L=None, width_mm=None)
        if np.isfinite(left) and np.isfinite(right):
            transition.update(pair_weight_bounds_x_over_L=[float(left), float(right)],
                              width_mm=float((right-left)*thickness))
        transitions.append(transition)
    for_face = PPoly.from_spline((spline.t, controls[:, NAMES.index("AETB-12")], spline.k))
    return dict(sequence=[NAMES[m] for _, _, m in dominant], near_pure_fraction=float(near_pure),
                near_pure_regions=plateaus, transitions=transitions, AETB12_hot_face_weight=float(for_face(0.)))


# Integrate density and the spline basis over the insulation.
def quadrature(evaluator, x, order, *, subdivisions=1):
    variables = evaluator.variables
    controls = np.asarray(variables.weights(x))
    spans = np.unique(variables.spline.t)
    if subdivisions > 1:
        spans = sample_spans(spans, np.full(len(spans)-1, subdivisions))
    points, weights = span_quadrature(spans, order)
    basis = variables.spline(points)
    latent = (basis @ controls) @ variables.coordinates[0]
    mass = float(x[0])*variables.baseline_m[0]*np.dot(weights, np.asarray(evaluator.decoder.density(latent)))
    return float(mass), weights @ basis


# Calculate areal mass from the continuous density field.
def continuous_mass(evaluator, x):
    return quadrature(evaluator, x, 48)[0]


# Check mass convergence and integration accuracy on both grids.
def verify_quadrature(base, refined, x):
    exact = base.variables.spline.integrate(0., 1.)
    coarse, basis = quadrature(base, x, 48)
    for parts in (1, 2, 4):
        mass, basis = quadrature(base, x, 96, subdivisions=parts)
        difference = abs(mass-coarse)
        if difference <= 1e-9:
            break
        coarse = mass
    else:
        raise RuntimeError("Continuous density quadrature did not stabilize to 1e-9 kg/m^2")
    np.testing.assert_allclose(basis, exact, rtol=0., atol=2e-14)

    def check_grid(evaluator):
        v = evaluator.variables
        integral = v.widths @ np.asarray(v.basis)
        error = np.abs(integral/exact-1.)
        return dict(midpoint_integrals=integral.tolist(), relative_errors=error.tolist(),
                    max_relative_error=float(error.max()))

    analysis, verification = check_grid(base), check_grid(refined)
    adequate = verification["max_relative_error"] <= .005
    if not adequate:
        raise RuntimeError("Refined grid did not integrate every spline basis to the 0.5% relative audit target")
    return dict(mass_kg_m2=mass, mass_convergence_delta_kg_m2=difference, gauss_order=96, subdivisions=parts,
                exact_basis_integrals=exact.tolist(), gaussian_basis_integrals=basis.tolist(),
                optimization_grid=analysis, refined_grid=verification, refined_basis_target_relative=.005)


# Return the midpoint of each distinct knot span.
def bisect_spans(knots):
    edges = np.unique(knots)
    return (edges[:-1]+edges[1:])/2.


# Subdivide each knot span into the requested number of intervals.
def sample_spans(breaks, intervals):
    return np.r_[np.concatenate([np.linspace(a, b, n+1)[:-1]
                                  for a, b, n in zip(breaks[:-1], breaks[1:], intervals)]), breaks[-1]]


# Insert knots and check that the design and thermal response are unchanged.
def insert_warm_start(previous, evaluator, x, evaluation, points, record):
    old, new = previous.variables, evaluator.variables
    weights = np.asarray(old.weights(x))
    inserted = BSpline(old.spline.t, weights, DEGREE, extrapolate=False)
    for knot in bisect_spans(inserted.t):
        inserted = inserted.insert_knot(knot)
    np.testing.assert_array_equal(inserted.t, new.spline.t)
    np.testing.assert_allclose(inserted.c.sum(axis=1), 1., atol=1e-14, rtol=0.)
    if inserted.c.min() < -1e-14:
        raise RuntimeError("Knot insertion failed to preserve the weight simplex")
    warm = new.roundoff(new.pack(x[:1], np.maximum(0., inserted.c)))
    np.testing.assert_array_equal(warm[:1], x[:1])
    previous_field = old.spline(points) @ weights
    difference = new.spline(points) @ np.asarray(new.weights(warm)) - previous_field
    weight_error = float(np.max(np.abs(difference)))
    latent_error = float(np.max(np.abs(difference @ new.coordinates[0])))
    check = evaluator.evaluate(warm)
    mass_delta = (check.values[0]-evaluation.values[0])*evaluator.mass_scale
    peak_delta = float(check.history.temperature[:, -1].max()-evaluation.history.temperature[:, -1].max())
    history_error = np.max(np.abs(check.history.temperature-evaluation.history.temperature))
    np.testing.assert_allclose([weight_error, latent_error], 0., atol=2e-14, rtol=0.)
    np.testing.assert_allclose(mass_delta, 0., atol=1e-11, rtol=0.)
    np.testing.assert_allclose(history_error, 0., atol=2e-8, rtol=0.)
    record.update(weight_error=weight_error, latent_error=latent_error, mass_delta_kg_m2=float(mass_delta),
                  peak_delta_K=peak_delta, temperature_history_max_error_K=float(history_error))
    return warm


def compute_refinement_seed(case):
    """Use Example 3's discrete search only for the interface-seeded spline study."""
    from studies.example_03_layer_sequencing import run as sequencing

    discrete, parents = {}, []
    for n in range(1, 4):
        section = {}
        sequencing.discrete_scalability(sequencing.Study(count=n, case=case), section, parents, lambda: None)
        best = section["best"]
        if best is None:
            raise RuntimeError(f"No feasible discrete benchmark for N={n}")
        discrete[str(n)] = {"best": best}
        parents.extend(row["best"] for row in section["sequences"].values()
                       if row["best"] and row["best"]["thermal_feasible"] and row["best"]["geometry_feasible"])
    return dict(discrete=discrete, discretization=dict(time_segments_s=TIME_SEGMENTS),
                interface_locations_mm=np.cumsum(best["thickness_mm"])[:-1].tolist())


# Build successively finer splines on the same two analysis grids.
def refinement_grids(interfaces):
    knots = np.r_[np.zeros(DEGREE+1), interfaces, np.ones(DEGREE+1)]
    meshes = [knots]
    for _ in REFINEMENT_CONTROLS[1:]:
        previous = meshes[-1]
        meshes.append(np.sort(np.r_[previous, bisect_spans(previous)]))
    np.testing.assert_array_equal([len(t)-DEGREE-1 for t in meshes], REFINEMENT_CONTROLS)
    spans = np.unique(meshes[-1])
    subdivisions = np.maximum(MIN_CELLS_PER_SPAN, np.ceil(np.diff(spans)*ANALYSIS_CELLS).astype(int))
    common = sample_spans(spans, subdivisions)
    fine = sample_spans(spans, 2*subdivisions)
    samples = sample_spans(spans, np.full(len(spans)-1, 12))
    insertion_points = np.unique(np.r_[samples, (common[:-1]+common[1:])/2.])
    return meshes, common, fine, insertion_points


# Refine the spline using the material interfaces from Example 3.
def parameterization_refinement(case, seed):
    segments = seed["discretization"]["time_segments_s"]
    row = seed["discrete"]["3"]["best"]
    split = np.asarray(row["thickness_mm"])
    locations = np.asarray(seed["interface_locations_mm"])
    np.testing.assert_allclose(locations, split.cumsum()[:-1], rtol=0., atol=1e-12)
    interfaces = locations / split.sum()
    meshes, common, fine, insertion_points = refinement_grids(interfaces)
    options = dict(move_fraction=case[0]["move_fraction"], max_iterations=MAX_MMA_ITERATIONS,
                   step_tolerance=FEASIBILITY_TOLERANCE)
    stationarity_tolerance = case[0]["step_tolerance"]
    previous_best = None
    records = []
    for count, t in zip(REFINEMENT_CONTROLS, meshes):
        print(f"Spline refinement | {count} control points", flush=True)
        evaluator = make_evaluator(case, t, common, segments, time_factor=2)
        variables = evaluator.variables
        controls = initial_controls(variables.spline, interfaces, row["ids"])
        stage = dict(control_count=count, knots=t.tolist(), original_runs=[])
        if previous_best is None:
            starts = [(name, variables.pack([1.], w)) for name, w in controls]
            stage["initial_verification"] = check_gradients(evaluator, starts)
        else:
            previous, old_x, old_evaluation = previous_best
            stage["knot_insertion"] = {}
            warm = insert_warm_start(previous, evaluator, old_x, old_evaluation, insertion_points,
                                     record=stage["knot_insertion"])
            starts = [("Exact knot insertion", warm)]
            starts += [(controls[i][0], variables.pack([1.], controls[i][1])) for i in (1, 2, 4)]

        tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(count, FEASIBILITY_TOLERANCE)]
        best = None
        for label, start in starts:
            entry = {}
            result = run_start(evaluator, start, label, options, tolerances, stationarity_tolerance, record=entry)
            stage["original_runs"].append(entry)
            if result is not None and (best is None or result[0] < best[0]):
                best = (*result, label)
        if best is None:
            raise RuntimeError(f"No feasible design with {count} controls")
        _, x, evaluation, label = best
        state = numerical_state(evaluator, x, evaluation, stationarity_tolerance)
        evaluator.reset_evaluations()
        previous_best = evaluator, x, evaluation
        morphology = report_transitions(variables.spline, np.asarray(variables.weights(x)), state["thickness_mm"])
        refined = make_evaluator(case, t, fine, segments, time_factor=4)
        check = numerical_state(refined, x, refined.evaluate(x), stationarity_tolerance)
        np.testing.assert_array_equal(check["thickness_mm"], state["thickness_mm"])
        stage.update(optimization_grid=grid_record(evaluator, 2), refined_grid=grid_record(refined, 4),
                     best_start=label, best=dict(optimization=state, refined=check, profile=dict(morphology=morphology),
                                                 quadrature=verify_quadrature(evaluator, refined, x)))
        records.append(stage)
        print(f"  Best | {label} | {state['mass_kg_m2']:.8f} kg/m^2 | {state['rear_peak_K']:.8f} K", flush=True)
    return records


def projected_transition_bounds(spline, controls, beta, dominant):
    """Yield the normalized 10% and 90% crossings for each adjacent material pair."""
    derivative = spline.derivative()
    for (_, at, old), (_, _, new) in zip(dominant[:-1], dominant[1:]):
        bounds = []
        for level in (.1, .9):
            # A projected pair ratio level is equivalent to a cubic raw-weight equation.
            coefficients = controls[:, new] - (level/(1.-level))**(1./beta)*controls[:, old]
            roots = spline_roots(spline, coefficients)
            roots = roots[((spline(roots) @ (controls[:, old]+controls[:, new])) > 0.) &
                          ((derivative(roots) @ coefficients) > 0.)]
            bounds.append(roots[roots < at].max(initial=-np.inf) if level < .5 else
                          roots[roots > at].min(initial=np.inf))
        yield bounds


# Measure interface positions, transition widths and the nearly pure thickness fraction.
def projected_morphology(spline, controls, beta, length):
    dominant = dominant_regions(spline, controls)
    crossings = [region[1] for region in dominant[:-1]]
    widths = [float((hi-lo)*length) if np.isfinite([lo, hi]).all() else None
              for lo, hi in projected_transition_bounds(spline, controls, beta, dominant)]

    # Include material interfaces when locating the 95% weight crossings.
    critical = [spline.t, crossings]
    for _, _, material in dominant:
        for other in range(len(NAMES)):
            if other == material:
                continue
            for ratio in (1./19., 1./(19.*(len(NAMES)-1))):
                critical.append(spline_roots(spline, controls[:, other]-ratio**(1./beta)*controls[:, material]))

    def pure_level(s):
        # Use the same operation order for scalar and vector inputs.
        local_weights = np.einsum("...j,jm->...m", spline(s), controls)
        return power_projection(local_weights, beta).max(axis=-1)-.95

    def pure_integral(samples):
        spans = np.unique(spline.t)
        locations = np.unique(np.r_[sample_spans(spans, np.full(len(spans)-1, samples)), *critical])
        values = pure_level(locations)
        roots = [brentq(pure_level, locations[i], locations[i+1], xtol=1e-14)
                 for i in np.flatnonzero(values[:-1]*values[1:] < 0.)]
        edges = np.unique(np.r_[0., locations[values == 0.], roots, 1.])
        return float(np.diff(edges) @ (pure_level((edges[:-1]+edges[1:])/2.) >= 0.))

    pure = pure_integral(192)
    np.testing.assert_allclose(pure, pure_integral(384), rtol=0., atol=1e-10)
    return dominant, np.asarray(crossings)*length, widths, pure


# Replace the results file after writing the new data.
def save_result(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def quick_identity(case, output):
    """Check that beta=1 preserves mass and temperature."""
    knots = np.r_[np.zeros(DEGREE), np.linspace(0., 1., 13), np.ones(DEGREE)]
    weights = np.random.default_rng(2026).dirichlet(np.full(len(NAMES), 2.), size=15)
    base = make_evaluator(case, knots, BASE_CELLS, TIME_SEGMENTS)
    projected = make_evaluator(case, knots, BASE_CELLS, TIME_SEGMENTS, beta=1)
    x = base.variables.pack([1.], weights)
    original, identity = base.evaluate(x), projected.evaluate(x)
    np.testing.assert_allclose(original.history.temperature, identity.history.temperature, atol=1e-9, rtol=0.)
    mass = continuous_mass(base, x)
    np.testing.assert_allclose(projected.areal_mass(x), mass, atol=1e-9, rtol=0.)
    save_result(output, dict(quick_identity=dict(beta=1, seed=2026, mass_kg_m2=mass,
                                                rear_peak_K=response_metrics(base, x, original)[2])))
    print("Uniform knots | beta=1 identity passed", flush=True)


# Run spline refinement followed by the grayness study.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="Check the projection at beta=1")
    modes.add_argument("--parameterization-refinement", action="store_true", help="Run only spline refinement")
    parser.add_argument("--refinement-seed", type=Path, help="Reuse the discrete designs from Example 3")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    output = output_directory(args.output, TASK)
    output.mkdir(parents=True, exist_ok=True)
    result = output / "results.json"
    case = load_case()
    if args.quick:
        quick_identity(case, result)
        return

    if result.exists():
        raise FileExistsError(f"{result} exists. Choose a fresh output directory.")
    if args.refinement_seed:
        seed = json.loads(args.refinement_seed.read_text(encoding="utf-8"))
    else:
        seed = compute_refinement_seed(case)
        save_result(output / "refinement_seed.json", seed)

    stages = parameterization_refinement(case, seed)
    save_result(result, dict(material_order=list(NAMES), parameterization_refinement=stages))
    if not args.parameterization_refinement:
        from .grayness import run as run_grayness

        run_grayness(output / "grayness" / "results.json", case=case)


if __name__ == "__main__":
    main()
