"""Explore spline-graded insulation with `python -m studies.example_04_graded_insulation.run`."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline, PPoly
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize

from cvae_tps.optimization.layered_insulation import (
    CAP, GEOMETRY_TOLERANCE_MM, NAMES, SETTINGS, THERMAL_TOLERANCE_K, PeakEvaluator,
    load_case, thermal_status,
)
from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.paths import output_directory
from cvae_tps.thermal.cvae_enthalpy import CVAEDesign, CVAEEnthalpy1D
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, _stationarity, minimize_mma
from cvae_tps.thermal.packed_materials import value_and_slope
from cvae_tps.optimization.tps_optimization import LayerVariables, RejectedDesign, check_centered_gradients


CONTROL_COUNT = 6
DEGREE = 3
BASE_CELLS = 30
REFINEMENT_CONTROLS = (6, 9, 15)
ANALYSIS_CELLS = 120
MIN_CELLS_PER_SPAN = 6
SEED = 42
MAX_MMA_ITERATIONS = 80
RESUME_MMA_ITERATIONS = 120
SQP_ITERATIONS = 100
TASK = "example_04_graded_insulation"
TIME_SEGMENTS = ((180, 1), (3600, 5))
ENVELOPE_RTOL = 1e-7
PROJECTION_BETAS = (1, 2, 4, 8, 16, 32)
CLUSTERED = "Hot-face clustered (s^1.8)"


class GradedVariables(LayerVariables):
    """One physical thickness and a simplex block for each spline control."""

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

    def design(self, x):
        control_weights = jnp.stack(self.weights(x))
        latent = (self.basis @ control_weights) @ self.coordinates[0]
        thickness = (x[0] * self.baseline_m[0]) * self.widths
        return CVAEDesign(latent, thickness)


def power_projection(weights, beta):
    # The linear numerator also gives the exact beta=1 derivative at zero.
    powered = weights if beta == 1 else weights**beta
    return powered / powered.sum(axis=-1, keepdims=True)


def span_quadrature(edges, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    middle, half = (edges[:-1]+edges[1:])/2., np.diff(edges)/2.
    return (middle[:, None]+half[:, None]*nodes).ravel(), (half[:, None]*weights).ravel()


class ProjectedGradedVariables(GradedVariables):
    def __init__(self, sites, baseline_m, knots, cells, beta):
        super().__init__(sites, baseline_m, knots, cells)
        self.beta = beta
        edges = np.unique(np.r_[self.edges, self.spline.t])
        points, self.integration_weights = span_quadrature(edges, 8)
        self.integration_basis = jnp.asarray(self.spline(points))

    def latent(self, x, basis):
        return power_projection(basis @ jnp.stack(self.weights(x)), self.beta) @ self.coordinates[0]

    def design(self, x):
        return CVAEDesign(self.latent(x, self.basis), (x[0]*self.baseline_m[0])*self.widths)

    def integrated_mass(self, decoder, x):
        density = decoder.density(self.latent(x, self.integration_basis))
        return (x[0]*self.baseline_m[0]) * (self.integration_weights @ density)


class ProjectedPeakEvaluator(PeakEvaluator):
    """Use continuous density quadrature and the original packed thermal response."""

    def _set_response(self, prepare, mass, thermal):
        def prepare_both(x):
            return prepare(x), self.variables.integrated_mass(self.decoder, x)/self.mass_scale

        super()._set_response(prepare_both, lambda result: result[1], lambda result, flux: thermal(result[0], flux))

    def areal_mass(self, x):
        return float(self.variables.integrated_mass(self.decoder, x))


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
    # Match baseline stack's original 60 insulation elements on the 30-cell optimization grid.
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

    # Fit the benchmark steps with convex controls and preserve the two exposed anchor values.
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


def response_metrics(evaluator, x, evaluation):
    rear = np.asarray(evaluation.history.temperature[:, -1])
    peak_index = rear.argmax()
    return (float(evaluation.values[0])*evaluator.mass_scale,
            float(x[0])*evaluator.variables.baseline_m[0]*1000.,
            float(rear[peak_index]), evaluator.times[peak_index])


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


def grid_record(evaluator, time_factor):
    return dict(edges_x_over_L=evaluator.variables.edges.tolist(), time_factor=time_factor,
                nodes=int(evaluator.stack.mesh.num_nodes), time_steps=len(evaluator.times)-1,
                elements_per_cell=2)


def verify(evaluator, starts, *, original_grid=True):
    x = starts[0][1]
    mass, thickness, peak, _ = response_metrics(evaluator, x, evaluator.evaluate(x))
    np.testing.assert_allclose(mass, evaluator.mass_scale, rtol=0., atol=2e-12)
    if original_grid:
        np.testing.assert_allclose(peak, CAP, rtol=0., atol=THERMAL_TOLERANCE_K)
    print(f"Homogeneous LI-900 check  {thickness:.9f} mm | {mass:.12f} kg/m^2 | rear peak "
          f"{peak:.12f} K ({peak-CAP:+.3e} K vs Example 3)", flush=True)
    interior = starts[-1][1].copy()
    interior[0] = .96
    exact, centered, passed = check_centered_gradients(evaluator, interior, step=2e-5, atol=5e-7, rtol=4e-4)
    error = np.max(np.abs(exact[:2] - centered[:2]), axis=1)
    print(f"Centered differences  all {len(interior)} normalized variables | "
          f"max mass sensitivity error {error[0]*evaluator.mass_scale:.3e} kg/m^2 | "
          f"max peak sensitivity error {error[1]*CAP:.3e} K | pass={passed.all()}", flush=True)
    if not passed.all():
        raise RuntimeError(f"Gradient check failed at rows and columns {np.argwhere(~passed).tolist()}")
    return dict(homogeneous_mass_kg_m2=mass, homogeneous_thickness_mm=thickness, homogeneous_peak_K=peak,
                gradient_variables=len(interior), step=2e-5, max_normalized_gradient_error=error.tolist(),
                gradients_passed=bool(passed.all()))


def run_start(evaluator, x, label, options, tolerances, stationarity_tolerance, *, show_controls=True, record=None):
    evaluator.reset_evaluations()
    start = x.copy()
    started = perf_counter()
    print(f"\nStart | {label}", flush=True)
    initial = evaluator.evaluate(x)
    before_mass, _, before_peak, _ = response_metrics(evaluator, x, initial)
    print(f"  Initial mass {before_mass:.9f} kg/m^2 | rear {before_peak:.9f} K", flush=True)
    result = minimize_mma(evaluator, x, feasibility_tolerance=tolerances, **options)
    elapsed = perf_counter() - started
    candidates = [(values[0], i, candidate) for i, (candidate, values) in enumerate(result.iterates)
                  if np.all(values[1:] <= tolerances)]
    best = min(candidates, key=lambda row: row[0], default=None)
    x = result.x if best is None else best[2]
    evaluation = evaluator.evaluate(x, sensitivities=True)
    mass, thickness, peak, tpeak = response_metrics(evaluator, x, evaluation)
    thermal_ok = thermal_status(peak) != "infeasible"
    variables = evaluator.variables
    geometry_ok = (np.all(variables.linear_constraints(x) <= FEASIBILITY_TOLERANCE)
                   and np.all(x >= variables.lower - FEASIBILITY_TOLERANCE)
                   and np.all(x <= variables.upper + FEASIBILITY_TOLERANCE))
    feasible = thermal_ok and geometry_ok
    print(f"  MMA {result.nit} iterations, {elapsed:.2f} s, converged={result.success} | {result.message} | "
          f"{evaluator.solves} forwards, {evaluator.adjoints} adjoints")
    print(f"  {'Best feasible accepted iterate ' + str(best[1]) if best else 'Terminal design'} | "
          f"{thickness:.9f} mm | {mass:.9f} kg/m^2 | rear {peak:.11f} K at {tpeak:g} s, "
          f"thermal feasible={thermal_ok}, geometry feasible={geometry_ok}")
    if feasible:
        lo, hi = variables.lower, variables.upper
        residual = max(0., _stationarity(x, evaluation, lo, hi, hi-lo, FEASIBILITY_TOLERANCE))
        print(f"  Stationarity residual {residual:.6e} (pass={residual <= stationarity_tolerance})")
    else:
        print("  Stationarity n/a (infeasible)")
    if show_controls:
        for i, weights in enumerate(variables.weights(x), 1):
            print(f"    Control {i} weights {np.array2string(np.asarray(weights), precision=9, max_line_width=120)}")
    if record is not None:
        record.update(label=label, initial_variables=start.tolist(), initial_mass_kg_m2=before_mass,
                      initial_rear_peak_K=before_peak, iterations=result.nit, mma_converged=bool(result.success),
                      stop_reason=result.message, seconds=elapsed, forwards=evaluator.solves, adjoints=evaluator.adjoints,
                      reported=dict(numerical_state(evaluator, x, evaluation, stationarity_tolerance),
                                    iteration=None if best is None else best[1]),
                      terminal=numerical_state(evaluator, result.x, evaluator.evaluate(result.x, sensitivities=True),
                                               stationarity_tolerance))
        record["lightest_stationary"] = None
        for _, i, candidate in sorted(candidates, key=lambda row: row[0]):
            checked = numerical_state(evaluator, candidate, evaluator.evaluate(candidate, sensitivities=True),
                                      stationarity_tolerance)
            if checked["stationary"]:
                record["lightest_stationary"] = dict(checked, iteration=i)
                break
    return (mass, x.copy(), evaluation) if feasible else None


def property_values(k, cp, density):
    k, cp = np.asarray(k), np.asarray(cp)
    return np.stack((k, cp, k/(density*cp)), axis=-1)


def spline_roots(spline, coefficients, level=0.):
    polynomial = PPoly.from_spline((spline.t, coefficients, spline.k))
    roots = polynomial.solve(level, discontinuity=False, extrapolate=False)
    return roots[np.isfinite(roots) & (roots > 0.) & (roots < 1.)]


def profile_regions(edges, select):
    edges = np.unique(np.r_[0., edges, 1.])
    edges = edges[np.r_[True, np.diff(edges) > 1e-12]]
    edges[-1] = 1.
    labels = select((edges[:-1] + edges[1:]) / 2.)
    breaks = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [(edges[a], edges[b], labels[a]) for a, b in zip(breaks[:-1], breaks[1:])]


def dominant_regions(spline, controls):
    equality = [spline_roots(spline, controls[:, i]-controls[:, j])
                for i in range(len(NAMES)) for j in range(i)]
    return profile_regions(np.r_[spline.t, np.concatenate(equality)], lambda s: (spline(s) @ controls).argmax(axis=1))


def report_transitions(spline, controls, thickness):
    """Locate plateaus and material crossovers from the piecewise cubic polynomials."""
    weight_levels = np.concatenate([spline_roots(spline, w, .95) for w in controls.T])

    def plateaus(s):
        w = spline(s) @ controls
        return np.where(w.max(axis=1) >= .95, w.argmax(axis=1), -1)

    regions = profile_regions(weight_levels, plateaus)
    near_anchor = sum(b-a for a, b, material in regions if material >= 0)
    plateaus = [dict(material=NAMES[m], bounds_x_over_L=[float(a), float(b)], width_mm=float((b-a)*thickness))
                for a, b, m in regions if m >= 0]
    print(f"\n  Near-anchor thickness fraction (at least 95% one catalog weight) {100.*near_anchor:.4f}%")
    for a, b, material in regions:
        if material >= 0:
            print(f"    {NAMES[material]} plateau x/L {a:.6f} to {b:.6f} ({(b-a)*thickness:.5f} mm)")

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
        print(f"    Dominant weight {NAMES[old]} to {NAMES[new]} at x/L={q:.6f}", end="")
        if np.isfinite(left) and np.isfinite(right):
            transition.update(pair_weight_bounds_x_over_L=[float(left), float(right)],
                              width_mm=float((right-left)*thickness))
            print(f" | 10-90% pair-weight interval {left:.6f} to {right:.6f}, "
                  f"width {right-left:.6f} L ({(right-left)*thickness:.5f} mm)")
        else:
            print(" | 10-90% pair-weight interval incomplete within the insulation")
        transitions.append(transition)
    if len(dominant) == 1:
        print(f"    {NAMES[dominant[0][2]]} remains dominant through the insulation")

    for_face = PPoly.from_spline((spline.t, controls[:, NAMES.index("AETB-12")], spline.k))
    extrema = for_face.derivative().roots(discontinuity=False, extrapolate=False)
    early = np.r_[0., .1, extrema[(extrema > 0.) & (extrema < .1)]]
    maximum = early[for_face(early).argmax()]
    print(f"    AETB-12 at hot face {100.*for_face(0.):.4f}%; peak in first 10% "
          f"{100.*for_face(maximum):.4f}% at x/L={maximum:.6f}")
    return dict(sequence=[NAMES[m] for _, _, m in dominant], near_pure_fraction=float(near_anchor),
                near_pure_regions=plateaus, transitions=transitions, AETB12_hot_face_weight=float(for_face(0.)))


def audit_distribution(evaluator, x, evaluation, eligible, *, profile_points=None, envelope_points=None, record=False):
    variables, stack, decoder = evaluator.variables, evaluator.stack, evaluator.decoder
    cells = len(variables.midpoints)
    controls = np.asarray(variables.weights(x))
    coordinates = variables.coordinates[0]
    layers = np.arange(1, cells + 1)
    bounds = evaluation.layer_extrema_K[layers]
    catalog_rho = np.array([m.density for m in eligible])
    mids = variables.midpoints
    samples = mids if profile_points is None else profile_points
    sampled_weights = variables.spline(samples) @ controls
    latent = sampled_weights @ coordinates
    rho = np.asarray(decoder.density(latent))
    distance = np.linalg.norm(latent[:, None, :] - coordinates, axis=-1).min(axis=1)
    score = np.exp(-.5*(distance/decoder.bandwidth)**2)
    references = np.array([300., 700., 1100.])
    print(f"\nBest feasible design | {len(samples)} profile samples (hot face to rear)", flush=True)
    print("  x/L   latent coordinates               material weights                        P         rho [kg/m^3]")
    for s, z, w, p, density in zip(samples, latent, sampled_weights, score, rho):
        print(f"  {s:.4f}  {np.array2string(z, precision=6, floatmode='fixed'):<32} "
              f"{np.array2string(w, precision=6, floatmode='fixed'):<40} {p:9.6f} {density:11.6f}")

    if profile_points is None:
        design = variables.design(x)
        layer_ids = jnp.asarray(layers)
        prepared = stack._prepare(stack.design._replace(
            latent=stack.design.latent.at[layer_ids].set(design.latent),
            thickness=stack.design.thickness.at[layer_ids].set(design.thickness),
        ))
        print("\n  x/L   Tmax [K] | k [W/(m K)], cp [J/(kg K)], diffusivity [m^2/s] at 300 / 700 / 1100 K")
        for s, layer, (_, hi) in zip(mids, layers, bounds):
            material, _, _ = stack._layer_properties(layer, prepared)
            values = property_values(material.conductivity(references), material.heat_capacity(references), material.density)
            columns = " | ".join(" ".join(f"{value:.7g}" for value in group) for group in values.T)
            print(f"  {s:.4f} {hi:9.3f} | {columns}")

    extra = np.linspace(0., 1., 121) if envelope_points is None else envelope_points
    spatial = np.unique(np.r_[extra, mids, samples, variables.spline.t])
    profile = variables.spline(spatial) @ controls
    morphology = report_transitions(variables.spline, controls, float(x[0])*variables.baseline_m[0]*1000.)

    lo, hi = decoder.bounds
    temperatures = np.unique(np.r_[np.linspace(lo, hi, int(np.ceil(hi-lo))+1), bounds.ravel(), references])
    t = jnp.asarray(temperatures)
    catalog = np.stack([property_values(m.conductivity(t), m.heat_capacity(t), m.density) for m in eligible])
    lower, upper = catalog.min(axis=0), catalog.max(axis=0)
    k_law = stack.catalog_conductivity[1]
    h_law = stack.catalog_enthalpy[1]

    @jax.jit
    def laws(z):
        rbf = decoder.weights(z)
        density = decoder.density(z, weights=rbf)
        direct = decoder.thermal(z, t, weights=rbf)

        def projected(table):
            coeff = table.prepare(z, rbf)
            return value_and_slope(lambda temperature: table.evaluate(coeff, temperature), t)[1]

        return density, jnp.stack((projected(k_law), projected(h_law)), axis=-1), direct

    density, projected, direct = map(np.asarray, zip(*(laws(z) for z in profile @ coordinates)))
    fitted = property_values(projected[..., 0], projected[..., 1], density[:, None])
    native = property_values(direct[..., 0], direct[..., 1], density[:, None])
    if not np.all(np.isfinite(fitted) & np.isfinite(native) & (fitted > 0.) & (native > 0.)):
        raise RuntimeError("Graded distribution contains invalid properties on its common support")
    drift = np.max(np.abs(fitted/native - 1.), axis=(0, 1))
    print(f"\n  Envelope audit | {len(spatial)} spatial points, temperature spacing <=1 K, "
          f"relative threshold {ENVELOPE_RTOL:g}")
    print(f"    Density {density.min():.7f} to {density.max():.7f} kg/m^3, "
          f"catalog {catalog_rho.min():.7f} to {catalog_rho.max():.7f} kg/m^3")
    envelope = dict(density_range_kg_m3=[float(density.min()), float(density.max())],
                    source_density_range_kg_m3=[float(catalog_rho.min()), float(catalog_rho.max())],
                    excursions=[], projection_relative_error=drift.tolist(), relative_threshold=ENVELOPE_RTOL,
                    temperatures_K=[float(temperatures[0]), float(temperatures[-1])], temperature_max_step_K=1.)
    for label, deviation in (("below", 1.-density/catalog_rho.min()), ("above", density/catalog_rho.max()-1.)):
        i = deviation.argmax()
        if deviation[i] > ENVELOPE_RTOL:
            print(f"    Density {100.*deviation[i]:.5f}% {label} envelope at x/L={spatial[i]:.5f}")
            envelope["excursions"].append(dict(property="density", domain="all positions", direction=label,
                                                relative=float(deviation[i]), x_over_L=float(spatial[i])))
    mid_idx = np.searchsorted(spatial, mids)
    operating = (temperatures[None, :] >= bounds[:, :1]) & (temperatures[None, :] <= bounds[:, 1:])
    for j, prop in enumerate(("k", "cp", "diffusivity")):
        for label, s, values, mask in (("full support", spatial, fitted[..., j], True),
                                        ("experienced at midpoints", mids, fitted[mid_idx, :, j], operating)):
            departures = []
            for direction, delta in (("below", 1.-values/lower[:, j]), ("above", values/upper[:, j]-1.)):
                delta = np.where(mask, delta, -np.inf)
                i, k = np.unravel_index(delta.argmax(), delta.shape)
                if delta[i, k] > ENVELOPE_RTOL:
                    departures.append(f"{100.*delta[i, k]:.5f}% {direction} at x/L={s[i]:.5f}, {temperatures[k]:.2f} K")
                    envelope["excursions"].append(dict(property=prop, domain=label, direction=direction,
                                                        relative=float(delta[i, k]), x_over_L=float(s[i]),
                                                        temperature_K=float(temperatures[k])))
            print(f"    {prop:<11} {label:<24} " + (", ".join(departures) or "within database envelope"))
        print(f"      Max relative difference from direct RBF curve {drift[j]:.3e}")
    if record:
        fields = fitted[np.searchsorted(spatial, samples)][:, np.searchsorted(temperatures, references), :]
        return dict(x_over_L=samples.tolist(), weights=sampled_weights.tolist(), latent=latent.tolist(),
                    density_kg_m3=rho.tolist(), existence_score=score.tolist(), temperatures_K=references.tolist(),
                    conductivity_W_mK=fields[..., 0].tolist(), cp_J_kgK=fields[..., 1].tolist(),
                    diffusivity_m2_s=fields[..., 2].tolist(), morphology=morphology, property_envelope=envelope)


def quadrature(evaluator, x, order, *, subdivisions=1):
    variables = evaluator.variables
    controls = np.asarray(variables.weights(x))
    # Independently integrate the continuous density across each polynomial span.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    spans = np.unique(variables.spline.t)
    if subdivisions > 1:
        spans = sample_spans(spans, np.full(len(spans)-1, subdivisions))
    mid, half = (spans[:-1] + spans[1:])/2., np.diff(spans)/2.
    points = (mid[:, None] + half[:, None]*nodes).ravel()
    basis = variables.spline(points)
    latent = (basis @ controls) @ variables.coordinates[0]
    weights = (half[:, None]*weights).ravel()
    mass = float(x[0])*variables.baseline_m[0]*np.dot(weights, np.asarray(evaluator.decoder.density(latent)))
    return float(mass), weights @ basis


def continuous_mass(evaluator, x):
    return quadrature(evaluator, x, 48)[0]


def verify_quadrature(base, refined, x, base_mass, refined_mass):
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
    print(f"  Quadrature  {mass:.12f} kg/m^2 | density convergence delta {difference:.3e} kg/m^2 "
          f"| mass midpoint errors {base_mass-mass:+.3e} (optimization), {refined_mass-mass:+.3e} (refined)")
    print(f"  Every basis integral checked | max midpoint relative error {analysis['max_relative_error']:.5%} "
          f"(optimization), {verification['max_relative_error']:.5%} (refined; target <=0.5%, pass={adequate})", flush=True)
    if not adequate:
        raise RuntimeError("Refined grid did not integrate every spline basis to the 0.5% relative audit target")
    return dict(mass_kg_m2=mass, mass_convergence_delta_kg_m2=difference, gauss_order=96, subdivisions=parts,
                exact_basis_integrals=exact.tolist(), gaussian_basis_integrals=basis.tolist(),
                optimization_grid=analysis, refined_grid=verification, refined_basis_target_relative=.005)


def refine(case, knots, segments, x, base, evaluation):
    base_mass, thickness, base_peak, _ = response_metrics(base, x, evaluation)
    reference = continuous_mass(base, x)
    print("\nBest design reevaluated at the same control points and physical thickness", flush=True)
    print(f"  Continuous density quadrature reference {reference:.10f} kg/m^2 | "
          f"30-cell midpoint error {base_mass-reference:+.7e} kg/m^2", flush=True)
    previous_mass, previous_peak = base_mass, base_peak
    for cells, time_factor in ((60, 2), (120, 4)):
        evaluator = make_evaluator(case, knots, cells, segments, time_factor)
        result = evaluator.evaluate(x)
        mass, length, peak, tpeak = response_metrics(evaluator, x, result)
        np.testing.assert_allclose(length, thickness, rtol=0., atol=1e-12)
        print(f"  {cells} cells | {evaluator.stack.mesh.num_nodes} nodes, {len(evaluator.times)-1} steps | "
              f"{mass:.10f} kg/m^2, rear {peak:.10f} K at {tpeak:g} s | {thermal_status(peak)}", flush=True)
        print(f"    Change vs preceding grid {mass-previous_mass:+.7e} kg/m^2, "
              f"{peak-previous_peak:+.7e} K | peak minus exact cap {peak-CAP:+.7e} K | "
              f"mass vs quadrature {mass-reference:+.7e} kg/m^2", flush=True)
        previous_mass, previous_peak = mass, peak


def bisect_spans(knots):
    edges = np.unique(knots)
    return (edges[:-1]+edges[1:])/2.


def sample_spans(breaks, intervals):
    return np.r_[np.concatenate([np.linspace(a, b, n+1)[:-1]
                                  for a, b, n in zip(breaks[:-1], breaks[1:], intervals)]), breaks[-1]]


def insert_warm_start(previous, evaluator, x, evaluation, points, *, record=None):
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
    print(f"  Exact insertion {old.simplex_count} to {new.simplex_count} controls | "
          f"max field errors weight {weight_error:.3e}, latent {latent_error:.3e} | "
          f"mass delta {mass_delta:+.3e} kg/m^2, peak delta {peak_delta:+.3e} K, "
          f"max temperature history error {history_error:.3e} K", flush=True)
    np.testing.assert_allclose([weight_error, latent_error], 0., atol=2e-14, rtol=0.)
    np.testing.assert_allclose(mass_delta, 0., atol=1e-11, rtol=0.)
    np.testing.assert_allclose(history_error, 0., atol=2e-8, rtol=0.)
    if record is not None:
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


def parameterization_refinement(case, archive, knots, interfaces, *, records=None):
    segments = archive["discretization"]["time_segments_s"]
    row = archive["discrete"]["3"]["best"]
    benchmarks = [(f"{label} benchmark", archive["discrete"][str(i)]["best"]["insulation_mass"])
                  for i, label in enumerate(("Homogeneous LI-900", "Two-region", "Three-region"), 1)]
    meshes = [knots]
    for _ in REFINEMENT_CONTROLS[1:]:
        previous = meshes[-1]
        meshes.append(np.sort(np.r_[previous, bisect_spans(previous)]))
    np.testing.assert_array_equal([len(t)-DEGREE-1 for t in meshes], REFINEMENT_CONTROLS)
    spans = np.unique(meshes[-1])
    subdivisions = np.maximum(MIN_CELLS_PER_SPAN, np.ceil(np.diff(spans)*ANALYSIS_CELLS).astype(int))
    common = sample_spans(spans, subdivisions)
    fine = sample_spans(spans, 2*subdivisions)
    profile = sample_spans(spans, np.full(len(spans)-1, 4))
    envelope = sample_spans(spans, np.full(len(spans)-1, 12))
    insertion_points = np.unique(np.r_[envelope, (common[:-1]+common[1:])/2.])
    options = dict(move_fraction=case[0]["move_fraction"], max_iterations=MAX_MMA_ITERATIONS,
                   step_tolerance=FEASIBILITY_TOLERANCE)
    stationarity_tolerance = case[0]["step_tolerance"]
    print("Example 4 | spline design-space refinement | baseline stack benchmark | P_min=0", flush=True)
    print(f"  Weight order {', '.join(NAMES)} | rear cap {CAP:.17g} K | total thickness 1 to 25 mm")
    print(f"  Common grids for all counts  {len(common)-1} cells (2x time), {len(fine)-1} cells (4x time)")
    print(f"  Analysis cells per finest knot span {subdivisions.tolist()} | "
          f"widths {np.diff(common).min():.6f} to {np.diff(common).max():.6f} L")
    print(f"  MMA maximum {MAX_MMA_ITERATIONS} iterations per start | "
          f"stationarity audit tolerance {stationarity_tolerance:g}", flush=True)

    previous_best = None
    summary = []
    for count, t in zip(REFINEMENT_CONTROLS, meshes):
        print(f"\n{count} cubic controls | knots {np.unique(t).tolist()} (clamped ends)", flush=True)
        evaluator = make_evaluator(case, t, common, segments, time_factor=2)
        variables = evaluator.variables
        controls = initial_controls(variables.spline, interfaces, row["ids"])
        stage = dict(control_count=count, knots=t.tolist(), original_runs=[])
        if previous_best is None:
            starts = [(name, variables.pack([1.], w)) for name, w in controls]
            stage["initial_verification"] = verify(evaluator, starts, original_grid=False)
        else:
            previous, old_x, old_evaluation = previous_best
            stage["knot_insertion"] = {}
            warm = insert_warm_start(previous, evaluator, old_x, old_evaluation, insertion_points,
                                     record=stage["knot_insertion"])
            starts = [("Exact knot insertion", warm)]
            starts += [(controls[i][0], variables.pack([1.], controls[i][1])) for i in (1, 2, 4)]

        tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(count, FEASIBILITY_TOLERANCE)]
        best = None
        forwards = adjoints = 0
        started = perf_counter()
        for label, seed in starts:
            entry = {} if records is not None else None
            result = run_start(evaluator, seed, label, options, tolerances, stationarity_tolerance,
                               show_controls=False, record=entry)
            if entry is not None:
                stage["original_runs"].append(entry)
            forwards += evaluator.solves
            adjoints += evaluator.adjoints
            if result is not None and (best is None or result[0] < best[0]):
                best = (*result, label)
        if best is None:
            raise RuntimeError(f"No feasible design with {count} controls")
        mass, x, evaluation, label = best
        mass, length, peak, tpeak = response_metrics(evaluator, x, evaluation)
        lo, hi = variables.lower, variables.upper
        residual = max(0., _stationarity(x, evaluation, lo, hi, hi-lo, FEASIBILITY_TOLERANCE))
        print(f"\n  Best of {len(starts)} starts | {label} | {mass:.10f} kg/m^2 | {length:.8f} mm | "
              f"rear {peak:.11f} K at {tpeak:g} s | stationarity {residual:.4e} "
              f"(pass={residual <= stationarity_tolerance})", flush=True)
        print(f"  Total search {forwards} forwards, {adjoints} adjoints, {perf_counter()-started:.2f} s", flush=True)
        for name, reference in benchmarks:
            print(f"    Mass vs {name:<27} {mass-reference:+.9f} kg/m^2 ({100.*(mass/reference-1.):+.6f}%)")
        for i, w in enumerate(variables.weights(x), 1):
            print(f"    Control {i:2d} weights {np.array2string(np.asarray(w), precision=9, max_line_width=120)}")
        evaluator.reset_evaluations()
        previous_best = evaluator, x, evaluation
        distribution = audit_distribution(evaluator, x, evaluation, case[3], profile_points=profile,
                                          envelope_points=envelope, record=records is not None)

        refined = make_evaluator(case, t, fine, segments, time_factor=4)
        refined_evaluation = refined.evaluate(x)
        fine_mass, fine_length, fine_peak, fine_tpeak = response_metrics(refined, x, refined_evaluation)
        np.testing.assert_array_equal(fine_length, length)
        reference = continuous_mass(evaluator, x)
        print(f"\n  Refined recheck at the same controls and thickness | {fine_mass:.10f} kg/m^2 | "
              f"rear {fine_peak:.11f} K at {fine_tpeak:g} s | {thermal_status(fine_peak)}", flush=True)
        print(f"    Fine minus analysis grid  {fine_mass-mass:+.7e} kg/m^2, {fine_peak-peak:+.7e} K | "
              f"continuous-density mass {reference:.10f} kg/m^2", flush=True)
        summary.append((count, mass, fine_mass, reference, peak, fine_peak))
        if records is not None:
            stage.update(optimization_grid=grid_record(evaluator, 2), refined_grid=grid_record(refined, 4),
                         best_start=label, best=dict(optimization=numerical_state(evaluator, x, evaluation,
                                                                                 stationarity_tolerance),
                                                     refined=numerical_state(refined, x, refined_evaluation,
                                                                             stationarity_tolerance),
                                                     profile=distribution,
                                                     quadrature=verify_quadrature(evaluator, refined, x, mass, fine_mass)))
            records.append(stage)

    print("\nDesign freedom versus analysis discretization | same pair of grids for all counts")
    print("  Count    Analysis mass   Refined mass   Continuous mass    Analysis peak    Refined peak")
    for count, mass, fine_mass, reference, peak, fine_peak in summary:
        print(f"  {count:5d} {mass:16.10f} {fine_mass:14.10f} {reference:17.10f} "
              f"{peak:16.9f} {fine_peak:15.9f}")
    for a, b in zip(summary[:-1], summary[1:]):
        print(f"  {a[0]} to {b[0]} controls mass changes  analysis {b[1]-a[1]:+.7e}, "
              f"refined {b[2]-a[2]:+.7e}, quadrature {b[3]-a[3]:+.7e} kg/m^2 | "
              f"change in difference from grid refinement {(b[2]-a[2])-(b[1]-a[1]):+.3e} kg/m^2")


def explain_six_controls(case, segments, discrete, options, stationarity_tolerance, *, record=None):
    """Reproduce the historical six-control grid change separately from the blind starts."""
    split = np.asarray(discrete["thickness_mm"])
    interfaces = split.cumsum()[:-1] / split.sum()
    knots = np.r_[np.zeros(DEGREE+1), interfaces, np.ones(DEGREE+1)]
    spans = np.unique(knots)
    for _ in REFINEMENT_CONTROLS[1:]:
        spans = np.sort(np.r_[spans, bisect_spans(spans)])
    subdivisions = np.maximum(MIN_CELLS_PER_SPAN, np.ceil(np.diff(spans)*ANALYSIS_CELLS).astype(int))
    original = make_evaluator(case, knots, BASE_CELLS, segments)
    common = make_evaluator(case, knots, sample_spans(spans, subdivisions), segments, time_factor=2)
    controls = np.tile(np.eye(len(NAMES))[0], (CONTROL_COUNT, 1))
    tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(CONTROL_COUNT, FEASIBILITY_TOLERANCE)]
    grid_names = ("original 30-cell grid", "later common grid")
    grids = (original, common)
    solutions = []
    if record is not None:
        record.update(knots=knots.tolist(), grids=[grid_record(original, 1), grid_record(common, 2)],
                      runs=[], cross_evaluations=[])
    print("\nSix-control grid diagnostic | same LI-900 start and historical knots on both grids", flush=True)
    for name, evaluator in zip(grid_names, grids):
        variables = evaluator.variables
        start = variables.pack([1.], controls)
        derivatives = evaluator.evaluate(start, sensitivities=True).jacobian
        first_control = variables.weight_slices[0].start
        # Moving the first control from LI-900 toward the implicit AETB-12 weight decreases x[first_control].
        mass_slope = -derivatives[0, first_control]*evaluator.mass_scale
        peak_slope = -derivatives[1, first_control]*CAP
        integrated_basis = variables.widths @ np.asarray(variables.basis)[:, 0]
        exact_basis = variables.spline.integrate(0., 1.)[0]
        print(f"  {name} | first midpoint x/L={variables.midpoints[0]:.7f} | hot-face basis integral "
              f"{integrated_basis:.8f} (exact {exact_basis:.8f})", flush=True)
        print(f"    LI-900 start directional sensitivities toward AETB-12 at control 1  "
              f"{mass_slope:+.7f} kg/m^2 and {peak_slope:+.7f} K per unit weight", flush=True)
        entry = {} if record is not None else None
        result = run_start(evaluator, start, name, options, tolerances, stationarity_tolerance, show_controls=False,
                           record=entry)
        if entry is not None:
            entry.update(hot_face_basis_midpoint_integral=float(integrated_basis), hot_face_basis_exact_integral=float(exact_basis),
                         hot_face_AETB12_mass_sensitivity=float(mass_slope), hot_face_AETB12_peak_sensitivity=float(peak_slope))
            record["runs"].append(entry)
        if result is None:
            raise RuntimeError(f"Six-control diagnostic could not reproduce a feasible result on {name}")
        _, x, _ = result
        weights = np.asarray(variables.weights(x))
        pattern = " -> ".join(NAMES[m] for _, _, m in dominant_regions(variables.spline, weights))
        print(f"    Optimized sequence {pattern} | hot-face weights {weights[0].tolist()}", flush=True)
        solutions.append(x)
        evaluator.reset_evaluations()

    print("\n  Cross-evaluation | fixed six-control designs on both grids", flush=True)
    table = np.empty((2, 2))
    for i, (name, x) in enumerate(zip(grid_names, solutions)):
        for j, (grid_name, evaluator) in enumerate(zip(grid_names, grids)):
            evaluation = evaluator.evaluate(x)
            mass, _, peak, _ = response_metrics(evaluator, x, evaluation)
            table[i, j] = mass
            print(f"    Optimized on {name}, evaluated on {grid_name} | {mass:.10f} kg/m^2 | "
                  f"{peak:.11f} K | {thermal_status(peak)}", flush=True)
            if record is not None:
                record["cross_evaluations"].append(dict(optimized_on=name, evaluated_on=grid_name,
                                                       state=numerical_state(evaluator, x, evaluation, stationarity_tolerance)))
    print(f"  Original design grid-only mass change {table[0, 1]-table[0, 0]:+.8e} kg/m^2 | "
          f"reoptimization change on the later grid {table[1, 1]-table[0, 1]:+.8e} kg/m^2", flush=True)


def continuation_choice(evaluator, candidates, tolerance):
    """Prefer independently stationary feasible designs, retaining the lightest feasible iterate as well."""
    best = stationary = None
    candidates = sorted(candidates, key=lambda x: evaluator.evaluate(x).values[0])
    for x in candidates:
        evaluation = evaluator.evaluate(x, sensitivities=True)
        metrics = numerical_state(evaluator, x, evaluation, tolerance)
        if metrics["feasible"]:
            if best is None:
                best = metrics
            if metrics["stationary"]:
                stationary = metrics
                break
    return best, stationary


def constrained_sqp(evaluator, seed, tolerance, *, iteration_budget=SQP_ITERATIONS):
    """Polish on the original thickness bounds, simplex rows and thermal inequality."""
    v = evaluator.variables
    constraint = LinearConstraint(v.linear_matrix, -np.inf, v.linear_rhs)
    candidates, attempts = [seed.copy()], []

    def response(x):
        repaired = v.roundoff(x)
        if np.max(np.abs(repaired-x)) > 1e-7:
            raise RejectedDesign("SQP trial exceeds the material simplex beyond roundoff")
        return evaluator.evaluate(repaired, sensitivities=True)

    def visit(x):
        candidates.append(v.roundoff(x))

    thermal = dict(type="ineq", fun=lambda x: -CAP*response(x).values[1],
                   jac=lambda x: -CAP*response(x).jacobian[1])
    best = stationary = None
    for fraction in (.1, .025):
        evaluator.reset_evaluations()
        started = perf_counter()
        local = fraction*(v.upper-v.lower)
        bounds = Bounds(np.maximum(v.lower, seed-local), np.minimum(v.upper, seed+local))
        try:
            result = minimize(lambda x: response(x).values[0], seed, jac=lambda x: response(x).jacobian[0],
                              method="SLSQP", bounds=bounds, constraints=(constraint, thermal),
                              callback=visit, options={"ftol": 1e-12, "maxiter": iteration_budget})
            visit(result.x)
            stop, iterations, success = str(result.message), int(result.nit), bool(result.success)
        except RejectedDesign as error:
            stop, iterations, success = str(error), None, False
        efforts = dict(move_fraction=fraction, stop_reason=stop, iterations=iterations, converged=success,
                       seconds=perf_counter()-started, forwards=evaluator.solves, adjoints=evaluator.adjoints)
        attempts.append(efforts)
        print(f"  Constrained SQP | {iterations} iterations, {efforts['seconds']:.2f} s | {stop}", flush=True)
        best, stationary = continuation_choice(evaluator, candidates, tolerance)
        if stationary is not None:
            break
        if best is not None:
            seed = np.asarray(best["variables"])
    return dict(attempts=attempts, lightest_feasible=best, lightest_stationary=stationary)


def resume_seed(evaluator, original, options, tolerances, tolerance):
    seed = np.asarray(original["terminal"]["variables"])
    initial_mass, _, initial_peak, _ = response_metrics(evaluator, seed, evaluator.evaluate(seed))
    print(f"\n  Resume seed 2026 from its final variables | {initial_mass:.10f} kg/m^2, "
          f"rear {initial_peak:.11f} K", flush=True)
    evaluator.reset_evaluations()
    started = perf_counter()
    extended = dict(options, max_iterations=RESUME_MMA_ITERATIONS)
    result = minimize_mma(evaluator, seed, feasibility_tolerance=tolerances, **extended)
    mma = dict(iterations=result.nit, stop_reason=result.message, converged=bool(result.success),
               seconds=perf_counter()-started, forwards=evaluator.solves, adjoints=evaluator.adjoints)
    candidates = [x for x, values in result.iterates if np.all(values[1:] <= tolerances)]
    best, stationary = continuation_choice(evaluator, candidates, tolerance)
    if best is None:
        raise RuntimeError("Resumed MMA discarded its feasible initial design")
    mma.update(lightest_feasible=best, lightest_stationary=stationary)
    print(f"  Resumed MMA | {result.nit} iterations, {mma['seconds']:.2f} s | {result.message} | "
          f"best mass {best['mass_kg_m2']:.10f} kg/m^2, residual {best['stationarity_residual']:.4e}", flush=True)
    sqp = None
    if not result.success or stationary is None:
        sqp = constrained_sqp(evaluator, np.asarray(best["variables"]), tolerance)
    for key, current in (("lightest_feasible", best), ("lightest_stationary", stationary)):
        new = None if sqp is None else sqp[key]
        if new is not None and (current is None or new["mass_kg_m2"] < current["mass_kg_m2"]):
            if key == "lightest_feasible":
                best = new
            else:
                stationary = new
    selected = best if stationary is None else stationary
    print(f"  Final continued design | {selected['mass_kg_m2']:.10f} kg/m^2, "
          f"rear {selected['rear_peak_K']:.11f} K | residual {selected['stationarity_residual']:.4e}, "
          f"stationary={selected['stationary']}", flush=True)
    return dict(source_start=original["label"], additional_mma_budget=RESUME_MMA_ITERATIONS,
                mma=mma, sqp=sqp, selected=selected, lightest_feasible=best)


def final_design_check(label, evaluator, fine, x, eligible, tolerances, profile, dense):
    evaluator.reset_evaluations()
    fine.reset_evaluations()
    optimization = evaluator.evaluate(x, sensitivities=True)
    verification = fine.evaluate(x, sensitivities=True)
    coarse = numerical_state(evaluator, x, optimization, tolerances)
    refined = numerical_state(fine, x, verification, tolerances)
    print(f"\n  {label} | fixed control points and thickness {coarse['thickness_mm']:.8f} mm", flush=True)
    for grid, state in (("Optimization", coarse), ("Refined", refined)):
        print(f"    {grid:<12} {state['mass_kg_m2']:.10f} kg/m^2 | rear {state['rear_peak_K']:.11f} K | "
              f"residual {state['stationarity_residual']:.4e} | feasible={state['feasible']}, "
              f"stationary={state['stationary']}", flush=True)
    profile_data = audit_distribution(fine, x, verification, eligible, profile_points=profile,
                                      envelope_points=dense, record=True)
    integral = verify_quadrature(evaluator, fine, x, coarse["mass_kg_m2"], refined["mass_kg_m2"])
    return dict(optimization=coarse, refined=refined, profile=profile_data, quadrature=integral)


def independent_verification(case, archive=None, *, records=None, layouts=("Uniform", CLUSTERED)):
    count = 15
    segments = TIME_SEGMENTS
    s = np.linspace(0., 1., count-DEGREE+1)
    spans_by_layout = {"Uniform": s, CLUSTERED: s**1.8}
    # Use the clustered spans to set a common mesh without reference to any benchmark interface.
    shared_spans = spans_by_layout[CLUSTERED]
    subdivisions = np.maximum(MIN_CELLS_PER_SPAN, np.ceil(np.diff(shared_spans)*ANALYSIS_CELLS).astype(int))
    common = sample_spans(shared_spans, subdivisions)
    fine = sample_spans(shared_spans, 2*subdivisions)
    dense = sample_spans(shared_spans, np.full(len(subdivisions), 12))
    profile = sample_spans(shared_spans, np.full(len(subdivisions), 3))
    vertices = np.eye(len(NAMES))
    independent = [(f"Uniform {NAMES[i]}", np.tile(vertices[i], (count, 1))) for i in (0, 2, 3)]
    independent += [(f"Random interior (seed {seed})",
                     np.random.default_rng(seed).dirichlet(np.full(len(NAMES), 2.), size=count))
                    for seed in (2026, 2027)]
    options = dict(move_fraction=case[0]["move_fraction"], max_iterations=MAX_MMA_ITERATIONS,
                   step_tolerance=FEASIBILITY_TOLERANCE)
    stationarity_tolerance = case[0]["step_tolerance"]
    tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(count, FEASIBILITY_TOLERANCE)]
    print("Example 4 | independent 15-control knot verification | baseline stack | P_min=0", flush=True)
    print(f"  Common grids: {len(common)-1} cells at 2x time, {len(fine)-1} cells at 4x time | "
          f"minimum cell width {np.diff(common).min():.6f} L")
    print(f"  80-iteration MMA budget, stationarity tolerance {stationarity_tolerance:g}, "
          f"exact rear cap {CAP:.17g} K | 1 to 25 mm total thickness", flush=True)
    print(f"  Weights ordered {', '.join(NAMES)} | five independent starts per layout", flush=True)

    for label in layouts:
        spans = spans_by_layout[label]
        knots = np.r_[np.zeros(DEGREE+1), spans[1:-1], np.ones(DEGREE+1)]
        print(f"\n{label} interior knots {spans[1:-1].tolist()}", flush=True)
        evaluator = make_evaluator(case, knots, common, segments, time_factor=2)
        v = evaluator.variables
        fits = []
        study = dict(layout=label, knots=knots.tolist(), original_runs=[])
        started = perf_counter()
        for name, weights in independent:
            entry = {} if records is not None else None
            result = run_start(evaluator, v.pack([1.], weights), name, options, tolerances,
                               stationarity_tolerance, show_controls=False, record=entry)
            if entry is not None:
                study["original_runs"].append(entry)
            if result is not None:
                mass, x, evaluation = result
                regions = dominant_regions(v.spline, np.asarray(v.weights(x)))
                sequence = " -> ".join(NAMES[m] for _, _, m in regions)
                print(f"  Dominant sequence {sequence}", flush=True)
                fits.append((mass, x, evaluation, name, sequence))
        if not fits:
            raise RuntimeError(f"{label}: no feasible design from independent starts")
        mass, x, evaluation, name, sequence = min(fits, key=lambda fit: fit[0])
        _, thickness, peak, time = response_metrics(evaluator, x, evaluation)
        residual = max(0., _stationarity(x, evaluation, v.lower, v.upper,
                                        v.upper-v.lower, FEASIBILITY_TOLERANCE))
        print(f"\n  Best {label} | {name} | {mass:.10f} kg/m^2 | {thickness:.8f} mm | "
              f"rear {peak:.11f} K at {time:g} s | stationarity {residual:.4e} "
              f"(pass={residual <= stationarity_tolerance})", flush=True)
        match = sum(item[-1] == sequence for item in fits)
        tied = sum(item[0]-mass <= 1e-6 for item in fits)
        print(f"  Initialization sensitivity | {len(fits)}/{len(independent)} feasible | "
              f"mass range {mass:.9f} to {max(item[0] for item in fits):.9f} kg/m^2 | "
              f"{match} share the best sequence, {tied} within 1e-6 kg/m^2 of best | "
              f"search {perf_counter()-started:.2f} s", flush=True)
        reference = continuous_mass(evaluator, x)
        print(f"  Continuous-density mass {reference:.10f} kg/m^2", flush=True)
        distribution = audit_distribution(evaluator, x, evaluation, case[3], profile_points=profile,
                                          envelope_points=dense, record=records is not None)
        evaluator.reset_evaluations()

        refined = make_evaluator(case, knots, fine, segments, time_factor=4)
        refined_evaluation = refined.evaluate(x)
        fine_mass, fine_thickness, fine_peak, fine_time = response_metrics(refined, x, refined_evaluation)
        np.testing.assert_array_equal(fine_thickness, thickness)
        print(f"\n  Refined {label} | {fine_mass:.10f} kg/m^2 | rear {fine_peak:.11f} K at {fine_time:g} s | "
              f"{thermal_status(fine_peak)} | grid change {fine_mass-mass:+.7e} kg/m^2, "
              f"{fine_peak-peak:+.7e} K", flush=True)
        if records is not None:
            study.update(optimization_grid=grid_record(evaluator, 2), refined_grid=grid_record(refined, 4),
                         original_best=dict(start=name, optimization=numerical_state(evaluator, x, evaluation,
                                                                                    stationarity_tolerance),
                                            refined=numerical_state(refined, x, refined_evaluation, stationarity_tolerance),
                                            profile=distribution,
                                            quadrature=verify_quadrature(evaluator, refined, x, mass, fine_mass)))
            original = next(entry for entry in study["original_runs"] if entry["label"] == "Random interior (seed 2026)")
            original_stationary = [(entry["lightest_stationary"]["mass_kg_m2"], entry["label"],
                                    entry["lightest_stationary"])
                                   for entry in study["original_runs"] if entry["lightest_stationary"] is not None]
            # The original-start audit is independent of the continuation and refined SQP checks.
            study["lightest_original_stationary"] = None
            if not original_stationary:
                print(f"  {label}: no feasible stationary iterate in the original five starts", flush=True)
            study["continuation"] = resume_seed(evaluator, original, options, tolerances, stationarity_tolerance)
            continued = np.asarray(study["continuation"]["selected"]["variables"])
            study["continued_verification"] = final_design_check(
                f"{label} continued seed 2026", evaluator, refined, continued, case[3],
                stationarity_tolerance, profile, dense)
            if original_stationary:
                _, stationary_name, stationary_state = min(original_stationary, key=lambda row: row[0])
                study["lightest_original_stationary"] = dict(
                    start=stationary_name, iteration=stationary_state["iteration"],
                    **final_design_check(f"{label} lightest original stationary ({stationary_name})",
                                         evaluator, refined, np.asarray(stationary_state["variables"]),
                                         case[3], stationarity_tolerance, profile, dense))
            records["layouts"].append(study)

    if archive is not None:
        diagnostic = {} if records is not None else None
        explain_six_controls(case, segments, archive["discrete"]["3"]["best"], options,
                             stationarity_tolerance, record=diagnostic)
        if records is not None:
            records["six_control_grid_diagnostic"] = diagnostic


def benchmark_properties(case, design, temperature=900.):
    """Evaluate the discrete reference at the property-profile temperature."""
    _, sites, decoder, materials, *_ = case
    if not decoder.bounds[0] <= temperature <= decoder.bounds[1]:
        raise ValueError(f"{temperature:g} K is outside common support {decoder.bounds}")
    order = [NAMES.index(name) for name in design["materials"]]
    points = sites[order]
    density = np.asarray(decoder.density(points))
    conductivity = np.array([float(decoder.thermal(point, temperature)[0]) for point in points])
    np.testing.assert_allclose(density, [materials[i].density for i in order], rtol=1e-12)
    np.testing.assert_allclose(conductivity, [float(materials[i].conductivity(temperature)) for i in order],
                               rtol=1e-12)
    return dict(materials=design["materials"], thickness_mm=design["thickness_mm"],
                temperature_K=temperature, density_kg_m3=density.tolist(), conductivity_W_mK=conductivity.tolist())


def finalize_verification(case, output, archive=None, knots=None, interfaces=None, *, layouts=("Uniform", CLUSTERED)):
    """Reconstruct the terminal-only runs and save one numerical verification record."""
    discrete = {} if archive is None else {key: row["best"] for key, row in archive["discrete"].items()}
    document = dict(schema_version=1, material_order=list(NAMES), latent_sites=case[1].tolist(),
                    existence_threshold=0., spline_degree=DEGREE, rear_cap_K=CAP,
                    thermal_feasibility_tolerance_K=THERMAL_TOLERANCE_K,
                    stationarity_tolerance=case[0]["step_tolerance"], activity_tolerance=FEASIBILITY_TOLERANCE,
                    mma_step_tolerance=FEASIBILITY_TOLERANCE, mma_move_fraction=case[0]["move_fraction"],
                    insulation_bounds_mm=[1., 25.], original_mma_budget=MAX_MMA_ITERATIONS,
                    continuation_mma_budget=RESUME_MMA_ITERATIONS, sqp_budget=SQP_ITERATIONS,
                    time_segments_s=[list(segment) for segment in TIME_SEGMENTS], initial_and_ambient_K=case[9],
                    emissivity=case[10], peak_flux_W_m2=float(case[8].max()), rbf_bandwidth=case[2].bandwidth,
                    enthalpy_order=case[0]["enthalpy_order"], checkpoint="artifacts/cvae/model.pt",
                    case_source="src/cvae_tps/optimization/layered_insulation.py",
                    fixed_elements=np.r_[case[6][:1], case[6][2:]].tolist(),
                    benchmark={key: dict(mass_kg_m2=row["insulation_mass"], thickness_mm=row["thickness_mm"],
                                         materials=row["sequence"], rear_peak_K=row["peak_K"])
                               for key, row in discrete.items()})

    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in document.items()):
            raise ValueError(f"Existing {output.name} has different verification settings")
        document.update(previous)
    if discrete and "benchmark_property_profile" not in document:
        document["benchmark_property_profile"] = benchmark_properties(case, document["benchmark"]["3"])
        save_result(output, document)

    def reproduce_refinement():
        records = []
        parameterization_refinement(case, archive, knots, interfaces, records=records)
        return records

    def verify_independent():
        records = dict(layouts=[])
        independent_verification(case, archive, records=records, layouts=layouts)
        return records

    jobs = {"independent_verification": verify_independent}
    if archive is not None:
        jobs["parameterization_refinement"] = reproduce_refinement
    print("Computing independent fits and continuing each seed-2026 endpoint.", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(job): key for key, job in jobs.items() if key not in document}
        failed = []
        for future in as_completed(pending):
            key = pending[future]
            if future.exception() is not None:
                failed.append(future.exception())
                continue
            document[key] = future.result()
            save_result(output, document)
            print(f"Saved {key} in {output}", flush=True)
        if failed:
            raise failed[0]
    print(f"Numerical verification record {output}", flush=True)


def direct_property_profile(decoder, spline, controls, sites, thickness_mm, positions, temperatures):
    """Evaluate the corrected material laws directly along the continuous spline."""
    t = jnp.asarray(temperatures)
    if np.any(temperatures < decoder.bounds[0]) or np.any(temperatures > decoder.bounds[1]):
        raise ValueError(f"Profile temperatures must be within common support {decoder.bounds}")
    weights = spline(positions) @ controls
    latent = weights @ sites
    density = np.asarray(decoder.density(latent))
    thermal = np.asarray(jax.jit(jax.vmap(lambda z: decoder.thermal(z, t)))(latent))
    properties = property_values(thermal[..., 0], thermal[..., 1], density[:, None])
    if not np.all(np.isfinite(properties) & (properties > 0.)):
        raise RuntimeError("Invalid RBF-corrected property in the profile")
    return dict(x_over_L=positions.tolist(), x_mm=(thickness_mm*positions).tolist(), weights=weights.tolist(),
                latent=latent.tolist(), density_kg_m3=density.tolist(), temperatures_K=temperatures.tolist(),
                common_support_K=list(decoder.bounds), conductivity_W_mK=properties[..., 0].tolist(),
                cp_J_kgK=properties[..., 1].tolist(), diffusivity_m2_s=properties[..., 2].tolist())


def save_refined_sqp(case, output):
    """Append the final refined-grid SQP solution for each requested layout."""
    original = output.read_text(encoding="utf-8")
    records = json.loads(original)
    layouts = records["independent_verification"]["layouts"]
    if not layouts:
        raise ValueError("The independent fits are missing")
    tolerance = records["stationarity_tolerance"]
    segments = records["time_segments_s"]
    print("Saving the refined-grid SQP endpoints from the continued designs", flush=True)

    def reproduce(layout):
        label = layout["layout"]
        print(f"\nRefined-grid SQP replay | {label}", flush=True)
        grid = layout["refined_grid"]
        continued = layout["continued_verification"]["refined"]
        evaluator = make_evaluator(case, np.array(layout["knots"]), grid["edges_x_over_L"], segments, grid["time_factor"])
        start = np.asarray(continued["variables"])
        initial = evaluator.evaluate(start)
        mass, _, peak, _ = response_metrics(evaluator, start, initial)
        np.testing.assert_allclose([mass, peak], [continued["mass_kg_m2"], continued["rear_peak_K"]],
                                   rtol=0., atol=1e-9)
        fit = constrained_sqp(evaluator, start, tolerance, iteration_budget=20)
        final = fit["lightest_stationary"]
        if final is None:
            raise RuntimeError(f"{label}: refined-grid SQP did not reproduce a feasible stationary endpoint")
        x = np.array(final["variables"])
        v = evaluator.variables
        mass96, integral = quadrature(evaluator, x, 96)
        mass48, _ = quadrature(evaluator, x, 48)
        exact = v.spline.integrate(0., 1.)
        np.testing.assert_allclose(mass48, mass96, rtol=0., atol=1e-9)
        np.testing.assert_allclose(integral, exact, rtol=0., atol=2e-14)
        midpoint = v.widths @ np.asarray(v.basis)
        relative = np.abs(midpoint/exact - 1.)
        if relative.max() > .005:
            raise RuntimeError(f"{label}: refined midpoint basis audit failed")
        controls = np.asarray(v.weights(x))
        locations = np.unique(np.r_[np.linspace(0., 1., 1001), v.spline.t, v.midpoints])
        t = np.array([300., 500., 700., 900., 1100.])
        morphology = report_transitions(v.spline, controls, final["thickness_mm"])
        profile = direct_property_profile(evaluator.decoder, v.spline, controls, v.coordinates[0],
                                          final["thickness_mm"], locations, t)
        print(f"  {label} | {final['mass_kg_m2']:.12f} kg/m^2 | rear {final['rear_peak_K']:.12f} K | "
              f"residual {final['stationarity_residual']:.6e} | quadrature mass {mass96:.12f} kg/m^2", flush=True)
        return dict(start="continued_verification.refined", iteration_budget_per_attempt=20, attempts=fit["attempts"],
                    refined_grid=dict(grid), verification=final, morphology=morphology, profile=profile,
                    quadrature=dict(order=96, mass_kg_m2=mass96, mass_convergence_delta_kg_m2=abs(mass96-mass48),
                                    exact_basis_integrals=exact.tolist(), gauss_basis_integrals=integral.tolist(),
                                    midpoint_basis_integrals=midpoint.tolist(), max_relative_midpoint_error=float(relative.max())))

    pending = [layout for layout in layouts if "final_refined_sqp" not in layout]
    if pending:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for layout, result in zip(pending, pool.map(reproduce, pending)):
                layout["final_refined_sqp"] = result
        if output.read_text(encoding="utf-8") != original:
            raise RuntimeError("The results file changed during replay")
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(records, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        temporary.replace(output)
    print(f"Final refined-grid solutions saved in {output}", flush=True)


def verify_projection(spline, sites, controls):
    locations = np.unique(np.r_[spline.t, bisect_spans(spline.t)])
    basis = spline(locations)
    weights = basis @ controls
    probes = np.vstack((weights, np.eye(len(NAMES)), [[0., .2, .3, .5], [.15, .35, .4, .1]]))
    shape = controls.shape
    directions = np.eye(controls.size).reshape((-1, *shape))
    step = 2e-7
    for beta in PROJECTION_BETAS:
        def analytic(w):
            projected = power_projection(w, beta)
            powers = np.ones_like(w) if beta == 1 else w**(beta-1)
            denominator = (w**beta).sum(axis=-1)[:, None, None]
            return beta/denominator*(np.eye(len(NAMES))-projected[:, :, None])*powers[:, None, :]

        vmap_jacobian = jax.vmap(jax.jacfwd(lambda w: power_projection(w, beta)))
        np.testing.assert_allclose(vmap_jacobian(probes), analytic(probes), rtol=2e-12, atol=2e-12)

        def latent(w):
            return power_projection(basis @ w, beta) @ sites

        automatic = np.asarray(jax.jacfwd(latent)(controls))
        expected = np.einsum("smq,sj,ml->sljq", analytic(weights), basis, sites)
        finite = jax.vmap(lambda dw: (latent(controls+step*dw)-latent(controls-step*dw))/(2.*step))(directions)
        finite = np.asarray(finite).transpose(1, 2, 0).reshape(automatic.shape)
        np.testing.assert_allclose(automatic, expected, rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(automatic, finite, rtol=4e-6, atol=2e-7)
        print(f"  beta={beta:2d} AD vs formula {np.max(np.abs(automatic-expected)):.2e} | "
              f"centered latent Jacobian error {np.max(np.abs(automatic-finite)):.2e} | zero weights passed", flush=True)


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


def projected_morphology(spline, controls, beta, length):
    dominant = dominant_regions(spline, controls)
    crossings = [region[1] for region in dominant[:-1]]
    widths = [float((hi-lo)*length) if np.isfinite([lo, hi]).all() else None
              for lo, hi in projected_transition_bounds(spline, controls, beta, dominant)]

    # Bracket the 95% roots with a dense partition and the exact cubic dominance and pair-ratio events.
    critical = [spline.t, crossings]
    for _, _, material in dominant:
        for other in range(len(NAMES)):
            if other == material:
                continue
            for ratio in (1./19., 1./(19.*(len(NAMES)-1))):
                critical.append(spline_roots(spline, controls[:, other]-ratio**(1./beta)*controls[:, material]))

    def pure_level(s):
        # Use the same contraction order for the batched scan and scalar root solver.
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


def projection_grid(spline, controls, beta, edges):
    """Bisect thermal cells until the projected field is resolved within each cell."""
    crossovers = np.asarray([end for _, end, _ in dominant_regions(spline, controls)[:-1]])
    for _ in range(12):
        points = edges[:-1, None] + np.diff(edges)[:, None]*np.linspace(0., 1., 9)
        projected = np.asarray(power_projection(spline(points) @ controls, beta))
        excursion = np.ptp(projected, axis=1)
        if crossovers.size:
            rows = np.searchsorted(edges, crossovers)-1
            values = power_projection(spline(crossovers) @ controls, beta)
            np.maximum.at(excursion, rows, np.max(np.abs(projected[rows]-values[:, None]), axis=1))
        split = excursion.max(axis=1) > .12
        if not split.any():
            return edges
        edges = np.sort(np.r_[edges, points[split, 4]])
    raise RuntimeError("Projected material changes remain unresolved within the thermal cells")


def projection_gradient_check(evaluator, interior):
    direction = np.random.default_rng(2026).normal(size=len(interior))
    direction /= np.linalg.norm(direction)
    step = 2e-5
    automatic = evaluator.evaluate(interior, sensitivities=True).jacobian[:2] @ direction
    plus = evaluator.evaluate(interior+step*direction).values[:2]
    minus = evaluator.evaluate(interior-step*direction).values[:2]
    centered = (plus-minus)/(2.*step)
    np.testing.assert_allclose(automatic, centered, atol=5e-7, rtol=4e-4)
    print(f"  Packed objective/peak centered derivative errors "
          f"{abs(automatic[0]-centered[0])*evaluator.mass_scale:.2e} kg/m^2 / "
          f"{abs(automatic[1]-centered[1])*CAP:.2e} K", flush=True)


def projected_recovery(case, dominant, length):
    _, _, _, eligible, original, d, elements, times, flux, initial, emissivity = case
    widths = length*np.asarray([b-a for a, b, _ in dominant])
    ids = tuple(m for _, _, m in dominant)
    names = [NAMES[i] for i in ids]
    geometry_ok = bool(np.all(widths >= 1.-GEOMETRY_TOLERANCE_MM)
                       and length <= 25.+GEOMETRY_TOLERANCE_MM)
    mass = sum(eligible[m].density*h/1000. for m, h in zip(ids, widths))
    layers = [original[0], *(eligible[i] for i in ids), *original[2:]]
    counts = np.r_[elements[0], np.repeat(elements[1], len(ids)), elements[2:]]
    thickness = np.r_[d[0], widths/1000., d[2:]]
    checks = []
    for space, time in ((1, 1), (2, 4)):
        stack = Enthalpy1D(layers, thickness, counts*space, solver_settings=SETTINGS, backend="packed")
        if time != 1:
            times = time_grid(TIME_SEGMENTS, refinement=time)
            flux = incident_flux(times, TIME_SEGMENTS[0][0], flux.max())
        history = stack.run(initial, times, incident_flux=flux, ambient=initial, emissivity=emissivity)
        peak = float(history.temperature[:, -1].max())
        checks.append(dict(space_factor=space, time_factor=time, rear_peak_K=peak,
                           thermal_feasible=thermal_status(peak) != "infeasible"))
        print(f"  Recovered source space x{space}, time x{time} | {peak:.12f} K | {thermal_status(peak)}",
              flush=True)
    return dict(source_beta=PROJECTION_BETAS[-1], materials=names, thickness_mm=widths.tolist(),
                edges_mm=np.r_[0., np.cumsum(widths)].tolist(),
                interface_locations_mm=np.cumsum(widths)[:-1].tolist(),
                mass_kg_m2=mass, geometry_feasible=geometry_ok, source_checks=checks)


def projection_stage(beta, knots, controls, spline, state, edges, time_factor,
                     check_edges, check_time_factor, check_peak, mass_error, dominant, interfaces, widths, purity):
    length = state["thickness_mm"]
    neighborhoods = [np.linspace(max(0., at-width), min(length, at+width), 129)/length
                     for at, width in zip(interfaces, widths) if width is not None]
    x = np.unique(np.r_[np.linspace(0., 1., 2001), *neighborhoods, knots])
    raw_weights = spline(x) @ controls
    projected_weights = power_projection(raw_weights, beta)
    if beta == 1:
        np.testing.assert_allclose(projected_weights, raw_weights, rtol=0., atol=1e-14)
    return dict(
        beta=beta, variables=state["variables"], knots=knots.tolist(), control_weights=controls.tolist(),
        thickness_mm=length, mass_kg_m2=state["mass_kg_m2"], discreteness_percent=100.*purity,
        optimization_grid=dict(edges_x_over_L=edges.tolist(), insulation_cells=len(edges)-1, time_factor=time_factor,
                               rear_peak_K=state["rear_peak_K"], thermal_feasible=state["thermal_feasible"],
                               stationarity_residual=state["stationarity_residual"], stationary=state["stationary"]),
        refined_grid=dict(edges_x_over_L=check_edges.tolist(), insulation_cells=len(check_edges)-1,
                          time_factor=check_time_factor, rear_peak_K=check_peak,
                          thermal_feasible=thermal_status(check_peak) != "infeasible"),
        quadrature_mass_delta_kg_m2=mass_error,
        dominant_profile=dict(materials=[NAMES[m] for _, _, m in dominant],
                              interface_locations_mm=interfaces.tolist(),
                              edges_mm=np.r_[0., interfaces, length].tolist(),
                              projected_pair_weight_transition_widths_10_90_mm=widths),
        projected_weight_profile=dict(x_over_L=x.tolist(), weights=projected_weights.tolist(),
                                      unprojected_weights=raw_weights.tolist()))


def projection_continuation(case, records, layout, output, *, betas=PROJECTION_BETAS):
    data = records["independent_verification"]["layouts"][layout]
    label = data["layout"]
    stored = data["final_refined_sqp"]
    x = np.asarray(stored["verification"]["variables"])
    knots = np.asarray(data["knots"])
    spline = BSpline(knots, np.eye(15), DEGREE, extrapolate=False)
    segments = records["time_segments_s"]
    tolerance = records["stationarity_tolerance"]
    original_grid, refined_grid = data["optimization_grid"], stored["refined_grid"]
    original_edges = np.asarray(original_grid["edges_x_over_L"])
    time_factor = original_grid["time_factor"]
    tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(15, FEASIBILITY_TOLERANCE)]
    options = dict(move_fraction=case[0]["move_fraction"], max_iterations=MAX_MMA_ITERATIONS,
                   step_tolerance=FEASIBILITY_TOLERANCE)
    print(f"\nPower continuation | {label} | seed final refined SQP | P_min=0 | exact rear cap {CAP:.17g} K", flush=True)
    controls = np.asarray(stored["verification"]["control_weights"])
    verify_projection(spline, case[1], controls)
    edges = np.asarray(refined_grid["edges_x_over_L"])
    legacy = make_evaluator(case, knots, edges, segments, refined_grid["time_factor"])
    identity = make_evaluator(case, knots, edges, segments, refined_grid["time_factor"], beta=1)
    old, new = legacy.evaluate(x), identity.evaluate(x)
    old_mass, _, old_peak, _ = response_metrics(legacy, x, old)
    new_mass, _, new_peak, _ = response_metrics(identity, x, new)
    np.testing.assert_allclose([old_mass, old_peak], [stored["verification"]["mass_kg_m2"],
                                                   stored["verification"]["rear_peak_K"]], atol=1e-9, rtol=0.)
    np.testing.assert_allclose(legacy.variables.design(x).latent, identity.variables.design(x).latent,
                               atol=2e-15, rtol=0.)
    np.testing.assert_allclose(old.history.temperature, new.history.temperature, atol=1e-9, rtol=0.)
    np.testing.assert_allclose(new_mass, stored["quadrature"]["mass_kg_m2"], atol=1e-9, rtol=0.)
    print(f"  Beta=1 identity | max temperature error {np.max(np.abs(old.history.temperature-new.history.temperature)):.2e} K | "
          f"mass {old_mass:.12f} midpoint, {new_mass:.12f} quadrature, matching original continuous-density audit", flush=True)
    del legacy, identity, old, new

    document = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    projection = document.setdefault("projection_continuation",
                                     dict(beta_schedule=list(betas), control_count=15, layouts=[]))
    if projection["beta_schedule"] != list(betas):
        raise ValueError("Use a fresh output directory for a different projection schedule")
    existing = next((row for row in projection["layouts"] if row["layout"] == label), None)
    if existing is None:
        existing = dict(layout=label, stages=[])
        projection["layouts"].append(existing)
    completed = existing["stages"]
    if [stage["beta"] for stage in completed] != list(betas[:len(completed)]):
        raise ValueError("Saved projection stages do not match the continuation schedule")
    if completed:
        x = np.asarray(completed[-1]["variables"])
        controls = np.asarray(completed[-1]["control_weights"])
    for beta in betas[len(completed):]:
        edges = projection_grid(spline, controls, beta, original_edges)
        print(f"\n{label} | beta={beta}", flush=True)
        started = perf_counter()
        while True:
            evaluator = make_evaluator(case, knots, edges, segments, time_factor, beta=beta)
            v = evaluator.variables
            evaluation = evaluator.evaluate(x, sensitivities=True)
            state = numerical_state(evaluator, x, evaluation, tolerance)
            if not state["stationary"]:
                # Use the same constrained SQP used to finalize both warm starts.
                sqp = constrained_sqp(evaluator, x, tolerance)
                best = sqp["lightest_stationary"] or sqp["lightest_feasible"]
                if sqp["lightest_stationary"] is None:
                    seed = x if best is None else np.asarray(best["variables"])
                    evaluator.reset_evaluations()
                    mma = minimize_mma(evaluator, seed, feasibility_tolerance=tolerances, **options)
                    print(f"  MMA follow-up | {mma.nit} iterations | {mma.message}", flush=True)
                    accepted = [p for p, values in mma.iterates if np.all(values[1:] <= tolerances)]
                    new_best, stationary = continuation_choice(evaluator, accepted, tolerance)
                    best = stationary or new_best or best
                if best is None:
                    raise RuntimeError(f"{label} beta={beta}: continuation did not find a feasible iterate")
                state = best
            x = np.asarray(state["variables"])
            controls = np.asarray(v.weights(x))
            needed = projection_grid(spline, controls, beta, edges)
            if len(needed) == len(edges):
                break
            print(f"  Resolve shifted transitions with {len(needed)-1} cells and repeat at the same beta", flush=True)
            edges = needed
        if beta in (1, PROJECTION_BETAS[-1]):
            interior = v.pack([.99], .98*controls+.02/len(NAMES))
            projection_gradient_check(evaluator, interior)
        check_edges = np.sort(np.r_[edges, (edges[:-1]+edges[1:])/2.])
        q, g = span_quadrature(np.unique(np.r_[check_edges, knots]), 16)
        np.testing.assert_allclose(g @ spline(q), spline.integrate(0., 1.), rtol=0., atol=2e-14)
        direct_mass = x[0]*v.baseline_m[0]*(g @ np.asarray(case[2].density(v.latent(x, spline(q)))))
        mass_error = direct_mass-state["mass_kg_m2"]
        np.testing.assert_allclose(mass_error, 0., rtol=0., atol=1e-9)
        check = make_evaluator(case, knots, check_edges, segments, refined_grid["time_factor"], beta=beta)
        _, _, check_peak, _ = response_metrics(check, x, check.evaluate(x))
        length = state["thickness_mm"]
        dominant, interfaces, widths, purity = projected_morphology(spline, controls, beta, length)
        completed.append(projection_stage(beta, knots, controls, spline, state, edges, time_factor,
                                          check_edges, refined_grid["time_factor"], check_peak, mass_error,
                                          dominant, interfaces, widths, purity))
        save_result(output, document)
        sequence = " / ".join(NAMES[m] for _, _, m in dominant)
        print(f"  beta={beta:2d} | {state['mass_kg_m2']:.12f} kg/m^2 | {length:.9f} mm | "
              f"rear {state['rear_peak_K']:.12f} K | residual {state['stationarity_residual']:.3e} | "
              f"stationary={state['stationary']} | D={100.*purity:.6f}% | {len(edges)-1} cells | {perf_counter()-started:.1f} s", flush=True)
        print(f"  Dominant {sequence} | interfaces {interfaces.tolist()} mm | 10-90% pair widths {widths} mm", flush=True)
        print(f"  Fixed-design refined check | {len(check_edges)-1} cells | rear {check_peak:.12f} K | "
              f"{thermal_status(check_peak)} | delta {check_peak-state['rear_peak_K']:+.3e} K | "
              f"density quadrature delta {mass_error:+.3e} kg/m^2", flush=True)
        del evaluator, check, evaluation
    if betas[-1] == PROJECTION_BETAS[-1] and "recovered_discrete" not in existing:
        last = completed[-1]
        dominant, _, _, _ = projected_morphology(spline, controls, betas[-1], last["thickness_mm"])
        existing["recovered_discrete"] = projected_recovery(case, dominant, last["thickness_mm"])
        save_result(output, document)
    return existing


def save_result(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def baseline_spline(case, row, knots, interfaces):
    segments = TIME_SEGMENTS
    print("Example 4 | Graded insulation | baseline stack | P_min=0 everywhere", flush=True)
    print(f"  Weight order {', '.join(NAMES)} | six cubic controls, clamped knots {knots.tolist()}")
    print(f"  {BASE_CELLS} equal midpoint cells, rear cap {CAP:.17g} K | 1 to 25 mm total insulation", flush=True)
    evaluator = make_evaluator(case, knots, BASE_CELLS, segments)
    variables = evaluator.variables
    controls = initial_controls(variables.spline, interfaces, row["ids"])
    starts = [(label, variables.pack([1.], w)) for label, w in controls]
    verify(evaluator, starts)
    # MMA uses its step tolerance for constraint activity as well as for stationarity.
    # Tighten its stopping test so a small thermal slack cannot block further mass descent.
    options = dict(move_fraction=case[0]["move_fraction"], max_iterations=MAX_MMA_ITERATIONS,
                   step_tolerance=FEASIBILITY_TOLERANCE)
    stationarity_tolerance = case[0]["step_tolerance"]
    tolerances = np.r_[THERMAL_TOLERANCE_K/CAP, np.full(CONTROL_COUNT, FEASIBILITY_TOLERANCE)]
    print(f"  MMA stop tolerance {options['step_tolerance']:g}, maximum {MAX_MMA_ITERATIONS} iterations | "
          f"stationarity audit tolerance {stationarity_tolerance:g}, activity tolerance {FEASIBILITY_TOLERANCE:g}",
          flush=True)
    results = [run_start(evaluator, x, label, options, tolerances, stationarity_tolerance) for label, x in starts]
    feasible = [(result, label) for result, (label, _) in zip(results, starts) if result is not None]
    if not feasible:
        raise RuntimeError("No admissible feasible design was found")
    (mass, x, evaluation), label = min(feasible, key=lambda pair: pair[0][0])
    print(f"\nBest feasible start | {label} | {mass:.9f} kg/m^2", flush=True)
    audit_distribution(evaluator, x, evaluation, case[3])
    refine(case, knots, segments, x, evaluator, evaluation)



def project_fits(case, output, layouts, *, seed_path=None):
    """Refine the current run's fits, or replay an explicitly supplied fit file."""
    if seed_path is None:
        save_refined_sqp(case, output)
        seed_path = output
    seed = json.loads(seed_path.read_text(encoding="utf-8"))
    fits = seed["independent_verification"]["layouts"]
    projected = {}
    for label in layouts:
        index = next((i for i, fit in enumerate(fits)
                      if fit.get("layout", ("Uniform", CLUSTERED)[i]) == label), None)
        if index is None:
            raise ValueError(f"Missing independent fit for {label} in {seed_path}")
        projected[label] = projection_continuation(case, seed, index, output, betas=PROJECTION_BETAS)
    return projected


def quick_identity(case, output):
    """Exercise the beta=1 identity on a fresh, nonuniform weight field."""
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--baseline-spline", action="store_true", help="Run the original six-control graded design")
    modes.add_argument("--parameterization-refinement", action="store_true",
                       help="Run the interface-seeded refinement from 6 through 15 controls")
    modes.add_argument("--independent-verification", action="store_true",
                       help="Optimize both 15-control knot layouts from independent starts")
    modes.add_argument("--finalize", action="store_true", help="Save the refinement and independent starting studies")
    modes.add_argument("--save-refined-sqp", action="store_true", help="Continue the saved independent designs")
    modes.add_argument("--power-continuation", nargs="?", const="both", choices=("both", "uniform", "clustered"),
                       help="Project two independently optimized splines without the discrete benchmark")
    modes.add_argument("--replay-uniform-projection", action="store_true",
                       help="Replay the uniform projection from an explicit --projection-seed")
    modes.add_argument("--quick", action="store_true", help="Check beta=1 using fresh uniform-knot controls")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--refinement-seed", type=Path, help="Explicitly reuse discrete refinement inputs")
    parser.add_argument("--projection-seed", type=Path, help="Explicitly reuse independent fits for projection only")
    args = parser.parse_args(argv)
    if args.replay_uniform_projection and args.projection_seed is None:
        parser.error("--replay-uniform-projection requires --projection-seed")
    output = output_directory(args.output, TASK)
    output.mkdir(parents=True, exist_ok=True)
    result = output / "results.json"
    case = load_case()
    if args.save_refined_sqp:
        save_refined_sqp(case, result)
        return
    if args.quick:
        quick_identity(case, result)
        return
    if args.power_continuation or args.replay_uniform_projection:
        selected = {"both": ("Uniform", CLUSTERED), "uniform": ("Uniform",), "clustered": (CLUSTERED,)}
        layouts = selected[args.power_continuation or "uniform"]
        seed_path = args.projection_seed
        if seed_path is None:
            finalize_verification(case, result, layouts=layouts)
        project_fits(case, result, layouts, seed_path=seed_path)
        return
    if args.independent_verification:
        finalize_verification(case, result)
        return

    if args.refinement_seed is None:
        archive = compute_refinement_seed(case)
        save_result(output / "refinement_seed.json", archive)
    else:
        archive = json.loads(args.refinement_seed.read_text(encoding="utf-8"))
    row = archive["discrete"]["3"]["best"]
    split = np.array(row["thickness_mm"])
    locations = np.asarray(archive["interface_locations_mm"])
    np.testing.assert_allclose(locations, split.cumsum()[:-1], rtol=0., atol=1e-12)
    interfaces = locations / split.sum()
    knots = np.r_[np.zeros(DEGREE+1), interfaces, np.ones(DEGREE+1)]
    if args.baseline_spline:
        baseline_spline(case, row, knots, interfaces)
        return
    if args.parameterization_refinement:
        records = []
        parameterization_refinement(case, archive, knots, interfaces, records=records)
        save_result(result, dict(parameterization_refinement=records))
        return
    finalize_verification(case, result, archive, knots, interfaces)
    if not args.finalize:
        from studies.example_04_graded_insulation.grayness import run as run_grayness

        project_fits(case, result, ("Uniform", CLUSTERED))
        run_grayness(output / "grayness" / "results.json", case=case)


if __name__ == "__main__":
    main()
