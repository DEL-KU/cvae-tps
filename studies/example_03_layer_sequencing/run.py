"""Run the source-verified baseline stack insulation studies from the repository root."""

import argparse

from itertools import product
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.thermal.cvae_enthalpy import CVAEEnthalpy1D
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.thermal.packed_materials import SourceCatalogTransient
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, _stationarity, minimize_mma
from cvae_tps.optimization.tps_optimization import (
    Evaluation, LayerVariables, RejectedDesign,
)


from cvae_tps.optimization.layered_insulation import (
    CAP, GEOMETRY_TOLERANCE_MM, IDS, NAMES, SETTINGS, THERMAL_TOLERANCE_K,
    PeakEvaluator, load_case, thermal_status,
)
from cvae_tps.paths import ARTIFACTS, output_directory

TASK = "example_03_layer_sequencing"
REFERENCE_RESULTS = ARTIFACTS / TASK / "scalability.json"
CONTINUOUS_COUNTS = (2, 3, 4, 6, 8)

BENCHMARK = np.array([9.791853153625667, 15.208146846374332])
BENCHMARK_MASS = 3.447303818036482
BENCHMARK_THREE = (1.070061250332435, 15.96668379453467, 7.963254955132867)
THRESHOLDS = (0., .9, .99, 1.)
VERTEX_TOLERANCE = 32 * np.finfo(float).eps

class ExistenceStage:
    """Apply the repository's nearest-site Gaussian score as an MMA constraint."""

    def __init__(self, thermal, threshold):
        self.thermal = thermal
        self.variables = thermal.variables
        self.threshold = threshold

    def evaluate(self, x, *, sensitivities=False):
        result = self.thermal.evaluate(x, sensitivities=sensitivities)
        band = self.thermal.decoder.bandwidth
        z = np.asarray(self.variables.design(x).latent)
        values, gradients = [], []
        for s, sites, point, weights in zip(self.variables.weight_slices, self.variables.coordinates,
                                            z, self.variables.weights(x)):
            difference = point - sites
            distances = np.linalg.norm(difference, axis=1)
            nearest = int(distances.argmin())
            gradient = np.zeros(len(x))
            if self.threshold == 0.:
                value = -1.
            elif self.threshold == 1.:
                # Zero distance is exactly the nearest vertex of the simplex.
                # Its barycentric deficit stays well scaled at that vertex.
                value = 1. - float(weights[nearest])
                gradient[s] = 1. if nearest == len(sites)-1 else 0.
                if nearest < len(sites)-1:
                    gradient[s.start + nearest] = -1.
            else:
                distance = distances[nearest]
                value = distance / band - np.sqrt(-2. * np.log(self.threshold))
                if distance > 0:
                    gradient[s] = (sites[:-1] - sites[-1]) @ difference[nearest] / (band * distance)
            values.append(value)
            gradients.append(gradient)
        combined = np.r_[result.values[:2], values, result.values[2:]]
        jacobian = (np.vstack((result.jacobian[:2], gradients, result.jacobian[2:]))
                    if sensitivities else None)
        return Evaluation(combined, jacobian, result.history, result.layer_extrema_K)


class SourceTransient(SourceCatalogTransient):
    """Configure the shared discrete catalog evaluator for the baseline stack load."""

    backend = "packed"

    def __init__(self, study, space=1, time=1, sublayer_elements=None):
        stack = study.reference.stack
        materials = [*study.materials, *study.fixed_before, *study.fixed_after]
        ids = np.arange(len(materials), dtype=np.int32)[len(study.materials):]
        layer_ids = np.r_[ids[:1], np.zeros(study.count, dtype=np.int32), ids[1:]]
        times = time_grid(((180., 1.), (3600., 5.)), refinement=time)
        flux = incident_flux(times, 180., 60000.)
        np.testing.assert_allclose(flux[::time], study.flux, atol=1e-9, rtol=0.)
        mesh = study.elements if sublayer_elements is None else np.r_[study.elements[:1], sublayer_elements,
                                                                       study.elements[study.count+1:]]
        super().__init__(materials, layer_ids, study.sublayers, study.thickness, mesh*space,
                         times, study.initial, flux, study.initial, study.emissivity,
                         stack.shapes, stack.weights, stack.solver_settings["nonlinear"], thickness_unit=1e-3)
        self.times = times
        self.forwards = self.adjoints = 0

    def run(self, ids, d):
        self.forwards += 1
        field, okay = self.forward(jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(d))
        if not bool(okay):
            raise RejectedDesign("Packed source Newton did not converge within material ranges")
        return field

    def differentiate(self, ids, d, field):
        self.adjoints += 1
        return np.asarray(self.adjoint(jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(d), field))


class SourceSizing:
    """Cache exact sampled rear peaks and analytical thickness gradients for one order."""

    def __init__(self, kernel, ids):
        self.kernel, self.ids = kernel, tuple(ids)
        self.density = np.asarray(kernel.rho)[np.asarray(ids)] * 1e-3
        self.cache = {}
        self.last = None

    def evaluate(self, d, adjoint=False):
        d = np.asarray(d, dtype=float)
        key = d.tobytes()
        if key not in self.cache or (adjoint and self.cache[key][1] is None
                                     and (self.last is None or self.last[0] != key)):
            field = self.kernel.run(self.ids, d)
            self.cache[key] = [float(field[:, -1].max()), None]
            self.last = key, field
        stored = self.cache[key]
        if adjoint and stored[1] is None:
            stored[1] = self.kernel.differentiate(self.ids, d, self.last[1])
        return stored[1] if adjoint else stored[0]

    def row(self, d, success):
        return dict(ids=self.ids, sequence=[NAMES[i] for i in self.ids], thickness_mm=np.asarray(d).tolist(),
                    insulation_mass=float(self.density @ d), peak_K=self.evaluate(d),
                    active_minimum=int(np.count_nonzero(np.asarray(d)<=1.+1e-5)), converged=bool(success))


def optimize_source(sizing, seeds, transform=None, seek_feasibility=True, *, polish=True, detailed=False):
    """Use analytic SQP thickness derivatives, retaining only audited feasible designs."""
    count = len(sizing.ids)
    mapping = np.eye(count) if transform is None else transform
    floor = 1./mapping.max(axis=0)
    upper = 25.-floor.sum()+floor
    bounds = list(zip(floor, upper))
    mass_gradient = sizing.density @ mapping
    candidates, starts = [], []

    def fit_geometry(y):
        y = np.clip(y, floor, upper)
        if y.sum() > 25.:
            y[np.argmax(y-floor)] -= y.sum()-25.
        return y

    def peak(y):
        return sizing.evaluate(mapping @ y)

    def gradient(y):
        return sizing.evaluate(mapping @ y, adjoint=True) @ mapping

    packing = {"type": "ineq", "fun": lambda y: 25.-y.sum(), "jac": lambda y: -np.ones(len(y))}
    thermal = {"type": "ineq", "fun": lambda y: CAP-peak(y), "jac": lambda y: -gradient(y)}

    def retain(y, success):
        y = fit_geometry(y) if polish else y
        if np.any(y < floor-GEOMETRY_TOLERANCE_MM) or y.sum() > 25.+GEOMETRY_TOLERANCE_MM:
            return
        if polish and thermal_status(peak(y)) == "infeasible" and peak(y)-CAP <= 5e-6:
            # Move an active optimizer endpoint to the feasible side of the
            # exact peak inequality, without introducing a temperature reserve.
            basis = np.eye(len(y))
            directions = [di for di, slack in zip(basis, upper-y) if min(25.-y.sum(), slack)>1e-7]
            directions += [basis[i]-basis[j] for i in range(len(y)) for j in range(len(y))
                           if i != j and upper[i]-y[i]>1e-7 and y[j]-floor[j]>1e-7]
            if directions:
                grad = gradient(y)
                direction = min(directions, key=lambda d: grad @ d)
                slope = float(grad @ direction)
                if slope < -1e-6:
                    delta = min(1e-4, (peak(y)-CAP+2e-9)/(-slope))
                    y = fit_geometry(y+delta*direction)
        if thermal_status(peak(y)) != "infeasible":
            candidates.append(sizing.row(mapping @ y, success))

    def run(seed, mass):
        began = perf_counter()
        f, a = sizing.kernel.forwards, sizing.kernel.adjoints
        iterations = 0

        def count_iteration(_):
            nonlocal iterations
            iterations += 1

        def record(success, nit, message, final=None):
            if detailed:
                starts.append(dict(phase="mass" if mass else "minimum_peak", success=bool(success),
                                   iterations=int(nit), status=str(message), seed_mm=(mapping @ seed).tolist(),
                                   final_mm=None if final is None else (mapping @ final).tolist(),
                                   forwards=sizing.kernel.forwards-f, adjoints=sizing.kernel.adjoints-a,
                                   wall_s=perf_counter()-began))
            else:
                starts.append((mass, bool(success), int(nit), str(message)))

        try:
            result = minimize((lambda y: mass_gradient @ y) if mass else peak, fit_geometry(seed),
                              jac=(lambda _: mass_gradient) if mass else gradient, bounds=bounds,
                              constraints=(packing, thermal) if mass else (packing,),
                              callback=count_iteration if detailed else None,
                              method="SLSQP", options={"ftol": 2e-9, "maxiter": 45})
            retain(result.x, result.success and mass)
            record(result.success, result.nit, result.message, result.x)
            return result.x
        except RejectedDesign as error:
            record(False, iterations, str(error))
            return None

    for seed in seeds:
        run(seed, True)
    if seek_feasibility and not candidates and sizing.cache:
        best = min(sizing.cache, key=lambda key: sizing.cache[key][0])
        nearest = np.linalg.lstsq(mapping, np.frombuffer(best), rcond=None)[0]
        for seed in (nearest, seeds[0]):
            restored = run(seed, False)
            if restored is not None and thermal_status(peak(fit_geometry(restored))) != "infeasible":
                run(restored, True)
                break
    # An earlier evaluable iterate can be useful when the final SQP step fails.
    for key, (value, _) in sizing.cache.items():
        thickness = np.frombuffer(key)
        if (thermal_status(value) != "infeasible" and thickness.min() >= 1.
                and thickness.sum() <= 25.+5e-13):
            candidates.append(sizing.row(thickness, False))
    if candidates:
        best = min(candidates, key=lambda item: item["insulation_mass"])
        equivalent = [row for row in candidates if row["converged"]
                      and row["insulation_mass"] <= best["insulation_mass"]+2e-8]
        if equivalent and not detailed:
            best = min(equivalent, key=lambda item: item["insulation_mass"])
    else:
        best = None
    return best, starts


LEGACY_DESIGNS = (
    ((0,), (25.,)), ((3,), (23.99044335812189,)),
    ((0, 1), (23.725524112667753, 1.)), ((0, 3), (23.992861426687117, 1.)),
    ((2, 0), tuple(BENCHMARK)), ((2, 1), (22.249680772293225, 2.7503192277067754)),
    ((2, 3), (12.089113400493522, 12.910886599506465)),
    ((3, 0), (1., 23.62810998058395)), ((3, 1), (22.774149947304398, 1.0000011039967132)),
    ((3, 2), (7.425881696968339, 17.57411830303166)),
)


def legacy_embeddings():
    """Represent every feasible Step 2 design, splitting either eligible pair member."""
    for ids, thickness in LEGACY_DESIGNS:
        if len(ids) == 1:
            yield ids, thickness, ids*3, np.full((3, 1), 1./3.)
        else:
            for index, value in enumerate(thickness):
                if value >= 2.:
                    labels = [0, 1]
                    labels.insert(index, index)
                    mapping = np.eye(2)[labels]
                    mapping[:, index] /= 2.
                    yield ids, thickness, tuple(ids[i] for i in labels), mapping


def verify_source_kernel(study, kernel):
    before = perf_counter()
    ids = (2, 0, 0)
    d = np.r_[BENCHMARK[0], BENCHMARK[1]/2, BENCHMARK[1]/2]
    for pair, lengths in ((ids, d), ((3, 1, 2), np.array([7.5, 9., 8.5]))):
        sizing = SourceSizing(kernel, pair)
        peak = sizing.evaluate(lengths)
        peak_reference = study.source(pair, lengths, backend="reference")["peak_K"]
        adjoint = sizing.evaluate(lengths, adjoint=True)
        signs = np.eye(3)*2e-4
        finite = np.array([(sizing.evaluate(lengths+step)-sizing.evaluate(lengths-step))/4e-4 for step in signs])
        np.testing.assert_allclose(peak, peak_reference, atol=2e-8, rtol=0.)
        np.testing.assert_allclose(adjoint, finite, atol=8e-5, rtol=3e-4)
        print("SOURCE_CHECK", json.dumps(dict(ids=pair, peak_delta_K=peak-peak_reference,
                                               max_adjoint_fd_error_K_mm=float(np.max(abs(adjoint-finite))))), flush=True)
    print("SOURCE_PREFLIGHT", json.dumps(dict(forwards=kernel.forwards, adjoints=kernel.adjoints,
                                               seconds=perf_counter()-before)), flush=True)


def refine_comparison(study, best_three, best_two):
    """Recheck the two architecture classes on doubled space/time resolution."""
    kernel = SourceTransient(study, space=2, time=2)
    started = perf_counter()
    rows = []
    for row in (best_three, best_two):
        sizing = SourceSizing(kernel, row["ids"])
        d = np.asarray(row["thickness_mm"])
        fixed = sizing.row(d, False)
        mapping = np.eye(3)
        ids = row["ids"]
        if (ids[0] == ids[1]) or (ids[1] == ids[2]):
            mapping = (np.array([[.5, 0.], [.5, 0.], [0., 1.]]) if ids[0] == ids[1]
                       else np.array([[1., 0.], [0., .5], [0., .5]]))
        warm = np.linalg.lstsq(mapping, d, rcond=None)[0]
        tuned, _ = optimize_source(sizing, [warm], transform=mapping)
        rows.append(dict(fixed=fixed, retuned=tuned, fixed_peak_change_K=fixed["peak_K"]-row["peak_K"]))
    print("REFINED_COMPARISON", json.dumps(dict(results=rows, forwards=kernel.forwards, adjoints=kernel.adjoints,
                                                seconds=perf_counter()-started,
                                                compile_s=kernel.compile_forward_s+kernel.compile_adjoint_s)), flush=True)
    return rows


def enumerate_three(study):
    kernel = SourceTransient(study)
    print("SOURCE_COMPILE", json.dumps(dict(forward_s=kernel.compile_forward_s,
                                             adjoint_s=kernel.compile_adjoint_s)), flush=True)
    verify_source_kernel(study, kernel)
    kernel.forwards = kernel.adjoints = 0
    seeds = [np.full(3, 25./3), *(np.full(3, 4.)+13.*row for row in np.eye(3))]
    started = perf_counter()
    feasible, attempts = [], []
    sequences = [ids for ids in product(range(4), repeat=3) if ids[0] != ids[1] and ids[1] != ids[2]]
    for index, ids in enumerate(sequences, 1):
        sizing = SourceSizing(kernel, ids)
        best, starts = optimize_source(sizing, seeds)
        attempts.extend(starts)
        if best is not None:
            feasible.append(best)
        if index % 6 == 0:
            print(f"Discrete orders checked {index}/{len(sequences)}, feasible {len(feasible)}", flush=True)
    print("DISCRETE_SEARCH_TOTAL", json.dumps(dict(sequences=len(sequences), feasible=len(feasible),
                                                    forwards=kernel.forwards, adjoints=kernel.adjoints,
                                                    optimization_attempts=len(attempts),
                                                    unsuccessful_attempts=sum(not item[1] for item in attempts),
                                                    seconds=perf_counter()-started)), flush=True)
    feasible.sort(key=lambda row: row["insulation_mass"])
    print("THREE_TOP_FIVE", json.dumps(feasible[:5]), flush=True)

    started, forwards, adjoints = perf_counter(), kernel.forwards, kernel.adjoints
    legacy, embeddings = [], 0
    for ids, thickness, representation, transform in legacy_embeddings():
        sizing = SourceSizing(kernel, representation)
        thickness = np.asarray(thickness)
        fixed = sizing.row(transform @ thickness, False)
        tuned, _ = optimize_source(sizing, [thickness], transform=transform, seek_feasibility=False)
        record = dict(original_ids=ids, fixed=fixed, retuned=tuned)
        embeddings += 1
        if ids in ((0,), (2, 0)):
            print("LEGACY_EMBEDDING", json.dumps(record), flush=True)
        if tuned is not None:
            legacy.append((ids, tuned))
    print("LEGACY_TOTAL", json.dumps(dict(embeddings=embeddings, forwards=kernel.forwards-forwards,
                                           adjoints=kernel.adjoints-adjoints,
                                           seconds=perf_counter()-started)), flush=True)
    best_two = min((row for ids,row in legacy if len(ids)==2), key=lambda row: row["insulation_mass"])
    overall = min([*feasible, *(row for _,row in legacy)], key=lambda row: row["insulation_mass"])
    print("DISCRETE_BENCHMARK", json.dumps(dict(overall=overall, best_two=best_two,
                                                 improvement_vs_two_pct=100*(1.-overall["insulation_mass"]/best_two["insulation_mass"]))), flush=True)
    if feasible:
        refine_comparison(study, feasible[0], best_two)
    return overall, best_two


class Study:
    def __init__(self, project=True, count=2, case=None):
        (self.options, self.sites, self.decoder, self.materials, fixed, thickness, elements,
         self.times, self.flux, self.initial, self.emissivity) = load_case() if case is None else case
        self.fixed_before, self.fixed_after = fixed[:1], fixed[2:]
        self.count = count
        self.sublayers = tuple(range(1, count+1))
        self.elements = np.r_[elements[0], np.repeat(elements[1], count), elements[2:]]
        self.thickness = np.r_[thickness[0], np.repeat(thickness[1]/count, count), thickness[2:]]
        self.thermal_benchmark_mass = BENCHMARK_MASS
        self.source_stacks = {}
        self.fixed_mass = sum(m.density * d for m, d in zip(fixed, thickness)) - fixed[1].density * thickness[1]
        self.mass_scale = self.materials[0].density * thickness[1]
        self.variables = LayerVariables([self.sites] * count, self.thickness[1:count+1],
                                        [[.001, .025-(count-1)*.001]] * count, .025)
        def make_stack(backend):
            materials = [*self.fixed_before, *([None]*count), *self.fixed_after]
            fixed = {i: m for i, m in enumerate(materials) if m is not None}
            decoders = [None if i in fixed else self.decoder for i in range(len(materials))]
            bounds = [m.bounds if m is not None else self.decoder.bounds for m in materials]
            return CVAEEnthalpy1D(
                self.decoder.model, self.decoder.parameters, self.decoder.normalization,
                np.tile(self.sites[0], (len(materials), 1)), bounds, self.thickness, self.elements,
                reference_temperature=self.initial, enthalpy_order=self.options["enthalpy_order"],
                catalog_decoder=decoders, fixed_materials=fixed, project_conductivity=project,
                projected_heat_capacity=True, backend=backend, solver_settings=SETTINGS)
        self.reference = self.make_evaluator(make_stack("reference"))
        self.evaluator = self.make_evaluator(make_stack("packed"))

    def make_evaluator(self, stack):
        return PeakEvaluator(stack, self.variables, self.times, self.flux, self.initial,
                             self.emissivity, self.mass_scale, self.sublayers, self.decoder)

    def start(self, pair, thickness_mm=None):
        if thickness_mm is None:
            thickness_mm = self.thickness[1:self.count+1] * 1000.
        weights = np.eye(len(NAMES))[list(pair)] if np.ndim(pair) == 1 else pair
        return self.variables.pack(np.array(thickness_mm) / 1000. / self.variables.baseline_m, weights)

    def source(self, pair, thickness_mm, backend="packed"):
        if (pair, backend) not in self.source_stacks:
            materials = [*self.fixed_before, *(self.materials[i] for i in pair), *self.fixed_after]
            self.source_stacks[pair, backend] = Enthalpy1D(
                materials, self.thickness, self.elements, solver_settings=SETTINGS, backend=backend)
        stack = self.source_stacks[pair, backend]
        design = stack.design._replace(
            thickness=stack.design.thickness.at[1:self.count+1].set(np.asarray(thickness_mm)/1000.))
        result = stack.run(self.initial, self.times, incident_flux=self.flux, ambient=self.initial,
                           emissivity=self.emissivity, design=design)
        peak = float(result.temperature[:, -1].max())
        mass = sum(self.materials[i].density * d/1000. for i, d in zip(pair, thickness_mm))
        return dict(peak_K=peak, delta_to_cap_K=peak-CAP, thermal_status=thermal_status(peak),
                    insulation_mass=mass, tps_mass=mass+self.fixed_mass,
                    mass_gap_pct=100*(mass/self.thermal_benchmark_mass-1),
                    interface_error_mm=thickness_mm[0]-BENCHMARK[0])

    def verify(self, benchmark=False):
        interiors = ([[.40, .15, .30, .15], [.20, .30, .15, .35], [.15, .22, .38, .25]],
                     [[.15, .40, .15, .30], [.35, .10, .25, .30], [.23, .27, .31, .19]])
        ids, lengths = ((2, 0), BENCHMARK) if self.count == 2 else ((3, 2, 0), BENCHMARK_THREE)
        x = np.asarray(self.start(ids, lengths))
        flux = jnp.asarray(self.flux)
        scales = np.array([self.mass_scale, CAP])

        def compiled(fn):
            started = perf_counter()
            result = fn.lower(x, flux).compile()
            elapsed = perf_counter()-started
            return lambda point: result(point, flux), elapsed

        pf, pf_compile = compiled(self.evaluator._response)
        pg, pg_compile = compiled(self.evaluator._response_and_jacobian)
        rf, rf_compile = compiled(self.reference._response)
        rg, rg_compile = compiled(self.reference._response_and_jacobian)
        source = SourceTransient(self)
        source_ids = jnp.asarray(ids, dtype=jnp.int32)
        source_d = jnp.asarray(lengths, dtype=jnp.float64)
        source_field, source_valid = source.forward(source_ids, source_d)
        if not bool(source_valid):
            raise RuntimeError("Packed source benchmark failed the energy check")
        np.testing.assert_allclose(source_field, pf(x)[1][0].temperature, rtol=0., atol=2e-8)
        source_gradient = np.asarray(source.adjoint(source_ids, source_d, source_field))

        cases = [("discrete optimum", x, False), ("homogeneous LI-900", self.start((0,)*self.count), False)]
        cases += [(f"fractional {i}", self.start(weights[:self.count]), True)
                  for i,weights in enumerate(interiors, 1)]
        rng = np.random.default_rng(42)
        dt = np.diff(self.times)
        absorbed = dt @ self.flux[1:]
        for label, point, fractional in cases:
            values, (history, extrema), jacobian = jax.device_get(pg(point))
            reference, (rh, ref_extrema), ref_jac = jax.device_get(rg(point))
            if not all(row["within_range"] for row in self.reference.stack.audit_ranges(rh.temperature)):
                raise RuntimeError(f"{label}: unsupported temperature or failed energy check")
            np.testing.assert_allclose(history.temperature, rh.temperature, rtol=0., atol=2e-8)
            np.testing.assert_allclose(extrema, ref_extrema, rtol=0., atol=2e-8)
            np.testing.assert_allclose(values, reference, rtol=0., atol=6e-11)
            np.testing.assert_allclose(jacobian, ref_jac, rtol=2e-6, atol=2e-9)
            if label == "discrete optimum":
                gradient = jacobian[1, :self.count]*CAP/(1000.*self.variables.baseline_m)
                discrepancy = float(np.max(abs(gradient-source_gradient)))
                np.testing.assert_allclose(gradient, source_gradient, rtol=2e-8, atol=2e-8)
                print("SOURCE_CATALOG_CHECK", json.dumps(dict(
                    peak_delta_K=float(history.temperature[:, -1].max()-source_field[:, -1].max()),
                    max_thickness_gradient_delta_K_mm=discrepancy)), flush=True)
            stored = history.stored_energy-history.stored_energy[0]
            reference_stored = rh.stored_energy-rh.stored_energy[0]
            np.testing.assert_allclose(stored, reference_stored, rtol=0., atol=3e-6)
            balance = np.max(np.abs(np.cumsum(dt*history.heat_in)-stored[1:]))/absorbed
            ref_balance = np.max(np.abs(np.cumsum(dt*rh.heat_in)-reference_stored[1:]))/absorbed
            if max(balance, ref_balance) >= 1e-10:
                raise RuntimeError(f"{label}: cumulative energy balance failed")

            directions = [("thickness", np.r_[rng.normal(size=self.count), np.zeros(len(point)-self.count)])]
            if fractional:
                directions.append(("latent simplex", np.r_[np.zeros(self.count), rng.normal(size=len(point)-self.count)]))
            direction_errors = {}
            for kind, direction in directions:
                direction /= np.linalg.norm(direction)
                step = 2e-5*direction
                analytic = jacobian[:2] @ direction
                for name, forward in (("packed", pf), ("shared", rf)):
                    finite = (np.asarray(forward(point+step)[0][:2])-np.asarray(forward(point-step)[0][:2]))/4e-5
                    np.testing.assert_allclose(analytic, finite, rtol=4e-4, atol=5e-7)
                    direction_errors[f"{kind}, {name}"] = (abs(analytic-finite)*scales).tolist()
            print("PACKED_CVAE_CHECK", json.dumps(dict(
                case=label, maximum_history_K=float(np.max(abs(history.temperature-rh.temperature))),
                rear_peak_delta_K=float((values[1]-reference[1])*CAP),
                mass_delta_kg_m2=float((values[0]-reference[0])*self.mass_scale),
                stored_energy_delta_J_m2=float(np.max(abs(stored-reference_stored))),
                relative_energy_error=[float(balance), float(ref_balance)],
                thickness_gradient_error=(np.max(abs(jacobian[:2, :self.count]-ref_jac[:2, :self.count]),
                                                 axis=1)*scales).tolist(),
                latent_weight_gradient_error=(np.max(abs(jacobian[:2, self.count:]-ref_jac[:2, self.count:]),
                                                     axis=1)*scales).tolist(),
                centered_directional_errors=direction_errors)), flush=True)
        if benchmark:
            self.benchmark(x, source, source_ids, source_d, pf, pg, rf, rg,
                           (pf_compile, pg_compile, rf_compile, rg_compile))

    def benchmark(self, x, source, ids, d, pf, pg, rf, rg, compilation):
        """Compare warm evaluations with the same geometry and synchronized outputs."""
        def source_combined():
            field, valid = source.forward(ids, d)
            mass = source.rho[ids] @ d * 1e-3
            return field, valid, mass, field[:, -1].max(), source.adjoint(ids, d, field)

        def median(fn, repeat=5):
            for _ in range(2):
                jax.block_until_ready(fn())
            samples = []
            for _ in range(repeat):
                started = perf_counter()
                jax.block_until_ready(fn())
                samples.append(perf_counter()-started)
            return float(np.median(samples))

        measurements = (
            ("packed source catalog", lambda: source.forward(ids, d), source_combined,
             (source.compile_forward_s, source.compile_adjoint_s)),
            ("shared reference CVAE", lambda: rf(x), lambda: rg(x), compilation[2:]),
            ("shared packed CVAE", lambda: pf(x), lambda: pg(x), compilation[:2]),
        )
        timings = {}
        for name, forward, combined, compile_seconds in measurements:
            wall = [median(forward), median(combined)]
            timings[name] = wall
            print("PACKED_CVAE_BENCHMARK", json.dumps(dict(path=name, forward_median_s=wall[0],
                                                         combined_median_s=wall[1],
                                                         compile_forward_and_gradient_s=compile_seconds)), flush=True)
        original, new = (timings[name] for name in ("shared reference CVAE", "shared packed CVAE"))
        print("PACKED_CVAE_SPEEDUP", json.dumps(dict(reference_over_packed=list(np.asarray(original)/new))), flush=True)

    def report(self, number, initial, x, opt, iterations, seconds):
        thickness = np.asarray(self.variables.design(x).thickness) * 1000.
        weights = np.asarray(self.variables.weights(x))
        coordinates = np.asarray(self.variables.design(x).latent)
        distances = np.linalg.norm(coordinates[:, None, :] - self.sites[None, :, :], axis=-1)
        nearest = distances.argmin(axis=1)
        direct = np.max(abs(weights-np.eye(len(NAMES))[nearest]), axis=1) <= VERTEX_TOLERANCE
        minimum = np.min(distances, axis=1)
        mass = self.evaluator.areal_mass(x)
        result = self.evaluator.evaluate(x)
        peak = float(result.history.temperature[:, -1].max())
        if direct.all():
            try:
                source_report = self.source(tuple(nearest), thickness)
            except (ValueError, jax.errors.JaxRuntimeError) as error:
                source_report = {"error": str(error).strip().splitlines()[-1]}
            source_report["type"] = "direct source check"
        else:
            source_report = {"type": "fractional CVAE properties", "peak_K": peak,
                             "thermal_status": thermal_status(peak)}
        final = [NAMES[i] if d else "fractional" for i,d in zip(nearest,direct)]
        merged = []
        for name, length in zip(final, thickness):
            if merged and name != "fractional" and name == merged[-1][0]:
                merged[-1][1] += length
            else:
                merged.append([name, length])
        record = dict(start=number, initial=initial, final=final, merged=merged,
                      nearest=[NAMES[i] for i in nearest], thickness_mm=thickness.tolist(), insulation_mass=mass,
                      tps_mass=mass+self.fixed_mass, mass_gap_pct=100*(mass/self.thermal_benchmark_mass-1),
                      interface_error_mm=thickness[0]-BENCHMARK[0], weights=weights.tolist(), latent=coordinates.tolist(),
                      all_site_distances=distances.tolist(), existence=np.exp(-.5*(minimum/self.decoder.bandwidth)**2).tolist(),
                      peak_K=peak, delta_to_cap_K=peak-CAP, thermal_status=thermal_status(peak),
                      geometry_residuals=result.values[2:].tolist(),
                      convergence=opt.message, success=opt.success, iterations=iterations,
                      forwards=self.evaluator.solves, adjoints=self.evaluator.adjoints, seconds=seconds,
                      source=source_report)
        record["mass_reference_kg_m2"] = self.thermal_benchmark_mass
        print("RESULT", json.dumps(record), flush=True)
        return record

    def run(self, selected):
        if self.count == 2:
            starts = ((0, 0), (2, 2), (0, 2), (3, 1), [[.40, .15, .30, .15], [.20, .30, .15, .35]])
        else:
            starts = ((0, 0, 0), (2, 2, 2), (0, 3, 2), (3, 1, 0),
                      [[.40, .15, .30, .15], [.20, .30, .15, .35], [.15, .22, .38, .25]])
        options = {key: self.options[key] for key in ("move_fraction", "max_iterations", "step_tolerance")}
        tolerances = np.full(1+self.count+len(self.variables.linear_names), FEASIBILITY_TOLERANCE)
        tolerances[0] = THERMAL_TOLERANCE_K/CAP
        latest = selected or range(1, len(starts)+1)
        totals = np.zeros(3)
        records = []
        for number in latest:
            pair = starts[number-1]
            initial = [NAMES[i] for i in pair] if np.ndim(pair) == 1 else pair
            x = self.start(pair)
            self.evaluator.reset_evaluations()
            started = perf_counter()
            iterations = 0
            print(f"Start {number}: {initial}, {25/self.count:.8g} mm per sublayer", flush=True)
            for threshold in THRESHOLDS:
                stage = ExistenceStage(self.evaluator, threshold)
                before = perf_counter()
                try:
                    opt = minimize_mma(stage, x, feasibility_tolerance=tolerances, **options)
                except RejectedDesign as error:
                    print(f"Start {number}, threshold {threshold:g}: unevaluable start ({error}), "
                          f"{self.evaluator.solves} forwards, {self.evaluator.adjoints} adjoints, "
                          f"{perf_counter()-started:.1f} s", flush=True)
                    break
                x = opt.x
                iterations += opt.nit
                print(f"Start {number}, threshold {threshold:g}: {opt.message}, {opt.nit} iterations, "
                      f"{perf_counter()-before:.1f} s, constraints {opt.iterates[-1][1][1:5]}, "
                      f"weights {np.array(self.variables.weights(x)).round(8).tolist()}", flush=True)
            else:
                seconds = perf_counter()-started
                records.append(self.report(number, initial, x, opt, iterations, seconds))
            totals += [self.evaluator.solves, self.evaluator.adjoints, perf_counter()-started if not records or records[-1]["start"] != number else seconds]
        print("CVAE_SEARCH_TOTAL", json.dumps(dict(forwards=int(totals[0]), adjoints=int(totals[1]),
                                                   seconds=totals[2], starts=len(latest))), flush=True)
        return records


def merged_regions(names, thickness):
    regions = []
    for name, length in zip(names, thickness):
        if regions and name == regions[-1][0] and name != "fractional":
            regions[-1][1] += float(length)
        else:
            regions.append([name, float(length)])
    return regions


def source_endpoint(study, row):
    d = np.asarray(row["thickness_mm"])
    peak = row["peak_K"]
    geometry = dict(total_mm=float(d.sum()-25.), minimum_mm=(1.-d).tolist(),
                    upper_mm=(d-(26.-len(d))).tolist())
    merged = merged_regions(row["sequence"], d)
    return dict(row, tps_mass=row["insulation_mass"]+study.fixed_mass, total_mm=float(d.sum()),
                merged=merged, physical_regions=len(merged), delta_to_cap_K=peak-CAP,
                thermal_feasible=thermal_status(peak) != "infeasible",
                geometry_feasible=max(geometry["total_mm"], *geometry["minimum_mm"],
                                      *geometry["upper_mm"]) <= GEOMETRY_TOLERANCE_MM,
                geometry_residuals=geometry)


def discrete_sequences(count):
    return [ids for ids in product(range(len(NAMES)), repeat=count)
            if all(a != b for a, b in zip(ids, ids[1:]))]


def counts(records):
    keys = ("iterations", "forwards", "adjoints", "wall_s")
    return {key: sum(row[key] for row in records) for key in keys}


def inherited_layouts(count, parents, previous=()):
    evaluated = {(tuple(row["ids"]), tuple(row["thickness_mm"])) for row in previous}
    for parent in parents:
        d = np.asarray(parent["thickness_mm"])
        for pieces in product(range(1, count+1), repeat=len(d)):
            if sum(pieces) != count or np.any(d+GEOMETRY_TOLERANCE_MM < np.asarray(pieces)):
                continue
            ids = tuple(np.repeat(parent["ids"], pieces).tolist())
            split = np.repeat(d/np.asarray(pieces), pieces)
            np.testing.assert_allclose([sum(v) for v in np.split(split, np.cumsum(pieces)[:-1])],
                                       d, rtol=0., atol=2e-13)
            key = ids, tuple(split)
            if key not in evaluated:
                evaluated.add(key)
                yield ids, split, parent


def inherited_designs(study, kernel, layouts):
    """Reevaluate representable lower-region designs without repeating a search."""
    before = perf_counter()
    f, a = kernel.forwards, kernel.adjoints
    rows = []
    for ids, split, parent in layouts:
        count = len(parent["ids"])
        try:
            record = source_endpoint(study, SourceSizing(kernel, ids).row(split, False))
            rows.append(dict(record, inherited_from=count, parent_peak_K=parent["peak_K"],
                             mesh_peak_delta_K=record["peak_K"]-parent["peak_K"]))
        except RejectedDesign as error:
            rows.append(dict(ids=ids, thickness_mm=split.tolist(), inherited_from=count, error=str(error)))
    return rows, dict(embeddings=len(rows), forwards=kernel.forwards-f, adjoints=kernel.adjoints-a,
                      wall_s=perf_counter()-before)


def discrete_scalability(study, section, parent_designs, checkpoint):
    n = study.count
    if "incremental" in section:
        return
    kernel = SourceTransient(study)
    compile_time = dict(forward_s=kernel.compile_forward_s, adjoint_s=kernel.compile_adjoint_s)
    section.setdefault("compilation", []).append(compile_time)
    records = section.setdefault("sequences", {})
    seeds = [np.full(n, 25./n)]
    if n > 1:
        seeds.extend(np.full(n, 4.)+(25.-4.*n)*row for row in np.eye(n))
    probe_d = np.full(n, 25./n)
    probe_ids = (0,)*n
    probe = SourceSizing(kernel, probe_ids)
    warm = perf_counter()
    probe.evaluate(probe_d)
    probe.evaluate(probe_d, adjoint=True)
    section.setdefault("warmup", []).append(dict(forwards=kernel.forwards, adjoints=kernel.adjoints,
                                                 wall_s=perf_counter()-warm))
    assert kernel.backend == "packed"
    sequences = discrete_sequences(n)
    print(f"Discrete N={n}, {len(sequences)} sequences, backend {kernel.backend}", flush=True)
    section["backend"] = kernel.backend
    for index, ids in enumerate(sequences, 1):
        key = ",".join(map(str, ids))
        if key in records:
            continue
        before = perf_counter()
        f, a = kernel.forwards, kernel.adjoints
        best, runs = optimize_source(SourceSizing(kernel, ids), seeds, polish=False, detailed=True)
        records[key] = dict(sequence=[NAMES[i] for i in ids], attempts=runs,
                            iterations=sum(row["iterations"] for row in runs),
                            forwards=kernel.forwards-f, adjoints=kernel.adjoints-a, wall_s=perf_counter()-before,
                            best=None if best is None else source_endpoint(study, best))
        if index % 6 == 0 or index == len(sequences):
            print(f"Discrete N={n}: {index}/{len(sequences)} sequences complete", flush=True)
            checkpoint()
    feasible = [row["best"] for row in records.values() if row["best"] is not None
                and row["best"]["thermal_feasible"] and row["best"]["geometry_feasible"]]
    inherited, verification = inherited_designs(study, kernel, inherited_layouts(n, parent_designs))
    active = feasible + [row for row in inherited if row.get("thermal_feasible") and row["geometry_feasible"]]
    section.update(incremental=dict(counts(records.values()), sequences=len(records),
                                    feasible_sequences=len(feasible)),
                   exact_best=min(feasible, key=lambda row: row["insulation_mass"], default=None),
                   inherited=inherited, inheritance_verification=verification,
                   best=min(active, key=lambda row: row["insulation_mass"], default=None))
    checkpoint()
    print("DISCRETE_N", json.dumps(dict(n=n, **section["incremental"], best=section["best"])), flush=True)


def scalability_starts(n):
    heterogeneous = {2: ((0, 2), (3, 1)), 3: ((0, 3, 2), (3, 1, 0)),
                     4: ((0, 3, 2, 1), (3, 1, 0, 2))}
    interior = ([.40, .15, .30, .15], [.20, .30, .15, .35], [.15, .22, .38, .25], [.23, .27, .31, .19])
    starts = heterogeneous[n] if n < 4 else tuple((pattern*2)[:n] for pattern in heterogeneous[4])
    return ((0,)*n, (2,)*n, *starts, (interior*2)[:n])


def source_check(study, kernel, ids, d):
    sizing = SourceSizing(kernel, ids)
    before = perf_counter()
    try:
        result = source_endpoint(study, sizing.row(d, False))
        field = np.asarray(sizing.last[1])
        rear = field[:, -1]
        result["peak_time_s"] = float(kernel.times[rear.argmax()])
        offsets = np.r_[0, np.cumsum(np.asarray(kernel.counts))]
        result["layer_temperature_ranges_K"] = [[float(field[:, lo:hi+1].min()),
                                                  float(field[:, lo:hi+1].max())]
                                                 for lo, hi in zip(offsets, offsets[1:])]
    except RejectedDesign as error:
        result = dict(ids=list(ids), thickness_mm=np.asarray(d).tolist(), error=str(error), thermal_feasible=False)
    return dict(result, wall_s=perf_counter()-before, backend=kernel.backend)


def output_mesh_metadata(case, data):
    for key, section in data["discrete"].items():
        n = int(key)
        elements = np.r_[case[6][:1], np.repeat(case[6][1], n), case[6][2:]]
        section["mesh"] = dict(elements_by_layer=elements.tolist(), nodes=int(elements.sum()+1),
                               time_steps=len(case[7])-1, thickness_bounds_mm=[1., 26.-n])
        earlier = [data["discrete"][str(i)] for i in range(1, n+1)]
        section["compilation_s"] = sum(sum(row.values()) for row in section["compilation"])
        section["cumulative_compilation_s"] = sum(sum(row.values()) for item in earlier for row in item["compilation"])
    data["source_multistart"] = dict(rule="Equal split and one biased split per layer when N>1",
                                    biased_floor_mm=4., slsqp_ftol=2e-9, slsqp_maxiter=45)
    data["fixed_layers"] = [dict(role="fixed source", material=m.name, thickness_mm=float(d*1000),
                                bounds_K=list(m.bounds)) for i, (m, d) in enumerate(zip(case[4], case[5])) if i != 1]
    data["initial_and_ambient_K"] = case[9]
    data["emissivity"] = case[10]
    data["cv_enthalpy_order"] = case[0]["enthalpy_order"]
    data["eligible_temperature_bounds_K"] = {name: list(material.bounds)
                                             for name, material in zip(NAMES, case[3])}
    if "1" in data["discrete"]:
        data["baseline_source_check"] = data["discrete"]["1"]["sequences"]["0"]["best"]


def discrete_stationarity(study, kernel, row):
    d = np.asarray(row["thickness_mm"])
    sizing = SourceSizing(kernel, row["ids"])
    peak = sizing.evaluate(d)
    grad = sizing.evaluate(d, adjoint=True)
    values = np.r_[row["insulation_mass"]/study.mass_scale, (peak-CAP)/CAP, d.sum()/25.-1.]
    jacobian = np.vstack((sizing.density/study.mass_scale, grad/CAP, np.full(len(d), 1./25.)))
    box_min, box_max = np.ones(len(d)), np.full(len(d), 26.-len(d))
    tol = study.options["step_tolerance"]
    residual = float(_stationarity(d, Evaluation(values, jacobian, None, None),
                                   box_min, box_max, box_max-box_min, tol))
    return dict(residual=residual if np.isfinite(residual) else None, tolerance=tol,
                stationary=bool(residual <= tol), rechecked_peak_K=peak)


def continuous_endpoint(study, x, tolerances):
    e, variables = study.evaluator, study.variables
    stage = ExistenceStage(e, THRESHOLDS[-1])
    result = stage.evaluate(x, sensitivities=True)
    design = variables.design(x)
    d = np.asarray(design.thickness)*1000.
    latent = np.asarray(design.latent)
    weights = np.asarray(variables.weights(x))
    distances = np.linalg.norm(latent[:, None, :]-study.sites[None, :, :], axis=-1)
    nearest = distances.argmin(axis=1)
    direct = np.max(abs(weights-np.eye(len(NAMES))[nearest]), axis=1) <= VERTEX_TOLERANCE
    names = [NAMES[i] if exact else "fractional" for i, exact in zip(nearest, direct)]
    scores = np.exp(-.5*(distances.min(axis=1)/study.decoder.bandwidth)**2)
    rear = np.asarray(result.history.temperature[:, -1])
    peak = float(rear.max())
    mass = float(result.values[0]*study.mass_scale)
    residual = float(_stationarity(x, result, variables.lower, variables.upper,
                                   variables.upper-variables.lower, study.options["step_tolerance"]))
    affine = {name: float(value) for name, value in zip(variables.linear_names, result.values[1+1+study.count:])}
    merged = merged_regions(names, d)
    geometry = dict(total_mm=float(d.sum()-25.), minimum_mm=(1.-d).tolist(),
                    upper_mm=(d-(26.-len(d))).tolist(), simplex_affine=affine,
                    weight_lower=(-weights).tolist(), weight_upper=(weights-1.).tolist())
    peak_okay = thermal_status(peak) != "infeasible"
    geometry_okay = (max(geometry["total_mm"], *geometry["minimum_mm"], *geometry["upper_mm"])
                     <= GEOMETRY_TOLERANCE_MM and np.all(weights >= -FEASIBILITY_TOLERANCE)
                     and np.all(weights <= 1.+FEASIBILITY_TOLERANCE))
    return dict(final=names, merged=merged, physical_regions=len(merged), nearest=[NAMES[i] for i in nearest],
                direct_ids=nearest.tolist() if direct.all() else None, thickness_mm=d.tolist(),
                insulation_mass=mass, tps_mass=mass+study.fixed_mass, total_mm=float(d.sum()),
                peak_K=peak, peak_time_s=float(study.times[rear.argmax()]), delta_to_cap_K=peak-CAP,
                thermal_feasible=peak_okay, geometry_feasible=bool(geometry_okay),
                existence_feasible=bool(np.all(result.values[2:2+study.count] <= tolerances[1:1+study.count])),
                existence_scores=scores.tolist(), existence_score_residuals=(1.-scores).tolist(),
                final_existence_constraint_residuals=result.values[2:2+study.count].tolist(),
                geometry_residuals=geometry, normalized_constraint_residuals=result.values[1:].tolist(),
                layer_temperature_ranges_K=result.layer_extrema_K.tolist(), weights=weights.tolist(),
                latent=latent.tolist(), all_site_distances=distances.tolist(),
                stationarity_residual=residual if np.isfinite(residual) else None,
                stationary=bool(residual <= study.options["step_tolerance"]))


def compile_scalability_evaluator(study):
    """Compile the two evaluation modes before the timed searches and verify their gradients."""
    e = study.evaluator
    assert e.stack.backend == "packed"
    x = np.asarray(study.start(scalability_starts(study.count)[-1]))
    compiled = {}
    for name in ("_response", "_response_and_jacobian"):
        started = perf_counter()
        executable = getattr(e, name).lower(x, e.flux).compile()
        compiled[name] = perf_counter()-started
        setattr(e, name, executable)
    started = perf_counter()
    reference = e.evaluate(x, sensitivities=True)
    ExistenceStage(e, THRESHOLDS[-1]).evaluate(x, sensitivities=True)
    rng = np.random.default_rng(42)
    errors = {}
    for name, slots in (("thickness", slice(0, study.count)), ("material", slice(study.count, None))):
        direction = np.zeros_like(x)
        direction[slots] = rng.normal(size=direction[slots].size)
        direction /= np.linalg.norm(direction)
        step = 2e-5*direction
        centered = (e.evaluate(x+step).values-e.evaluate(x-step).values)/4e-5
        exact = reference.jacobian @ direction
        np.testing.assert_allclose(exact, centered, atol=5e-7, rtol=4e-4)
        errors[name] = dict(mass_kg_m2=float(abs(exact[0]-centered[0])*study.mass_scale),
                            peak_K=float(abs(exact[1]-centered[1])*CAP))
    warm = dict(forwards=e.solves, adjoints=e.adjoints, wall_s=perf_counter()-started, centered_errors=errors)
    e.reset_evaluations()
    return dict(forward_s=compiled["_response"], combined_s=compiled["_response_and_jacobian"]), warm


def run_scalability_start(study, number, start):
    start_labels = [NAMES[i] for i in start] if np.ndim(start) == 1 else "interior"
    x = np.asarray(study.start(start))
    e = study.evaluator
    e.reset_evaluations()
    tolerances = np.full(1+study.count+len(study.variables.linear_names), FEASIBILITY_TOLERANCE)
    tolerances[0] = THERMAL_TOLERANCE_K/CAP
    options = {key: study.options[key] for key in ("move_fraction", "max_iterations", "step_tolerance")}
    started = perf_counter()
    stages = []
    for threshold in THRESHOLDS:
        before = perf_counter()
        f, a = e.solves, e.adjoints
        try:
            opt = minimize_mma(ExistenceStage(e, threshold), x, feasibility_tolerance=tolerances, **options)
        except RejectedDesign as error:
            stages.append(dict(threshold=threshold, iterations=0, forwards=e.solves-f, adjoints=e.adjoints-a,
                               wall_s=perf_counter()-before, success=False, status=str(error)))
            break
        x = opt.x
        stages.append(dict(threshold=threshold, iterations=opt.nit, forwards=e.solves-f, adjoints=e.adjoints-a,
                           wall_s=perf_counter()-before, success=bool(opt.success), status=opt.message,
                           rejected_trials=sum(trial[-1] != "accepted" for trial in opt.trials),
                           trace=[[point.tolist(), values.tolist()] for point, values in opt.iterates]))
        print(f"CVAE N={study.count} start {number}, threshold {threshold:g}: "
              f"{opt.nit} iterations, {stages[-1]['wall_s']:.1f} s, {opt.message}", flush=True)
    elapsed = perf_counter()-started
    f, a = e.solves, e.adjoints
    try:
        endpoint = continuous_endpoint(study, x, tolerances)
    except RejectedDesign as error:
        endpoint = dict(error=str(error))
    return dict(start=number, initial=start_labels, initial_weights=np.asarray(study.variables.weights(
                    study.start(start))).tolist(), initial_thickness_mm=[25./study.count]*study.count,
                stages=stages, endpoint=endpoint, completed_continuation=len(stages) == len(THRESHOLDS)
                and "trace" in stages[-1], success=stages[-1]["success"], status=stages[-1]["status"],
                iterations=sum(row["iterations"] for row in stages), forwards=f, adjoints=a, wall_s=elapsed)


def continuous_scalability(case, data, checkpoint, *, quick=False):
    output_mesh_metadata(case, data)
    checkpoint()
    for n in ((2,) if quick else CONTINUOUS_COUNTS):
        study = Study(count=n, case=case)
        discrete = data["discrete"].get(str(n))
        section = data["continuous"].setdefault(str(n), {})
        if "total" in section:
            continue
        parents = [row["best"] for i in range(1, n) if str(i) in data["discrete"]
                   for row in data["discrete"][str(i)]["sequences"].values()
                   if row["best"] and row["best"]["thermal_feasible"] and row["best"]["geometry_feasible"]]
        missing = list(inherited_layouts(n, parents, discrete["inherited"])) if discrete else []
        source = SourceTransient(study) if missing else None
        if missing:
            inherited, extra = inherited_designs(study, source, missing)
            verification = discrete["inheritance_verification"]
            verification.setdefault("embeddings", len(discrete["inherited"]))
            for key, value in extra.items():
                verification[key] += value
            discrete["inherited"].extend(inherited)
            feasible = [row for row in [discrete["best"], *inherited]
                        if row and row.get("thermal_feasible") and row["geometry_feasible"]]
            discrete["best"] = min(feasible, key=lambda row: row["insulation_mass"])
            checkpoint()
        starts = scalability_starts(n)
        if quick:
            starts = starts[:1]
        print(f"Continuous N={n}, {len(starts)} starts, backend {study.evaluator.stack.backend}", flush=True)
        section["backend"] = study.evaluator.stack.backend
        section["optimizer_trace_columns"] = ["normalized_design", "normalized_objective_and_constraints"]
        compile_time, warm = compile_scalability_evaluator(study)
        section.setdefault("compilation", []).append(compile_time)
        section.setdefault("warmup", []).append(warm)
        runs = section.setdefault("runs", {})
        for number, initial in enumerate(starts, 1):
            if str(number) not in runs:
                runs[str(number)] = run_scalability_start(study, number, initial)
                checkpoint()
        exact = [row["endpoint"] for row in runs.values() if row["endpoint"].get("direct_ids") is not None]
        if source is None:
            source = SourceTransient(study)
        checked = source.forwards
        if exact:
            for endpoint in exact:
                check = source_check(study, source, endpoint["direct_ids"], endpoint["thickness_mm"])
                if "peak_K" in check:
                    check["peak_minus_cvae_K"] = check["peak_K"]-endpoint["peak_K"]
                endpoint["source"] = check
                if n >= 6:
                    regions = merged_regions(endpoint["direct_ids"], endpoint["thickness_mm"])
                    ids, widths = zip(*regions)
                    merged = Study(count=len(regions), case=case)
                    endpoint["source_merged"] = source_check(merged, SourceTransient(merged), ids, widths)
                    groups = np.split(np.asarray(endpoint["direct_ids"]),
                                      np.flatnonzero(np.diff(endpoint["direct_ids"]))+1)
                    counts_by_region = [len(group)*case[6][1] for group in groups]
                    matched = SourceTransient(merged, sublayer_elements=counts_by_region)
                    endpoint["source_merged_matched_element_count"] = source_check(merged, matched, ids, widths)
        verification_started = perf_counter()
        f, a = source.forwards, source.adjoints
        if discrete:
            discrete["best_stationarity"] = discrete_stationarity(study, source, discrete["best"])
            discrete["stationarity_verification"] = dict(forwards=source.forwards-f, adjoints=source.adjoints-a,
                                                         wall_s=perf_counter()-verification_started)
        section["source_verification_compilation_s"] = source.compile_forward_s+source.compile_adjoint_s
        section["source_verification_forwards"] = f-checked
        benchmark_mass = discrete["best"]["insulation_mass"] if discrete else None
        admissible, certified, fractional = [], [], []
        for run in runs.values():
            end = run["endpoint"]
            if "insulation_mass" not in end:
                continue
            if benchmark_mass is not None:
                end["mass_gap_pct"] = 100.*(end["insulation_mass"]/benchmark_mass-1.)
            end.setdefault("source", dict(status="fractional endpoint has no original source material assignment"))
            verified = end["source"]
            if benchmark_mass is not None and "insulation_mass" in verified:
                verified["mass_gap_pct"] = 100.*(verified["insulation_mass"]/benchmark_mass-1.)
            feasible = end["thermal_feasible"] and end["geometry_feasible"]
            if feasible and end["existence_feasible"] and run["completed_continuation"]:
                admissible.append(run)
                if verified.get("thermal_feasible") and verified["geometry_feasible"]:
                    certified.append(run)
            if feasible and end["direct_ids"] is None:
                fractional.append(run)
        best = min(certified, key=lambda row: row["endpoint"]["source"]["insulation_mass"], default=None)
        best_cvae = min(admissible, key=lambda row: row["endpoint"]["insulation_mass"], default=None)
        best_fractional = min(fractional, key=lambda row: row["endpoint"]["insulation_mass"], default=None)
        total = counts(runs.values())
        section.update(total=dict(total, starts=len(runs)),
                       mesh=dict(elements_by_layer=study.elements.tolist(), nodes=int(study.elements.sum()+1),
                                 time_steps=len(study.times)-1, thickness_bounds_mm=[1., 26.-n]),
                       compilation_s=sum(sum(row.values()) for row in section["compilation"]),
                       best_source_verified=None if best is None else best["start"],
                       best_cvae_feasible=None if best_cvae is None else best_cvae["start"],
                       best_fractional_thermal=None if best_fractional is None else best_fractional["start"])
        if discrete:
            section.update(speedup_incremental=discrete["incremental"]["wall_s"]/total["wall_s"],
                           speedup_cumulative=discrete["cumulative"]["wall_s"]/total["wall_s"])
        for label, keys in {
            "merged": ("source_merged",),
            "both": ("source", "source_merged"),
            "merged_matched_element_count": ("source_merged_matched_element_count",),
        }.items():
            if n >= 6:
                candidates = [r for r in admissible if all(
                    (check := r["endpoint"].get(key, {})).get("thermal_feasible") and check.get("geometry_feasible")
                    for key in keys)]
                best_merged = min(candidates, key=lambda r: r["endpoint"]["insulation_mass"], default=None)
                section[f"best_source_verified_{label}"] = None if best_merged is None else best_merged["start"]
        checkpoint()
        print("CONTINUOUS_N", json.dumps(dict(n=n, **section["total"], best_source_verified=section["best_source_verified"],
                                             best_cvae_feasible=section["best_cvae_feasible"],
                                             speedup_incremental=section.get("speedup_incremental"),
                                             speedup_cumulative=section.get("speedup_cumulative"))), flush=True)
    if not quick and "4" in data["discrete"]:
        refine_scalability(case, data, checkpoint)


def refine_scalability(case, data, checkpoint):
    if "refinement" in data:
        return
    study = Study(count=4, case=case)
    discrete = data["discrete"]["4"]
    continuous = data["continuous"]["4"]
    candidates = {"best_discrete": discrete["best"], "best_distinct_four": discrete["exact_best"]}
    if continuous["best_source_verified"] is not None:
        candidates["best_continuous_source"] = continuous["runs"][str(continuous["best_source_verified"])]["endpoint"]["source"]
    rows = []
    for space, time in ((2, 1), (1, 2), (2, 2)):
        kernel = SourceTransient(study, space=space, time=time)
        measured = {}
        designs = {}
        for name, original in candidates.items():
            if original is None:
                continue
            ids, d = tuple(original["ids"]), original["thickness_mm"]
            key = ids, tuple(d)
            if key not in measured:
                measured[key] = source_check(study, kernel, ids, d)
            result = measured[key]
            designs[name] = dict(result, base_peak_K=original["peak_K"],
                                 peak_change_K=None if "peak_K" not in result else result["peak_K"]-original["peak_K"])
        rows.append(dict(space_factor=space, time_factor=time, time_steps=len(kernel.times)-1,
                         nodes=len(kernel.initial), forwards=kernel.forwards,
                         compilation_s=kernel.compile_forward_s+kernel.compile_adjoint_s, designs=designs))
    searches = [data["continuous"][str(n)] for n in CONTINUOUS_COUNTS]
    elapsed = counts([item["total"] for item in searches])
    assert discrete["cumulative"]["sequences"] == 160 and sum(item["total"]["starts"] for item in searches) == 25
    data.update(refinement=rows, status="complete",
                total_comparison=dict(discrete_search=discrete["cumulative"],
                                      continuous_search=dict(elapsed, starts=25),
                                      discrete_compilation_s=discrete["cumulative_compilation_s"],
                                      continuous_compilation_s=sum(item["compilation_s"] for item in searches),
                                      discrete_over_continuous_wall=discrete["cumulative"]["wall_s"]/elapsed["wall_s"]))
    checkpoint()
    for row in rows:
        print("REFINEMENT", json.dumps(row), flush=True)


def write_summary(data, path):
    temporary = path.with_suffix(".tmp")
    def numpy_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"), default=numpy_scalar)
    temporary.write_text(encoded+"\n", encoding="utf-8")
    temporary.replace(path)


def layer_reversal(case, design):
    study = Study(count=2, case=case)
    kernel = SourceTransient(study)
    return {
        "forward": source_check(study, kernel, design["ids"], design["thickness_mm"]),
        "reversed": source_check(study, kernel, design["ids"][::-1], design["thickness_mm"][::-1]),
    }


def scalability(phase, resume, path, *, quick=False):
    case = load_case()
    if resume:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("reduced", False):
            raise ValueError("Use a fresh output directory for a full run")
    else:
        if path.exists():
            raise ValueError(f"{path} exists. Use --resume to extend that study.")
        data = dict(schema=1, status="running", reduced=quick, rear_cap_K=CAP, thermal_tolerance_K=THERMAL_TOLERANCE_K,
                    geometry_tolerance_mm=GEOMETRY_TOLERANCE_MM, minimum_mm=1., maximum_total_mm=25.,
                    materials=list(NAMES), material_ids=list(IDS), existence_thresholds=list(THRESHOLDS),
                    mma={key: case[0][key] for key in ("move_fraction", "max_iterations", "step_tolerance")},
                    baseline_insulation_mass_kg_m2=case[3][0].density*case[5][1],
                    baseline_tps_mass_kg_m2=sum(m.density*d for m, d in zip(case[4], case[5])),
                    baseline_total_mm=float(case[5].sum()*1000.),
                    horizon_s=float(case[7][-1]), time_steps=len(case[7])-1,
                    discretization=dict(fixed_elements=np.r_[case[6][:1], case[6][2:]].tolist(),
                                        elements_per_sublayer=int(case[6][1]), time_segments_s=[[180, 1], [3600, 5]]),
                    environment=dict(platform=platform.platform(), processor=platform.processor(),
                                     logical_processors=os.cpu_count(), jax=jax.__version__,
                                     device=jax.default_backend(), float64=bool(jax.config.jax_enable_x64),
                                     thread_overrides={k: os.environ[k] for k in (
                                         "OMP_NUM_THREADS", "JAX_PLATFORMS", "XLA_FLAGS", "OPENBLAS_NUM_THREADS",
                                         "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                                         "NUMEXPR_NUM_THREADS") if k in os.environ}),
                    discrete={}, continuous={})
        write_summary(data, path)

    def checkpoint():
        write_summary(data, path)

    if phase in ("all", "discrete"):
        parents, accumulated = [], []
        for n in (range(1, 2) if quick else range(1, 5)):
            section = data["discrete"].setdefault(str(n), {})
            discrete_scalability(Study(count=n, case=case), section, parents, checkpoint)
            parents.extend(row["best"] for row in section["sequences"].values()
                           if row["best"] and row["best"]["thermal_feasible"] and row["best"]["geometry_feasible"])
            accumulated.append(section["incremental"])
            section["cumulative"] = dict(counts(accumulated), sequences=sum(row["sequences"] for row in accumulated))
            checkpoint()
        assert sum(row["sequences"] for row in accumulated) == (4 if quick else 160)
        if not quick:
            best = data["discrete"]["2"]["exact_best"]
            data["layer_reversal"] = layer_reversal(case, best)
            checkpoint()
    if phase in ("all", "continuous"):
        continuous_scalability(case, data, checkpoint, quick=quick)
    if data["status"] != "complete":
        data["status"] = "partial"
        checkpoint()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, choices=range(1, 6), nargs="+")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Verify and benchmark without optimizing")
    parser.add_argument("--native-k", action="store_true")
    parser.add_argument("--layers", type=int, choices=(2, 3), default=3)
    parser.add_argument("--phase", choices=("all", "discrete", "continuous"), default="all")
    parser.add_argument("--benchmark-mass", type=float, help="Reference mass for continuous-only reporting")
    parser.add_argument("--scalability", action="store_true", help="Run enumeration and the continuous sublayer sweep")
    parser.add_argument("--resume", action="store_true", help="Resume the saved scalability study")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Evaluate the homogeneous cases and one two-sublayer start")
    parser.add_argument("--layer-reversal", action="store_true", help="Evaluate the best discrete design in both orders")
    parser.add_argument("--designs", type=Path, default=REFERENCE_RESULTS, help="Input for --layer-reversal")
    args = parser.parse_args(argv)
    check_only = args.check_only or args.benchmark
    jax.config.update("jax_enable_compilation_cache", False)
    if args.layer_reversal:
        output = output_directory(args.output, TASK)
        output.mkdir(parents=True, exist_ok=True)
        data = json.loads(args.designs.read_text(encoding="utf-8"))
        result = layer_reversal(load_case(), data["discrete"]["2"]["exact_best"])
        write_summary(result, output / "layer_reversal.json")
        return
    if args.scalability or args.quick:
        output = output_directory(args.output, TASK)
        output.mkdir(parents=True, exist_ok=True)
        scalability(args.phase, args.resume, output / "scalability.json", quick=args.quick)
        return
    study = Study(project=not args.native_k, count=args.layers)
    print(f"Exact rear cap {CAP:.17g} K; numerical tolerance {THERMAL_TOLERANCE_K:g} K; "
          f"thresholds {THRESHOLDS}; shared support {study.decoder.bounds}; "
          f"RBF bandwidth {study.decoder.bandwidth:.8g}; site order {NAMES}; "
          f"backend {study.evaluator.stack.backend}", flush=True)
    if args.benchmark_mass is not None:
        study.thermal_benchmark_mass = args.benchmark_mass
    if args.layers == 3 and args.phase in ("all", "discrete") and not check_only:
        optimum, _ = enumerate_three(study)
        study.thermal_benchmark_mass = optimum["insulation_mass"]
    if args.phase != "discrete" or check_only:
        study.verify(benchmark=args.benchmark)
        if not check_only:
            study.run(args.start)


if __name__ == "__main__":
    main()
