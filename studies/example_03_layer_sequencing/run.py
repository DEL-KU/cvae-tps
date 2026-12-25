"""Example 3. Compare discrete and CVAE-based insulation layer sequencing."""

import argparse
import json
import os
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.thermal.cvae_enthalpy import CVAEEnthalpy1D
from cvae_tps.thermal.packed_materials import DatabaseTransient
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, _stationarity, minimize_mma
from cvae_tps.optimization.tps_optimization import Evaluation, LayerVariables, RejectedDesign
from cvae_tps.optimization.layered_insulation import (
    CAP, GEOMETRY_TOLERANCE_MM, IDS, NAMES, SETTINGS, THERMAL_TOLERANCE_K,
    PeakEvaluator, load_case, thermal_status,
)
from cvae_tps.paths import ARTIFACTS, output_directory

TASK = "example_03_layer_sequencing"
REFERENCE_RESULTS = ARTIFACTS / TASK / "scalability.json"
CONTINUOUS_COUNTS = (2, 3, 4, 6, 8)

THRESHOLDS = (0., .9, .99, 1.)
VERTEX_TOLERANCE = 32 * np.finfo(float).eps


class MaterialProximityStage:
    """Apply the material proximity constraint to each sublayer."""

    def __init__(self, thermal, threshold):
        self.thermal = thermal
        self.variables = thermal.variables
        self.threshold = threshold

    # Add the material constraints and their gradients to the thermal response.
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
                # Use the weight deficit at the final threshold to avoid a zero-distance gradient.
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


class SourceTransient(DatabaseTransient):
    """Compute temperatures using the original material properties from the database."""

    backend = "packed"

    def __init__(self, study, space=1, time=1, sublayer_elements=None):
        stack = study.evaluator.stack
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

    # Compute the temperature field for a given layer order and thicknesses.
    def run(self, ids, d):
        self.forwards += 1
        field, okay = self.forward(jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(d))
        if not bool(okay):
            raise RejectedDesign("Packed source Newton did not converge within material ranges")
        return field

    # Compute the peak temperature gradient with respect to layer thicknesses.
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

    # Reuse the last temperature field for the adjoint solve.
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

    # Collect the sizing results for one candidate.
    def row(self, d, success):
        return dict(ids=self.ids, sequence=[NAMES[i] for i in self.ids], thickness_mm=np.asarray(d).tolist(),
                    insulation_mass=float(self.density @ d), peak_K=self.evaluate(d),
                    active_minimum=int(np.count_nonzero(np.asarray(d)<=1.+1e-5)), converged=bool(success))


# Minimize thickness-dependent mass for one fixed material sequence.
def optimize_source(sizing, seeds):
    count = len(sizing.ids)
    bounds = [(1., 26. - count)] * count
    mass_gradient = sizing.density
    candidates, starts = [], []

    def fit_geometry(y):
        y = np.clip(y, 1., 26. - count)
        if y.sum() > 25.:
            y[np.argmax(y - 1.)] -= y.sum()-25.
        return y

    def peak(y):
        return sizing.evaluate(y)

    def gradient(y):
        return sizing.evaluate(y, adjoint=True)

    packing = {"type": "ineq", "fun": lambda y: 25.-y.sum(), "jac": lambda y: -np.ones(len(y))}
    thermal = {"type": "ineq", "fun": lambda y: CAP-peak(y), "jac": lambda y: -gradient(y)}

    def retain(y, success):
        if np.any(y < 1. - GEOMETRY_TOLERANCE_MM) or y.sum() > 25. + GEOMETRY_TOLERANCE_MM:
            return
        if thermal_status(peak(y)) != "infeasible":
            candidates.append(sizing.row(y, success))

    def run(seed, minimize_mass):
        began = perf_counter()
        f, a = sizing.kernel.forwards, sizing.kernel.adjoints
        iterations = 0

        def count_iteration(_):
            nonlocal iterations
            iterations += 1

        def record(success, nit, message, final=None):
            starts.append(dict(
                phase="mass" if minimize_mass else "minimum_peak", success=bool(success),
                iterations=int(nit), status=str(message), seed_mm=seed.tolist(),
                final_mm=None if final is None else final.tolist(),
                forwards=sizing.kernel.forwards - f, adjoints=sizing.kernel.adjoints - a,
                wall_s=perf_counter() - began,
            ))

        try:
            result = minimize((lambda y: mass_gradient @ y) if minimize_mass else peak, fit_geometry(seed),
                              jac=(lambda _: mass_gradient) if minimize_mass else gradient, bounds=bounds,
                              constraints=(packing, thermal) if minimize_mass else (packing,),
                              callback=count_iteration,
                              method="SLSQP", options={"ftol": 2e-9, "maxiter": 45})
            retain(result.x, result.success and minimize_mass)
            record(result.success, result.nit, result.message, result.x)
            return result.x
        except RejectedDesign as error:
            record(False, iterations, str(error))
            return None

    for seed in seeds:
        run(seed, minimize_mass=True)

    # Try lowering the peak first if none of the starts was feasible.
    if not candidates and sizing.cache:
        best = min(sizing.cache, key=lambda key: sizing.cache[key][0])
        nearest = np.frombuffer(best)
        for seed in (nearest, seeds[0]):
            restored = run(seed, minimize_mass=False)
            if restored is not None and thermal_status(peak(fit_geometry(restored))) != "infeasible":
                run(restored, minimize_mass=True)
                break

    # Keep feasible iterates even if the final SLSQP step fails.
    for key, (value, _) in sizing.cache.items():
        thickness = np.frombuffer(key)
        if (thermal_status(value) != "infeasible" and thickness.min() >= 1.
                and thickness.sum() <= 25.+5e-13):
            candidates.append(sizing.row(thickness, False))
    best = min(candidates, key=lambda item: item["insulation_mass"], default=None)
    return best, starts


class Study:
    """Build the insulation model for a given number of sublayers."""

    def __init__(self, count, case=None):
        (self.options, self.sites, self.decoder, self.materials, fixed, thickness, elements,
         self.times, self.flux, self.initial, self.emissivity) = load_case() if case is None else case
        self.fixed_before, self.fixed_after = fixed[:1], fixed[2:]
        self.count = count
        self.sublayers = tuple(range(1, count+1))
        self.elements = np.r_[elements[0], np.repeat(elements[1], count), elements[2:]]
        self.thickness = np.r_[thickness[0], np.repeat(thickness[1]/count, count), thickness[2:]]
        self.fixed_mass = sum(m.density * d for m, d in zip(fixed, thickness)) - fixed[1].density * thickness[1]
        self.mass_scale = self.materials[0].density * thickness[1]
        self.variables = LayerVariables([self.sites] * count, self.thickness[1:count+1],
                                        [[.001, .025-(count-1)*.001]] * count, .025)

        materials = [*self.fixed_before, *([None]*count), *self.fixed_after]
        fixed_layers = {i: m for i, m in enumerate(materials) if m is not None}
        decoders = [None if i in fixed_layers else self.decoder for i in range(len(materials))]
        bounds = [m.bounds if m is not None else self.decoder.bounds for m in materials]
        stack = CVAEEnthalpy1D(
            self.decoder.model, self.decoder.parameters, self.decoder.normalization,
            np.tile(self.sites[0], (len(materials), 1)), bounds, self.thickness, self.elements,
            reference_temperature=self.initial, enthalpy_order=self.options["enthalpy_order"],
            database_decoder=decoders, fixed_materials=fixed_layers, project_conductivity=True,
            projected_heat_capacity=True, backend="packed", solver_settings=SETTINGS)
        self.evaluator = PeakEvaluator(stack, self.variables, self.times, self.flux, self.initial,
                                       self.emissivity, self.mass_scale, self.sublayers, self.decoder)

    # Start with equal thicknesses and the supplied material choices or weights.
    def start(self, materials):
        thickness_mm = self.thickness[1:self.count+1] * 1000.
        weights = np.eye(len(NAMES))[list(materials)] if np.ndim(materials) == 1 else materials
        return self.variables.pack(np.array(thickness_mm) / 1000. / self.variables.baseline_m, weights)


# Combine adjacent sublayers of the same material.
def merged_regions(names, thickness):
    regions = []
    for name, length in zip(names, thickness):
        if regions and name == regions[-1][0] and name != "fractional":
            regions[-1][1] += float(length)
        else:
            regions.append([name, float(length)])
    return regions


# Record the mass, interfaces and feasibility of a discrete design.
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


# Enumerate material orders without identical neighbors.
def discrete_sequences(count):
    return [ids for ids in product(range(len(NAMES)), repeat=count)
            if all(a != b for a, b in zip(ids, ids[1:]))]


# Sum iterations, solver calls and search time.
def counts(records):
    keys = ("iterations", "forwards", "adjoints", "wall_s")
    return {key: sum(row[key] for row in records) for key in keys}


# Split earlier designs into more sublayers without moving material interfaces.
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


# Recheck earlier designs on the new mesh.
def inherited_designs(study, kernel, layouts):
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


# Size each sequence and compare it with feasible designs from smaller layer counts.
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
        best, runs = optimize_source(SourceSizing(kernel, ids), seeds)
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


# Build the initial material assignments for the CVAE search.
def scalability_starts(n):
    heterogeneous = {2: ((0, 2), (3, 1)), 3: ((0, 3, 2), (3, 1, 0)),
                     4: ((0, 3, 2, 1), (3, 1, 0, 2))}
    interior = ([.40, .15, .30, .15], [.20, .30, .15, .35], [.15, .22, .38, .25], [.23, .27, .31, .19])
    starts = heterogeneous[n] if n < 4 else tuple((pattern*2)[:n] for pattern in heterogeneous[4])
    return ((0,)*n, (2,)*n, *starts, (interior*2)[:n])


# Reevaluate a fixed design with the original material properties.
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


# Record the mesh, loading and material data for each comparison.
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


# Check the thickness optimality conditions for the best discrete design.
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


# Identify the final materials and check constraints and stationarity.
def continuous_endpoint(study, x, tolerances):
    e, variables = study.evaluator, study.variables
    stage = MaterialProximityStage(e, THRESHOLDS[-1])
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
    affine = {name: float(value) for name, value in zip(variables.linear_names, result.values[2+study.count:])}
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


# Compile the solver and check gradients before timing the search.
def compile_scalability_evaluator(study):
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
    MaterialProximityStage(e, THRESHOLDS[-1]).evaluate(x, sensitivities=True)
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


# Optimize one initial design through the material proximity stages.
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
            opt = minimize_mma(MaterialProximityStage(e, threshold), x, feasibility_tolerance=tolerances, **options)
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


# Check the temperature limit before and after merging adjacent layers of the same material.
def verify_endpoints(study, source, runs, case):
    for run in runs.values():
        endpoint = run["endpoint"]
        if endpoint.get("direct_ids") is None:
            continue
        check = source_check(study, source, endpoint["direct_ids"], endpoint["thickness_mm"])
        if "peak_K" in check:
            check["peak_minus_cvae_K"] = check["peak_K"]-endpoint["peak_K"]
        endpoint["source"] = check
        if study.count >= 6:
            regions = merged_regions(endpoint["direct_ids"], endpoint["thickness_mm"])
            ids, widths = zip(*regions)
            merged = Study(count=len(regions), case=case)
            endpoint["source_merged"] = source_check(merged, SourceTransient(merged), ids, widths)
            groups = np.split(np.asarray(endpoint["direct_ids"]),
                              np.flatnonzero(np.diff(endpoint["direct_ids"]))+1)
            counts_by_region = [len(group)*case[6][1] for group in groups]
            matched = SourceTransient(merged, sublayer_elements=counts_by_region)
            endpoint["source_merged_matched_element_count"] = source_check(merged, matched, ids, widths)


# Select the lightest feasible designs and record search times.
def summarize_runs(study, section, discrete):
    n = study.count
    runs = section["runs"]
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

    if n < 6:
        return
    for label, keys in {
        "merged": ("source_merged",),
        "both": ("source", "source_merged"),
        "merged_matched_element_count": ("source_merged_matched_element_count",),
    }.items():
        candidates = [r for r in admissible if all(
            (check := r["endpoint"].get(key, {})).get("thermal_feasible") and check.get("geometry_feasible")
            for key in keys)]
        best_merged = min(candidates, key=lambda r: r["endpoint"]["insulation_mass"], default=None)
        section[f"best_source_verified_{label}"] = None if best_merged is None else best_merged["start"]


# Run and verify the CVAE search for each sublayer count.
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
        if source is None:
            source = SourceTransient(study)
        checked = source.forwards
        verify_endpoints(study, source, runs, case)

        verification_started = perf_counter()
        f, a = source.forwards, source.adjoints
        if discrete:
            discrete["best_stationarity"] = discrete_stationarity(study, source, discrete["best"])
            discrete["stationarity_verification"] = dict(forwards=source.forwards-f, adjoints=source.adjoints-a,
                                                         wall_s=perf_counter()-verification_started)
        section["source_verification_compilation_s"] = source.compile_forward_s+source.compile_adjoint_s
        section["source_verification_forwards"] = f-checked
        summarize_runs(study, section, discrete)
        checkpoint()
        print("CONTINUOUS_N", json.dumps(dict(n=n, **section["total"], best_source_verified=section["best_source_verified"],
                                             best_cvae_feasible=section["best_cvae_feasible"],
                                             speedup_incremental=section.get("speedup_incremental"),
                                             speedup_cumulative=section.get("speedup_cumulative"))), flush=True)
    if not quick and "4" in data["discrete"]:
        refine_scalability(case, data, checkpoint)


# Recheck the best four-layer designs on finer grids.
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


# Replace the checkpoint after the new results have been written.
def write_summary(data, path):
    temporary = path.with_suffix(".tmp")

    def numpy_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    encoded = json.dumps(data, allow_nan=False, separators=(",", ":"), default=numpy_scalar)
    temporary.write_text(encoded+"\n", encoding="utf-8")
    temporary.replace(path)


# Reverse the material order while keeping each material's thickness.
def layer_reversal(case, design):
    study = Study(count=2, case=case)
    kernel = SourceTransient(study)
    return {
        "forward": source_check(study, kernel, design["ids"], design["thickness_mm"]),
        "reversed": source_check(study, kernel, design["ids"][::-1], design["thickness_mm"][::-1]),
    }


# Run or resume the discrete and continuous searches.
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
        for n in range(1, 2 if quick else 5):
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


# Run the sequencing study or the layer reversal check.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scalability", action="store_true", help="Run the layer sequencing study (default)")
    mode.add_argument("--layer-reversal", action="store_true", help="Check the best two-layer design in both orders")
    parser.add_argument("--designs", type=Path, default=REFERENCE_RESULTS, help="Input for --layer-reversal")
    parser.add_argument("--phase", choices=("all", "discrete", "continuous"), default="all")
    parser.add_argument("--resume", action="store_true", help="Continue a saved study")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="Evaluate the homogeneous cases and one two-layer start")
    args = parser.parse_args(argv)

    jax.config.update("jax_enable_compilation_cache", False)
    output = output_directory(args.output, TASK)
    output.mkdir(parents=True, exist_ok=True)
    if args.layer_reversal:
        data = json.loads(args.designs.read_text(encoding="utf-8"))
        result = layer_reversal(load_case(), data["discrete"]["2"]["exact_best"])
        write_summary(result, output / "layer_reversal.json")
        return
    scalability(args.phase, args.resume, output / "scalability.json", quick=args.quick)


if __name__ == "__main__":
    main()
