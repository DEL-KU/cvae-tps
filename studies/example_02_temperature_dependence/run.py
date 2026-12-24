"""Run the Example 2 optimization, catalog reevaluation, and verification phases."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from studies.example_01_material_and_thickness.run import (
    MAX_ITERATIONS, MAX_SOLVES, VERTEX_WEIGHT_TOL, check_stationarity,
)
from cvae_tps.optimization.multistart import describe, reported_iteration
from cvae_tps.optimization.tps_design import ROOT, SETTINGS, SIMULTANEOUS, evaluator_factory, incident_flux, optimize
from cvae_tps.cvae.persistence import sha256
from cvae_tps.material_models.catalog import load_catalog
from cvae_tps.thermal.enthalpy1d import STEFAN_BOLTZMANN, Enthalpy1D
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE, MMAResult
from cvae_tps.optimization.tps_optimization import RejectedDesign, ThermalEvaluator, check_centered_gradients
from cvae_tps.paths import ARTIFACTS, output_directory


TASK = "example_02_temperature_dependence"
DEFAULT_ARCHIVE = ARTIFACTS / TASK
TOL = FEASIBILITY_TOLERANCE
MODELS = ("constant", "dependent")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_digest(path):
    if path.suffix == ".csv":
        import hashlib

        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return sha256(path)


def save_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, default=lambda value: value.tolist())
        stream.write("\n")
    temporary.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, default=lambda scalar: scalar.tolist())
                             if isinstance(value, (dict, list, tuple, np.ndarray)) else value
                             for key, value in row.items()})


class Study:
    @classmethod
    def from_archive(cls, archive):
        metadata = read_json(archive / "configuration.json")
        for path, digest in metadata["sha256"].items():
            if input_digest(ROOT / path) != digest:
                raise ValueError(f"{path} differs from the archived study input")
        return cls(metadata["settings"])

    def __init__(self, settings):
        self.settings = settings
        self.base_path = ROOT / settings["base_config"]
        self.start_path = ROOT / settings["example1_starts"]
        self.base = read_json(self.base_path)
        self.make_evaluator, self.groups, self.sites, self.support = evaluator_factory(self.base)
        self.catalog = load_catalog()
        self.labels = {key: entry["label"] for role in self.base["roles"].values()
                       for key, entry in role.items()}
        loading = self.base["loading"]
        self.profiles = {
            key: dict(scale=scale, pulse_s=loading["pulse_duration_s"] * scale,
                      peak_W_m2=loading["peak_incident_flux_W_m2"] / scale)
            for key, scale in settings["duration_scale"].items()
        }
        self.reference = settings["reference_temperature_K"]
        if not all(lo <= self.reference <= hi for lo, hi in self.support):
            raise ValueError("The reference temperature must be in the common material support")
        self.options = {key: value for key, value in self.base["optimizer"].items() if key != "enthalpy_order"}
        self.options["max_iterations"] = MAX_ITERATIONS
        self.evaluators = {}

    def flux(self, profile, times):
        spec = self.profiles[profile]
        return incident_flux(times, spec["pulse_s"], spec["peak_W_m2"])

    def evaluator(self, profile, model, *, ids=None, space=1, time=1, end=None):
        key = model, ids, space, time, end
        if key not in self.evaluators:
            source = model == "source"
            self.evaluators[key] = self.make_evaluator(
                ids, source=source, constant_properties=model == "constant",
                reference_temperature=None if source else self.reference, spatial_refinement=space,
                time_refinement=time, final_time=end, time_segments=self.settings["time_segments_s"])
        template = self.evaluators[key]
        return template.with_flux(self.flux(profile, template.times))

    def starts(self):
        variables = self.evaluator("B", "constant").variables
        with self.start_path.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["phase"] == "screening" and row["selection"]]
        starts = {}
        for row in rows:
            if tuple(map(tuple, json.loads(row["material_ids_by_layer"]))) != self.groups:
                raise ValueError("Example 1 start weights use a different catalog order")
            length = np.array(json.loads(row["thickness_mm"])) / 1000
            starts[row["start_id"]] = variables.pack(length / variables.baseline_m, json.loads(row["weights"]))
        if len(starts) < 3:
            raise ValueError("Example 2 requires at least three matched Example 1 starts")
        return starts

    def metadata(self, starts):
        checkpoint = ROOT / self.base["checkpoint_directory"] / "model.pt"
        return dict(settings=self.settings, base_config=self.base,
                    sha256={p.relative_to(ROOT).as_posix(): input_digest(p)
                            for p in (self.base_path, self.start_path, checkpoint)},
                    material_ids=self.groups, material_support_K={
                        key: self.catalog[key].bounds for group in self.groups for key in group},
                    role_support_K=self.support,
                    matched_initial_designs=starts, profiles=self.profiles, mma=self.options, max_solves=MAX_SOLVES)

    def catalog_matches(self, evaluator, x):
        """Report the source materials for a design snapped to catalog vertices."""
        design = evaluator.variables.design(x)
        matches = []
        for group, point, weights, role in zip(self.groups, np.asarray(design.latent),
                                               evaluator.variables.weights(x), self.base["layers"]):
            sites = np.stack([self.sites[key] for key in group])
            distances = np.linalg.norm(sites - point, axis=1)
            i = int(np.argmax(weights))
            spacing = np.min(np.delete(np.linalg.norm(sites - sites[i], axis=1), i))
            delta = distances[i] / spacing
            bandwidth = self.base["rbf_bandwidths"][role["role"]]
            matches.append(dict(id=group[i], name=self.labels[group[i]], status="direct",
                                distance=distances[i], distance_over_spacing=delta,
                                existence_score=np.exp(-0.5 * (distances[i] / bandwidth)**2)))
        return matches


def optimize_design(evaluator, start, mode, options):
    evaluator.reset_evaluations()
    started = perf_counter()
    try:
        result = optimize(evaluator, start, mode, **options,
                          evaluation_limit_reached=lambda: evaluator.solves >= MAX_SOLVES)
    except RejectedDesign as error:
        result = MMAResult(start, False, str(error), [], [])
    report = reported_iteration(result, TOL)
    x = result.x if report is None else result.iterates[report][0]
    evaluation = evaluator.evaluate(x) if result.iterates else None
    row = describe(evaluator, x, evaluation, TOL)
    residual = check_stationarity(evaluator, x, evaluation, mode, options["step_tolerance"])
    row.update(x=x, initial_x=start, iterations=result.nit, success=result.success,
               message=result.message, stationary=residual is not None and residual <= options["step_tolerance"],
               stationarity_residual=residual if residual is not None and np.isfinite(residual) else None,
               reported_iterate_index=report, terminal_x=result.x,
               terminal_values=result.iterates[-1][1] if result.iterates else None,
               elapsed_s=perf_counter() - started, solves=evaluator.solves, adjoints=evaluator.adjoints)
    return row


def run_coarse(study, output, profiles):
    starts = study.starts()
    metadata_path = output / "configuration.json"
    metadata = study.metadata(starts)
    if metadata_path.exists():
        if read_json(metadata_path) != json.loads(json.dumps(metadata, default=lambda arr: arr.tolist())):
            raise ValueError("Existing results use different study inputs. Choose a fresh output directory.")
    else:
        save_json(metadata_path, metadata)
    starts_path = output / "coarse_starts.json"
    warm_starts = read_json(starts_path) if starts_path.exists() else {}
    for model in MODELS:
        for profile in profiles:
            evaluator = study.evaluator(profile, model)
            for start_id, start in starts.items():
                key = f"{profile}_{model}_{study.reference:g}_{start_id}"
                if key in warm_starts:
                    continue
                row = optimize_design(evaluator, start, SIMULTANEOUS, study.options)
                warm_starts[key] = {name: row[name] for name in ("initial_x", "x", "success")}
                save_json(starts_path, warm_starts)
                print(f"{key} | {row['message']} | {row['iterations']} iterations | "
                      f"{row['final_mass_kg_m2']:.6f} kg/m² | {row['elapsed_s']:.1f} s", flush=True)


def catalog_vertex(evaluator, x):
    """Remove floating-point noise at a catalog vertex, preserving thickness."""
    variables = evaluator.variables
    vertices = []
    for weights in variables.weights(x):
        vertex = np.arange(len(weights)) == np.argmax(weights)
        if np.max(np.abs(weights - vertex)) > VERTEX_WEIGHT_TOL:
            return None
        vertices.append(vertex)
    return variables.pack(x[:len(vertices)], vertices)


def certificate(study, evaluator, x):
    vertex = catalog_vertex(evaluator, x)
    if vertex is None:
        return None
    result = evaluator.evaluate(vertex, sensitivities=True)
    residual = check_stationarity(evaluator, vertex, result, SIMULTANEOUS, study.options["step_tolerance"])
    record = describe(evaluator, vertex, result, TOL)
    record.update(x=vertex, catalog=study.catalog_matches(evaluator, vertex),
                  stationarity_residual=residual if np.isfinite(residual) else None,
                  passed=bool(np.max(result.values[1:]) <= TOL
                              and residual <= study.options["step_tolerance"]))
    return record


def refine(study, archive, checkpoint, convergence):
    starts = study.starts()
    warm_starts = read_json(archive / "coarse_starts.json")
    for model in MODELS:
        for profile in study.profiles:
            evaluator = study.evaluator(profile, model, space=study.settings["spatial_refinement"],
                                        time=study.settings["temporal_refinement"])
            for start_id, initial in starts.items():
                key = f"{profile}_{model}_{study.reference:g}_{start_id}"
                coarse = warm_starts[key]
                if not np.allclose(coarse["initial_x"], initial, atol=1e-13, rtol=0.):
                    raise ValueError(f"{key}: original initialization does not match the archive")
                if key in convergence["mma"]:
                    continue
                warm = np.asarray(coarse["x"])
                row = optimize_design(evaluator, warm, SIMULTANEOUS, study.options)
                row.update(key=key, profile=profile, model=model, start_id=start_id,
                           reference_K=study.reference, original_initial_x=initial,
                           coarse_success=coarse["success"])
                cert = certificate(study, evaluator, row["x"])
                convergence["mma"][key] = dict(design=row, certificate=cert)
                save_json(checkpoint, convergence)
                print(f"{key} | {row['message']} | {row['final_mass_kg_m2']:.6f} kg/m²"
                      f" | catalog certificate {'pass' if cert and cert['passed'] else 'fail'}",
                      flush=True)


def polish(study, checkpoint, convergence):
    """Apply the same full-space SQP fallback to every nonconverged continuation."""
    space, time = (study.settings[key] for key in ("spatial_refinement", "temporal_refinement"))
    for parent in sorted(convergence["mma"]):
        seed = convergence["mma"][parent]["design"]
        key = parent + "_sqp"
        if seed["success"] or key in convergence["sqp"]:
            continue
        evaluator = study.evaluator(seed["profile"], seed["model"], space=space, time=time)
        variables = evaluator.variables
        size = len(evaluator.constraint_names) + 1

        def response(x):
            trial = variables.roundoff(x)
            if np.max(np.abs(trial - x)) > 1e-8:
                raise RejectedDesign("SQP trial left the material simplex")
            return evaluator.evaluate(trial, sensitivities=True)

        def objective(x):
            thermal = response(x)
            return thermal.values[0], thermal.jacobian[0]

        nonlinear = {"type": "ineq", "fun": lambda x: -response(x).values[1:size],
                     "jac": lambda x: -response(x).jacobian[1:size]}
        linear = LinearConstraint(variables.linear_matrix, -np.inf, variables.linear_rhs)
        start = np.asarray(seed["x"])
        row = {name: seed[name] for name in ("profile", "model", "start_id", "reference_K", "original_initial_x",
                                            "coarse_success", "final_mass_kg_m2")}
        row.update(key=key, parent_key=seed["key"], initial_x=start, x=start, iterations=0, success=False)
        cert = None
        try:
            optimized = minimize(objective, start, jac=True, method="SLSQP",
                                 bounds=Bounds(variables.lower, variables.upper), constraints=(linear, nonlinear),
                                 options={"ftol": 1e-12, "maxiter": study.options["max_iterations"]})
            x = variables.roundoff(optimized.x)
            result = response(x)
            residual = check_stationarity(evaluator, x, result, SIMULTANEOUS, study.options["step_tolerance"])
            stationary = residual is not None and residual <= study.options["step_tolerance"]
            row.update(describe(evaluator, x, result, TOL))
            row.update(x=x, iterations=optimized.nit, message=optimized.message, stationary=stationary,
                       stationarity_residual=residual if np.isfinite(residual) else None,
                       success=bool(optimized.success and stationary and np.max(result.values[1:]) <= TOL))
            cert = certificate(study, evaluator, x)
        except RejectedDesign as error:
            row.update(message=str(error))
        convergence["sqp"][key] = dict(design=row, certificate=cert)
        save_json(checkpoint, convergence)
        print(f"{key} | {row['message']} | certified catalog vertex "
              f"{'yes' if row['success'] and cert and cert['passed'] else 'no'}", flush=True)


def thermal_summary(study, evaluator, evaluation, stop):
    history = evaluation.history
    times = evaluator.times[:stop]
    flux = evaluator.flux[:stop]
    temperature = history.temperature[:stop]
    rear = temperature[:, -1]
    index = int(np.argmax(rear))
    heat_in = history.heat_in[:stop - 1]
    dt = np.diff(times)
    incident = flux[1:] @ dt
    ambient = study.base["loading"]["initial_and_ambient_K"]
    emissivity = study.base["loading"]["emissivity"]
    radiation = emissivity * STEFAN_BOLTZMANN * (temperature[1:, 0]**4 - ambient**4)
    heating = (flux[1:] > 0.) | (flux[:-1] > 0.)
    # The sampled KS measure is expressed on an absolute Kelvin scale.
    kappa = evaluator.kappa
    allowable = evaluator.allowable_K
    ks = rear[index] + allowable / kappa * np.log(np.exp(kappa * (rear - rear[index]) / allowable).sum())
    stored = history.stored_energy[stop - 1] - history.stored_energy[0]
    net = heat_in @ dt
    return dict(
        peak_exposed_K=temperature[:, 0].max(), peak_rear_K=rear[index], peak_rear_time_s=times[index],
        final_rear_K=rear[-1], horizon_s=times[-1], KS_K=ks, reserve_K=evaluator.reserve_K,
        actual_margin_K=allowable - rear[index], actual_violation_K=max(0., rear[index] - allowable),
        reserve_margin_K=allowable - evaluator.reserve_K - ks,
        reserve_violation_K=max(0., ks + evaluator.reserve_K - allowable),
        actual_thermal_feasible=rear[index] <= allowable,
        reserve_thermal_feasible=ks + evaluator.reserve_K <= allowable * (1 + TOL),
        incident_J_m2=incident, radiated_J_m2=radiation @ dt, net_absorbed_J_m2=net,
        heating_radiated_J_m2=radiation[heating] @ dt[heating],
        heating_absorbed_J_m2=heat_in[heating] @ dt[heating], stored_J_m2=stored,
        energy_error_J_m2=net - stored, relative_energy_error=abs(net - stored) / incident,
        max_step_energy_error_J_m2=np.max(np.abs(history.energy_balance_error[:stop - 1])),
        max_residual_norm=np.max(history.residual_norm[:stop - 1]),
        layer_temperature_ranges=evaluator.stack.audit_ranges(temperature),
    )


def catalog_design(evaluator, x):
    return evaluator.variables.pack(np.asarray(x)[:len(evaluator.variables.baseline_m)],
                                    [[1.]] * len(evaluator.variables.baseline_m))


def catalog_evaluator(study, profile, ids, *, frozen=False, space=1, time=1, end=None):
    source = study.evaluator(profile, "source", ids=ids, space=space, time=time, end=end)
    if not frozen:
        return source

    stack = Enthalpy1D([study.catalog[key].frozen_at(study.reference) for key in ids],
                       source.variables.baseline_m,
                       [layer["elements"] * space for layer in study.base["layers"]],
                       temperature_bounds=study.support, solver_settings=SETTINGS)
    loading = study.base["loading"]
    return ThermalEvaluator(
        stack, source.variables, study.support, source.service_max_K, source.times, source.flux,
        initial_K=loading["initial_and_ambient_K"], emissivity=loading["emissivity"],
        allowable_K=source.allowable_K, kappa=source.kappa, reserve_K=source.reserve_K,
        mass_scale=source.mass_scale)


def fixed_evaluation(study, profile, design, ids, *, frozen=False):
    """Evaluate original catalog materials, optionally frozen at the common datum."""
    space, time = (study.settings[key] for key in ("spatial_refinement", "temporal_refinement"))
    evaluator = catalog_evaluator(study, profile, ids, frozen=frozen, space=space, time=time,
                                  end=study.settings["extended_horizon_s"])
    x = catalog_design(evaluator, design)
    result = evaluator.evaluate(x)
    stop = np.searchsorted(evaluator.times, study.settings["time_segments_s"][-1][0], side="right")
    record = thermal_summary(study, evaluator, result, stop)
    full = thermal_summary(study, evaluator, result, len(evaluator.times))
    geometry = describe(evaluator, x, result, TOL)["geometric_feasible"]
    service = all(r["max_K"] <= limit * (1 + TOL)
                  for r, limit in zip(full["layer_temperature_ranges"], evaluator.service_max_K))
    peak_captured = full["peak_rear_time_s"] < evaluator.times[stop - 1] and (
        np.max(result.history.temperature[stop:, -1]) < record["peak_rear_K"])
    record.update(material_ids=ids, thickness_mm=x[:len(ids)] * evaluator.variables.baseline_m * 1e3,
                  mass_kg_m2=evaluator.areal_mass(x), geometric_feasible=geometry,
                  service_feasible=service, peak_captured=peak_captured,
                  full_relative_energy_error=full["relative_energy_error"])
    return record


def select(study, checkpoint, convergence):
    """Use only stationary catalog vertices that pass the original refined constraints."""
    runs = [convergence["mma"][key] for key in sorted(convergence["mma"])]
    expected = {(profile, model, start) for profile in study.profiles for model in MODELS for start in study.starts()}
    if {(run["design"]["profile"], run["design"]["model"], run["design"]["start_id"]) for run in runs} != expected:
        raise ValueError("Complete the matched refined continuations before selecting representatives")
    polished = [convergence["sqp"][key] for key in sorted(convergence["sqp"])]
    stalled = {run["design"]["key"] for run in runs if not run["design"]["success"]}
    if {run["design"]["parent_key"] for run in polished} != stalled:
        raise ValueError("Complete the SQP fallbacks for the stalled MMA runs before selection")
    runs.extend(polished)
    audit, selected = [], []
    for profile in study.profiles:
        for model in MODELS:
            candidates = []
            for run in sorted(runs, key=lambda r: r["design"]["final_mass_kg_m2"]):
                row, cert = run["design"], run["certificate"]
                if (row["profile"], row["model"]) != (profile, model):
                    continue
                status = dict(key=row["key"], model=model, profile=profile, optimizer_success=row["success"],
                              eligible=False, mass_kg_m2=row["final_mass_kg_m2"],
                              optimizer_message=row["message"])
                audit.append(status)
                if not row["success"] or cert is None or not cert["passed"]:
                    status["reason"] = ("fractional design" if cert is None
                                        else "refined convergence or constraint certificate failed")
                    continue
                ids = tuple(entry["id"] for entry in cert["catalog"])
                try:
                    source = fixed_evaluation(study, profile, cert["x"], ids)
                    own = fixed_evaluation(study, profile, cert["x"], ids, frozen=True) if model == "constant" else source
                except RejectedDesign as error:
                    status["reason"] = str(error)
                    continue
                np.testing.assert_allclose(own["thickness_mm"], source["thickness_mm"], rtol=0., atol=1e-12)
                np.testing.assert_allclose(own["peak_rear_K"], cert["peak_rear_K"], rtol=0., atol=1e-7)
                np.testing.assert_allclose(own["mass_kg_m2"], cert["final_mass_kg_m2"], rtol=0., atol=1e-10)
                compliant = all(record[key] for record in (own, source)
                                for key in ("geometric_feasible", "service_feasible", "peak_captured"))
                status["eligible"] = bool(compliant and own["reserve_thermal_feasible"])
                status["reason"] = "certified" if status["eligible"] else "catalog geometry, own-law KS, or thermal audit failed"
                if status["eligible"]:
                    candidates.append(dict(key=row["key"], profile=profile, model=model, x=cert["x"],
                                           catalog=cert["catalog"], mass_kg_m2=cert["final_mass_kg_m2"],
                                           stationarity_residual=cert["stationarity_residual"], own=own, source=source))
            if not candidates:
                convergence["selection"] = audit
                save_json(checkpoint, convergence)
                raise RuntimeError(f"No eligible {profile} {model} representative")
            selected.append(min(candidates, key=lambda row: row["mass_kg_m2"]))
    convergence["selection"] = audit
    save_json(checkpoint, convergence)
    save_json(checkpoint.parent / "selected.json", selected)


def pulse_control(study, output, selection, *, reuse_original_pulse=False):
    """Test pulse shape alone on the original-pulse constant-property design."""
    geometry = next(row for row in read_json(selection)
                    if (row["profile"], row["model"]) == ("B", "constant"))
    ids = tuple(entry["id"] for entry in geometry["catalog"])
    control = []
    for profile in study.profiles:
        if profile == geometry["profile"] and reuse_original_pulse:
            frozen, source = geometry["own"], geometry["source"]
        else:
            frozen = fixed_evaluation(study, profile, geometry["x"], ids, frozen=True)
            source = fixed_evaluation(study, profile, geometry["x"], ids)
        control.append(dict(profile=profile, geometry=geometry["key"], material_ids=ids,
                            thickness_mm=source["thickness_mm"], frozen_peak_K=frozen["peak_rear_K"],
                            source_peak_K=source["peak_rear_K"],
                            peak_difference_K=source["peak_rear_K"] - frozen["peak_rear_K"],
                            frozen_absorbed_J_m2=frozen["heating_absorbed_J_m2"],
                            source_absorbed_J_m2=source["heating_absorbed_J_m2"]))
    write_csv(output / "pulse_control.csv", control)


def verification(study):
    derivatives = []
    for model in MODELS:
        evaluator = study.evaluator("B", model)
        variables = evaluator.variables
        x = variables.pack(np.ones(len(variables.baseline_m)),
                           [np.full(len(group), 1 / len(group)) for group in study.groups])
        for step in (2e-5, 1e-5):
            adjoint, fd, passed = check_centered_gradients(evaluator, x, step=step)
            derivatives.append(dict(model=model, step=step, x=x, adjoint=adjoint, finite_difference=fd,
                                    passed=passed, max_absolute_error=np.abs(adjoint - fd).max(),
                                    response_rows=("normalized_mass", *evaluator.constraint_names,
                                                   *variables.linear_names)))

    # At a catalog vertex the frozen decoder should match an independently
    # constructed stack with fixed source k and linear source enthalpy.
    baseline = [layer["baseline_material"] for layer in study.base["layers"]]
    constant = study.evaluator("B", "constant")
    independent = catalog_evaluator(study, "B", tuple(baseline), frozen=True)
    initial_a1 = np.asarray(study.starts()["A1"])
    ref = independent.evaluate(catalog_design(independent, initial_a1))
    got = constant.evaluate(initial_a1)
    forward = dict(profile="B", start_id="A1", max_nodal_temperature_error_K=np.max(
        np.abs(ref.history.temperature - got.history.temperature)),
        max_energy_increment_error_J_m2=np.max(np.abs(
            np.diff(ref.history.stored_energy) - np.diff(got.history.stored_energy))),
        mass_error_kg_m2=constant.areal_mass(initial_a1) - independent.areal_mass(
            catalog_design(independent, initial_a1)))
    return dict(gradient_checks=derivatives, frozen_source_check=forward)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("coarse", "refine", "polish", "select", "control", "verify", "all", "full"),
                        default="full", help="full runs all phases from fresh coarse optimizations")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE,
                        help="directory containing the study configuration and coarse starts")
    parser.add_argument("--output", type=Path, help="Run directory for numerical results and checkpoints")
    parser.add_argument("--profiles", nargs="+", choices=("A", "B", "C"), help="pulse subset for the coarse phase")
    args = parser.parse_args(argv)

    if args.profiles is not None and args.phase != "coarse":
        parser.error("--profiles is available for the coarse phase")
    output = output_directory(args.output, TASK)
    if args.phase == "full" and output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory for a fresh full run")

    study = Study.from_archive(args.archive)
    if args.phase in ("coarse", "full"):
        run_coarse(study, output, args.profiles or study.profiles)
        if args.phase == "coarse":
            return
    if args.phase in ("verify", "full"):
        save_json(output / "verification.json", verification(study))
        if args.phase == "verify":
            return
    archive = output if args.phase == "full" else args.archive

    if args.phase in ("refine", "polish", "select", "all", "full"):
        checkpoint = output / "convergence.json"
        if checkpoint.exists():
            convergence = read_json(checkpoint)
        elif args.phase in ("polish", "select"):
            convergence = read_json(archive / "convergence.json")
            if args.phase == "polish":
                convergence["sqp"] = {}
        else:
            convergence = {"mma": {}, "sqp": {}}
        if args.phase in ("refine", "all", "full"):
            refine(study, archive, checkpoint, convergence)
        if args.phase in ("polish", "all", "full"):
            polish(study, checkpoint, convergence)
        if args.phase in ("select", "all", "full"):
            select(study, checkpoint, convergence)
    if args.phase in ("control", "all", "full"):
        selection = output / "selected.json"
        if args.phase == "control" and not selection.exists():
            selection = archive / "selected.json"
        output.mkdir(parents=True, exist_ok=True)
        pulse_control(study, output, selection, reuse_original_pulse=args.phase in ("all", "full"))


if __name__ == "__main__":
    main()
