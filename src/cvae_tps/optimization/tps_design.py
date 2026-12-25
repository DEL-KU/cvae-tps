"""Minimize TPS areal mass or enumerate independent source-material designs."""

import csv
from cvae_tps.paths import ROOT

from dataclasses import replace
from itertools import product
import json

import numpy as np

from cvae_tps.cvae.persistence import load_model, sha256
from cvae_tps.material_models.catalog import load_catalog
from cvae_tps.thermal.catalog_decoder import CatalogDecoder
from cvae_tps.thermal.cvae_enthalpy import CVAEEnthalpy1D
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.optimization.mma import MMAResult, minimize_mma
from cvae_tps.thermal.solver import LinearSolvers
from cvae_tps.optimization.tps_optimization import (
    LayerVariables, RejectedDesign, RestrictedDesign, ThermalEvaluator, intersect_support,
)


SETTINGS = {"linear": {"solver": LinearSolvers.JAX_DENSE}}
THICKNESS_ONLY, MATERIAL_ONLY, SIMULTANEOUS = MODES = (
    "thickness-only", "material-only", "simultaneous",
)


def time_grid(segments, refinement=1, final_time=None):
    """Preserve the loading breakpoints and the grid prefix when extending time."""
    time = [0.]
    for end, dt in segments:
        if end <= time[-1] or dt <= 0 or not np.isclose((end - time[-1]) / dt, round((end - time[-1]) / dt)):
            raise ValueError("Each time segment needs an integral positive number of steps")
        size = round((end - time[-1]) / dt) * refinement
        time.extend(np.linspace(time[-1], end, size + 1)[1:])
    if final_time is not None:
        if final_time <= time[-1]:
            raise ValueError("The extended horizon must exceed the design horizon")
        dt = segments[-1][1] / refinement
        size = int(np.ceil((final_time - time[-1]) / dt))
        time.extend(np.linspace(time[-1], final_time, size + 1)[1:])
    return np.asarray(time)


def incident_flux(times, pulse, peak):
    return np.where(times < pulse, peak * np.sin(np.pi * times / pulse)**2, 0.)


def evaluator_factory(config):
    """Load the original CVAE and source-backed, role-specific corrections."""
    layers, loading, limits = (config[key] for key in ("layers", "loading", "constraints"))
    initial = loading["initial_and_ambient_K"]
    reference = np.array([layer["baseline_thickness_mm"] for layer in layers]) / 1000.
    bounds = np.array([layer["thickness_bounds_mm"] for layer in layers]) / 1000.
    elements = np.array([layer["elements"] for layer in layers])
    total_mm = limits.get("maximum_total_thickness_mm")
    total = None if total_mm is None else total_mm / 1000.

    folder = ROOT / config["checkpoint_directory"]
    model, parameters, normalization, metadata = load_model(folder / "model.pt")
    catalog_path = folder / metadata["catalog_file"]
    frozen = json.loads(catalog_path.read_text(encoding="utf-8"))
    records = {record["model_id"]: record for record in frozen["materials"]}
    if (sha256(catalog_path) != metadata["catalog_sha256"]
            or list(records) != metadata["preprocessing"]["fitted_material_ids"]):
        raise ValueError("Catalog differs from the retained checkpoint provenance")

    database = ROOT / "data/properties_thermal_nonablative.json"
    manifest = ROOT / "data/material_model_manifest.json"
    for name, path in (("database", database), ("manifest", manifest)):
        if sha256(path) != frozen["input_sha256"][name]:
            raise ValueError(f"The {name} differs from the checkpoint catalog provenance")
    catalog = load_catalog(manifest, database_path=database)
    sites = {}
    with (folder / "latent_coordinates.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["seed"]) == metadata["seed"]:
                key = row["material_state_id"]
                point = np.array([float(row[f"xi_{i + 1}"]) for i in range(model.latent_dim)])
                if key in sites or not np.isfinite(point).all():
                    raise ValueError(f"Invalid checkpoint coordinate for {key}")
                sites[key] = point
    if sites.keys() != records.keys():
        raise ValueError("Encoded catalog identities differ from the retained checkpoint")

    entries, candidates, support, service, decoders = [], [], [], [], []
    baseline_ids = tuple(layer["baseline_material"] for layer in layers)
    for layer in layers:
        role = layer["role"]
        group = config["roles"][role]
        # The functional allowlist supplies the role; all anchors need source k, cp and density.
        ids = tuple(key for key in group if key in catalog and key in records
                    and not records[key]["reconstructed_properties"])
        if layer["baseline_material"] not in ids:
            raise ValueError(f"{role}: baseline material must pass the functional and source screening")
        materials = [catalog[key] for key in ids]
        support.append(intersect_support([material.bounds for material in materials], role=role,
                                         initial_temperature=initial,
                                         minimum_width=limits["minimum_support_width_K"]))
        service.append(min(layer.get("service_max_K", np.inf),
                           min(group[key].get("service_max_K", np.inf) for key in ids)))
        decoders.append(CatalogDecoder(model, parameters, normalization,
                                       np.stack([sites[key] for key in ids]), materials,
                                       bandwidth=config["rbf_bandwidths"][role]))
        entries.append(group)
        candidates.append(ids)
    baseline_latent = np.stack([sites[key] for key in baseline_ids])
    # The correction interpolates all catalog densities, including the baseline.
    mass_scale = float(np.dot([catalog[key].density for key in baseline_ids], reference))

    def make_evaluator(ids=None, *, source=False, spatial_refinement=1, time_refinement=1, final_time=None,
                       verification=False, reference_temperature=None, constant_properties=False,
                       time_segments=None, reserve_override=None):
        if source and (constant_properties or reference_temperature is not None):
            raise ValueError("Source evaluation uses the original temperature-dependent material laws")
        if ids is not None:
            if len(ids) != len(candidates) or any(key not in group for key, group in zip(ids, candidates)):
                raise ValueError("Supply one screened catalog material per layer")
            groups = [(key,) for key in ids]
        elif source:
            raise ValueError("Source evaluation requires one catalog material per layer")
        else:
            groups = candidates

        coordinates = [np.stack([sites[key] for key in group]) for group in groups]
        floors = [[entry[key].get("minimum_thickness_mm", 0.) / 1000. for key in group]
                  for entry, group in zip(entries, groups)]
        variables = LayerVariables(coordinates, reference, bounds, total, material_minimum_m=floors)
        mesh_elements = elements * spatial_refinement
        if source:
            stack = Enthalpy1D([catalog[key] for key in ids], reference, mesh_elements,
                               temperature_bounds=support, solver_settings=SETTINGS,
                               backend=config.get("backend", "auto"))
        else:
            stack = CVAEEnthalpy1D(model, parameters, normalization, baseline_latent, support,
                                  reference, mesh_elements,
                                  reference_temperature=initial if reference_temperature is None else reference_temperature,
                                  enthalpy_order=config["optimizer"]["enthalpy_order"],
                                  database_decoder=decoders, constant_properties=constant_properties,
                                  solver_settings=SETTINGS, backend=config.get("backend", "auto"))
        segments = loading["time_segments_s"] if time_segments is None else time_segments
        times = time_grid(segments, time_refinement, final_time)
        flux = incident_flux(times, loading["pulse_duration_s"], loading["peak_incident_flux_W_m2"])
        reserve = limits["ks_reserve_K"]
        if verification:
            reserve = limits.get("verification_ks_reserve_K", reserve)
        if reserve_override is not None:
            reserve = reserve_override
        return ThermalEvaluator(stack, variables, support, service, times, flux, initial_K=initial,
                                emissivity=loading["emissivity"], allowable_K=limits["allowable_rear_K"],
                                kappa=limits["ks_kappa"], reserve_K=reserve, mass_scale=mass_scale)

    return make_evaluator, tuple(candidates), sites, tuple(support)


def optimize(evaluator, start, mode=SIMULTANEOUS, **options):
    """Minimize mass over thicknesses, material weights, or both."""
    n = len(evaluator.variables.baseline_m)
    if mode == SIMULTANEOUS:
        return minimize_mma(evaluator, start, **options)
    free = {THICKNESS_ONLY: slice(0, n), MATERIAL_ONLY: slice(n, None)}[mode]
    restricted = RestrictedDesign(evaluator, start, free)
    result = minimize_mma(restricted, restricted.start[free], **options)
    return replace(result, x=restricted.expand(result.x),
                   iterates=[(restricted.expand(x), values) for x, values in result.iterates],
                   trials=[(i, step, restricted.expand(x), values, reason)
                           for i, step, x, values, reason in result.trials])


def enumerate_catalog(make_evaluator, groups, **options):
    """Size each screened catalog combination independently using source laws."""
    for ids in product(*groups):
        evaluator = make_evaluator(ids, source=True)
        start = evaluator.variables.pack(np.ones(len(ids)), [[1.]] * len(ids))
        try:
            result = optimize(evaluator, start, THICKNESS_ONLY, **options)
        except RejectedDesign as error:
            result = MMAResult(start, False, str(error), [], [])
        yield ids, result

