"""Shared setup for source-verified insulation design on the six-layer stack."""

import csv
import json

import jax.numpy as jnp
import numpy as np

from cvae_tps.cvae.persistence import load_model, sha256
from cvae_tps.material_models.catalog import load_catalog
from cvae_tps.optimization.mma import FEASIBILITY_TOLERANCE
from cvae_tps.optimization.tps_design import incident_flux, time_grid
from cvae_tps.optimization.tps_optimization import ThermalEvaluator
from cvae_tps.paths import ROOT
from cvae_tps.thermal import solver
from cvae_tps.thermal.catalog_decoder import CatalogDecoder

NAMES = ("LI-900", "LI-2200", "AETB-8", "AETB-12")
IDS = ("myers2000_li900", "williams1992_li2200", "myers2000_aetb8", "myers2000_aetb12")
CAP = 346.26015505352183
THERMAL_TOLERANCE_K = 1e-8
SETTINGS = {"linear": {"solver": solver.LinearSolvers.JAX_TRIDIAGONAL}}
GEOMETRY_TOLERANCE_MM = 25. * FEASIBILITY_TOLERANCE


def thermal_status(peak):
    """Use the same absolute numerical tolerance as the optimizer."""
    if not np.isfinite(peak) or peak - CAP > THERMAL_TOLERANCE_K:
        return "infeasible"
    return "at cap (within numerical tolerance)" if peak >= CAP else "feasible"


class PeakEvaluator(ThermalEvaluator):
    """Reuse the cached primal/adjoint evaluator with the actual sampled peak."""

    def __init__(self, stack, variables, times, flux, initial, emissivity, mass_scale, sublayers, decoder):
        super().__init__(stack, variables, stack.temperature_bounds, [None] * len(stack.materials),
                         times, flux, initial_K=initial, emissivity=emissivity, allowable_K=CAP,
                         kappa=1., reserve_K=0., mass_scale=mass_scale)
        thickness_reference = stack.design.thickness
        indices = jnp.asarray(sublayers)
        self.decoder = decoder
        initial_field = jnp.full(stack.mesh.num_nodes, initial)
        ambient = jnp.full(len(times), initial)
        boundaries = jnp.empty((len(times), 0))

        def prepare(x):
            sublayers = variables.design(x)
            thickness = thickness_reference.at[indices].set(sublayers.thickness)
            latent = stack.design.latent.at[indices].set(sublayers.latent)
            return stack._prepare(stack.design._replace(latent=latent, thickness=thickness))

        def response(design, load):
            history = stack._integrate_prepared(initial_field, self.times, boundaries, load, ambient, emissivity, design)
            temperature = history.temperature
            extrema = jnp.stack([jnp.array([temperature[:, a:b+1].min(), temperature[:, a:b+1].max()])
                                 for a, b in zip(stack.offsets[:-1], stack.offsets[1:])])
            values = jnp.atleast_1d((temperature[:, -1].max() - CAP) / CAP)
            return values, (history, extrema)

        self.constraint_names = ("actual_peak_rear",)
        self._mass = lambda design: decoder.density(design.latent) @ design.thickness
        self._set_response(prepare, lambda design: jnp.sum(stack._layer_mass(design)[indices]) / mass_scale,
                           response)


def load_case():
    data = ROOT / "data"
    database = data / "properties_thermal_nonablative.json"
    manifest = data / "material_model_manifest.json"
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
    folder = ROOT / config["checkpoint_directory"]
    model, params, normalization, metadata = load_model(folder / "model.pt")
    saved_catalog = folder / metadata["catalog_file"]
    catalog = json.loads(saved_catalog.read_text(encoding="utf-8"))
    records = {r["model_id"]: r for r in catalog["materials"]}
    if (sha256(saved_catalog) != metadata["catalog_sha256"]
            or list(records) != metadata["preprocessing"]["fitted_material_ids"]
            or any(sha256(path) != catalog["input_sha256"][key]
                   for key, path in (("database", database), ("manifest", manifest)))
            or any(records[key]["reconstructed_properties"] for key in IDS)):
        raise ValueError("Source material or checkpoint provenance mismatch")
    with (folder / "latent_coordinates.csv").open(newline="", encoding="utf-8") as stream:
        rows = {r["material_state_id"]: r for r in csv.DictReader(stream) if int(r["seed"]) == metadata["seed"]}
    if rows.keys() != records.keys():
        raise ValueError("Checkpoint coordinates do not cover the retained catalog")
    sites = np.array([[float(rows[key][f"xi_{i+1}"]) for i in range(model.latent_dim)] for key in IDS])
    if np.linalg.matrix_rank(sites[:-1] - sites[-1]) != len(sites)-1:
        raise ValueError("Terminal existence constraint requires an affinely independent simplex")
    original = load_catalog(manifest, database_path=database)
    materials = [original[key] for key in IDS]
    band = config["rbf_bandwidths"]["Thermal insulation"]
    decoder = CatalogDecoder(model, params, normalization, sites, materials, bandwidth=band)

    spec = json.loads(database.read_text(encoding="utf-8"))["selection_sets"]["illustrative_six_layer_tps"]
    layers = spec["layers"]
    fixed = [original[row["model_id"]] for row in layers]
    thickness = np.array([row["thickness_m"] for row in layers])
    elements = np.array([row["elements"] for row in layers])
    pulse = spec["load"]["pulse_duration_s"]
    times = time_grid(((pulse, 1.), (3600., 5.)))
    flux = incident_flux(times, pulse, spec["load"]["peak_absorbed_flux_W_m2"])
    initial, emissivity = spec["initial_temperature_C"] + 273.15, spec["surface_emissivity"]
    if spec["ambient_temperature_C"] + 273.15 != initial or spec["load"]["back_boundary"] != "adiabatic":
        raise ValueError("baseline stack ambient or rear-boundary condition changed")
    return config["optimizer"], sites, decoder, materials, fixed, thickness, elements, times, flux, initial, emissivity

