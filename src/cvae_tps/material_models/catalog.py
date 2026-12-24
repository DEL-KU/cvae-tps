"""Bounded, solver-ready evaluation of explicitly paired catalog models.

Tabulated curves retain straight-line interpolation, polynomials retain their
Kelvin convention, and enthalpy is their exact heat-capacity antiderivative.
The measured-record adapter remains separate from this engineering catalog.
"""

from copy import deepcopy

import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial

from ..thermal.materials import PropertyCurve, ThermalMaterial
from .manifest import DEFAULT_MANIFEST, load_manifest


def _property_curve(definition, bounds, prop):
    record = definition["source_record"]
    if record["property"] == "k_eff":
        raise ValueError("Interval-average conductivity requires an integral observation fit before local evaluation")
    expected_unit = {"k": "W/(m K)", "cp": "J/(kg K)"}[prop]
    if record["property"] != prop or definition["unit"] != expected_unit or record["unit"] != expected_unit:
        raise ValueError(f"Unexpected property or unit for {prop}")
    if definition["extrapolation"] != "forbidden" or tuple(definition["model_temperature_range_K"]) != bounds:
        raise ValueError("Property domain/policy differs from the model domain")
    lo, hi = bounds
    parameters = definition["parameters"]
    rule = definition["representation"]
    name = definition["record_reference"]["id"]
    if rule == "piecewise_linear":
        x, y = np.asarray(parameters["temperature_K"], float), np.asarray(parameters["values"], float)
        if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape
                or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                or np.any(np.diff(x) <= 0)):
            raise ValueError("Expected finite, strictly ordered temperature-property pairs")
        if lo < x[0] or hi > x[-1]:
            raise ValueError("Model interval exceeds the tabulated property range")
        # Include bounding source knots when interpolating clipped endpoints.
        knots = np.r_[lo, x[(x > lo) & (x < hi)], hi]
        values = np.interp(knots, x, y)
        coefficients = np.vstack((np.diff(values) / np.diff(knots), values[:-1]))
    elif rule == "published_polynomial_in_kelvin":
        source_bounds = definition["source_temperature_range_K"]
        if source_bounds is None or lo < source_bounds[0] or hi > source_bounds[1]:
            raise ValueError("Model interval exceeds the published equation range")
        coefficients = np.asarray(parameters["coefficients_ascending"], float)
        if coefficients.ndim != 1 or not len(coefficients) or not np.all(np.isfinite(coefficients)):
            raise ValueError("Expected finite polynomial coefficients")
        # PropertyCurve uses descending powers of T-lo; source uses powers of T.
        shifted = Polynomial(coefficients)(Polynomial([lo, 1.0]))
        coefficients = shifted.coef[::-1, None]
        knots = np.array([lo, hi])
    elif rule == "constant":
        coefficients = np.array([[parameters["value"]]], dtype=float)
        knots = np.array([lo, hi])
    else:
        raise ValueError(f"Unsupported property representation: {rule}")
    return PropertyCurve(jnp.asarray(knots), jnp.asarray(coefficients), name)


def material_from_definition(definition):
    """Build a ThermalMaterial from one resolved model returned by load_manifest.

    Direct curve calls return NaN outside the inclusive model interval, including
    when JIT compiled. Use evaluate_material for explicit host-side range errors.
    Construction checks k and cp positivity at every polynomial extremum.
    """
    bounds = tuple(definition["model_temperature_range_K"])
    if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1]:
        raise ValueError("Invalid model temperature interval")
    properties = definition["property_definitions"]
    k = _property_curve(properties["k"], bounds, "k")
    cp = _property_curve(properties["cp"], bounds, "cp")
    rho = properties["rho"]
    if (rho["representation"] != "constant" or rho["unit"] != "kg/m3"
            or rho["source_record"]["property"] != "rho"
            or tuple(rho["model_temperature_range_K"]) != bounds):
        raise ValueError("Expected fixed reference density over the model interval")
    reference = definition["enthalpy"]["reference_temperature_C"] + 273.15
    reference_h = definition["enthalpy"]["reference_enthalpy_J_kg"]
    if not bounds[0] <= reference <= bounds[1] or not np.isfinite(reference_h):
        raise ValueError("Enthalpy reference must be finite and inside the model interval")
    h = cp.integral()
    coefficients = np.array(h.coefficients, copy=True)
    coefficients[-1] += reference_h - float(h(reference))
    h = PropertyCurve(h.knots, jnp.asarray(coefficients), definition["model_id"] + " h")
    return ThermalMaterial(
        definition["material"], rho["parameters"]["value"], k, h,
        {"basis": "explicit source-paired catalog model", "model_id": definition["model_id"],
         "reference_temperature_K": reference, "reference_enthalpy_J_kg": reference_h,
         "definition": deepcopy(definition)},
    )


def load_catalog(manifest_path=DEFAULT_MANIFEST, *, database_path=None):
    """Build the solver catalog after checking the manifest and its source database."""
    return catalog_from_manifest(load_manifest(manifest_path, database_path=database_path))


def catalog_from_manifest(manifest):
    """Build materials from definitions already resolved by load_manifest."""
    return {d["model_id"]: material_from_definition(d) for d in manifest["models"]}


def evaluate_material(material, temperature_K):
    """Evaluate k, cp, h, and fixed rho; reject any out-of-domain query.

    Enthalpy uses the source model's reference, which need not be 25 C. Negative
    relative enthalpy below that reference is valid. Pressure/direction and state
    restrictions remain those in material.provenance['definition'].
    """
    temperature = np.asarray(temperature_K, dtype=float)
    lo, hi = material.bounds
    if not np.all(np.isfinite(temperature)) or np.any((temperature < lo) | (temperature > hi)):
        raise ValueError(f"{material.name}: temperature must be within [{lo}, {hi}] K; no extrapolation")
    return {
        "temperature_K": temperature,
        "k_W_mK": np.asarray(material.conductivity(temperature)),
        "cp_J_kgK": np.asarray(material.enthalpy.derivative()(temperature)),
        "h_J_kg": np.asarray(material.enthalpy(temperature)),
        "rho_kg_m3": np.full_like(temperature, material.density),
    }
