"""Check catalog evaluation against source laws and independent quadrature."""

from copy import deepcopy
import json
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.integrate import quad

from cvae_tps.material_models.manifest import build_manifest, load_manifest, resolve_manifest
from cvae_tps.material_models.catalog import evaluate_material, load_catalog, material_from_definition


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/material_model_manifest.json"
DATABASE = ROOT / "data/properties_thermal_nonablative.json"
DEFINITIONS = load_manifest(MANIFEST)["models"]


def test_manifest_is_a_reproducible_index():
    index = build_manifest(DATABASE.read_bytes(), DATABASE.name)
    assert index == json.loads(MANIFEST.read_bytes())
    assert set(index) == {"schema_version", "source_database", "source_database_sha256", "models"}
    for model in index["models"]:
        assert set(model) == {"model_id", "model_temperature_range_K", "properties"}
        assert set(model["properties"]) == {"k", "cp", "rho"}
        assert all(set(ref) == {"collection", "id"} for ref in model["properties"].values())


def test_reject_changed_pairings_and_bounds():
    index = json.loads(MANIFEST.read_bytes())
    first, second = index["models"][:2]
    first["properties"]["k"] = second["properties"]["k"]
    with pytest.raises(ValueError, match="property references"):
        resolve_manifest(index, DATABASE.read_bytes())
    index = json.loads(MANIFEST.read_bytes())
    index["models"][0]["model_temperature_range_K"][1] += 1
    with pytest.raises(ValueError, match="bounds"):
        resolve_manifest(index, DATABASE.read_bytes())


def test_manifest_preserves_database_definitions_and_records():
    database = json.loads(DATABASE.read_bytes())
    originals = {m["model_id"]: m for m in database["material_models"]
                 if m.get("complete_thermal_property_set")}
    assert {d["model_id"] for d in DEFINITIONS} == set(originals)
    id_keys = {"series": "series_id", "equations": "equation_id", "constants": "constant_id"}
    records = {collection: {r[key]: r for r in database[collection]}
               for collection, key in id_keys.items()}
    for definition in DEFINITIONS:
        original = originals[definition["model_id"]]
        for key, value in original.items():
            assert definition[key] == value
        assert definition["model_temperature_range_K"] == [
            t + 273.15 for t in original["model_temperature_range_C"]]
        for prop in ["k", "cp", "rho"]:
            reference = original["properties"][prop]
            exported = definition["property_definitions"][prop]
            assert exported["record_reference"] == reference
            assert exported["source_record"] == records[reference["collection"]][reference["id"]]
            assert exported["representation"] == (
                "constant" if prop == "rho" else original["interpolation"][prop])
    assert set(load_catalog(MANIFEST, database_path=DATABASE)) == set(originals)


def source_value(definition, temperature):
    """Evaluate original records, independently of compiled curve coefficients."""
    record = definition["source_record"]
    if definition["representation"] == "piecewise_linear":
        return np.interp(temperature, np.asarray(record["temperature_C"]) + 273.15, record["values"])
    if definition["representation"] == "constant":
        return np.full_like(np.asarray(temperature, dtype=float), record["value"])
    return np.polynomial.polynomial.polyval(temperature, record["coefficients_ascending"])


@pytest.mark.parametrize("definition", DEFINITIONS, ids=lambda d: d["model_id"])
def test_source_laws_and_enthalpy(definition):
    material = material_from_definition(definition)
    lo, hi = definition["model_temperature_range_K"]
    properties = definition["property_definitions"]
    reference = definition["enthalpy"]["reference_temperature_C"] + 273.15
    # Exercise every source interval, including intervals clipped by model bounds.
    knots = np.unique(np.r_[material.conductivity.knots, material.enthalpy.knots])
    interior = np.concatenate([knots[:-1] + fraction * np.diff(knots)
                               for fraction in [0.25, 0.5, 0.75]])
    points = np.unique(np.r_[np.linspace(lo, hi, 13), reference, knots, interior])
    actual = evaluate_material(material, points)
    for prop, key in [("k", "k_W_mK"), ("cp", "cp_J_kgK")]:
        np.testing.assert_allclose(actual[key], source_value(properties[prop], points), rtol=3e-13, atol=1e-10)
    assert material.bounds == (lo, hi)
    assert float(material.enthalpy(reference)) == pytest.approx(
        definition["enthalpy"]["reference_enthalpy_J_kg"], abs=1e-9)
    source_cp = properties["cp"]["source_record"]
    cp_knots = np.asarray(source_cp["temperature_C"]) + 273.15 if "values" in source_cp else np.array([])
    for target in points:
        lower, upper = sorted([reference, target])
        breaks = cp_knots[(cp_knots > lower) & (cp_knots < upper)]
        expected, _ = quad(lambda t: float(source_value(properties["cp"], t)), lower, upper,
                           points=breaks, epsabs=1e-7, epsrel=1e-12)
        expected *= np.sign(target - reference)
        expected += definition["enthalpy"]["reference_enthalpy_J_kg"]
        assert float(material.enthalpy(target)) == pytest.approx(expected, rel=3e-13, abs=2e-8)
    # Even one invalid member of a vector query must fail instead of clipping.
    for invalid in [np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf), np.nan, np.inf]:
        with pytest.raises(ValueError, match="no extrapolation"):
            evaluate_material(material, [reference, invalid])
        assert np.isnan(material.conductivity(invalid))
        assert np.isnan(material.enthalpy(invalid))
    np.testing.assert_array_equal(actual["rho_kg_m3"], np.full_like(points, definition["nominal_density_kg_m3"]))


def test_jit_gradient_and_constant_cp():
    catalog = load_catalog(MANIFEST)
    material = catalog["kurz2021_peek_plate"]
    for temperature in [300.0, 412.5, 525.0]:
        expected = float(material.enthalpy.derivative()(temperature))
        assert float(jax.jit(jax.grad(material.enthalpy))(temperature)) == pytest.approx(expected, rel=1e-13)
    assert np.isnan(jax.jit(material.conductivity)(298.15))
    nomex = catalog["myers2000_nomex_rtv"]
    points = np.array([298.15, 400.0, 500.0])
    result = evaluate_material(nomex, points)
    np.testing.assert_allclose(result["h_J_kg"], 1214.172 * (points - 298.15), atol=1e-9)


def test_clipped_domain_and_interior_reference():
    definition = deepcopy(next(d for d in DEFINITIONS if d["model_id"] == "hanemann2025_pekk_a"))
    # Source still contains 160 and 180 C; do not extend the 140 C model cap.
    material = material_from_definition(definition)
    assert material.bounds == (298.15, 413.15)
    with pytest.raises(ValueError):
        evaluate_material(material, 433.15)
    definition["enthalpy"]["reference_temperature_C"] = 80.0
    definition["enthalpy"]["reference_enthalpy_J_kg"] = 1234.0
    shifted = material_from_definition(definition)
    assert float(shifted.enthalpy(353.15)) == pytest.approx(1234.0, abs=1e-9)
    points = np.array([298.15, 333.15, 413.15])
    np.testing.assert_allclose(shifted.enthalpy(points) - material.enthalpy(points),
                               1234.0 - float(material.enthalpy(353.15)), atol=1e-9)


def test_reject_unfitted_interval_conductivity_and_invalid_reference():
    definition = deepcopy(DEFINITIONS[0])
    definition["property_definitions"]["k"]["source_record"]["property"] = "k_eff"
    with pytest.raises(ValueError, match="integral observation fit"):
        material_from_definition(definition)
    definition = deepcopy(DEFINITIONS[0])
    definition["enthalpy"]["reference_temperature_C"] = 10000
    with pytest.raises(ValueError, match="Enthalpy reference"):
        material_from_definition(definition)


def test_reject_stale_manifest(tmp_path):
    altered_database = tmp_path / "altered.json"
    altered_database.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        load_catalog(MANIFEST, database_path=altered_database)
