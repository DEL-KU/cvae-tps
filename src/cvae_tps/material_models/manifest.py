"""Build and resolve the compact index of source-supported thermal models."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from ..paths import ROOT


DEFAULT_DATABASE = ROOT / "data/properties_thermal_nonablative.json"
DEFAULT_MANIFEST = ROOT / "data/material_model_manifest.json"
SCHEMA_VERSION = "2.0"
ID_KEYS = {"series": "series_id", "equations": "equation_id", "constants": "constant_id"}
UNITS = {"k": "W/(m K)", "cp": "J/(kg K)", "rho": "kg/m3"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _kelvin(temperatures):
    return [t + 273.15 for t in temperatures]


def _interval(bounds, label):
    _require(len(bounds) == 2 and all(math.isfinite(t) for t in bounds)
             and -273.15 < bounds[0] < bounds[1], f"{label}: invalid temperature interval")
    return bounds


def _resolve_property(prop, model, records, sources):
    """Validate the assigned source law and expose its parameters in SI units."""
    label = f"{model['model_id']}/{prop}"
    reference = model["properties"][prop]
    try:
        record = records[reference["collection"]][reference["id"]]
    except KeyError as exc:
        raise ValueError(f"{label}: unknown source record {reference}") from exc
    _require(record["property"] == prop and record["unit"] == UNITS[prop],
             f"{label}: unexpected property or unit")
    _require(record["material"] == model["material"], f"{label}: material mismatch")
    _require(record.get("material_state_id") in (None, model["material_state_id"]),
             f"{label}: conflicting material state")
    _require(record["source_id"] in sources, f"{label}: missing source attribution")
    _require(record.get("locator"), f"{label}: missing source locator")

    rule = "constant" if prop == "rho" else model["interpolation"][prop]
    if rule == "piecewise_linear":
        _require(reference["collection"] == "series", f"{label}: expected tabulated series")
        temperatures, values = record["temperature_C"], record["values"]
        _require(len(temperatures) == len(values) and len(values) >= 2, f"{label}: invalid table shape")
        _require(all(math.isfinite(t) for t in temperatures)
                 and all(a < b for a, b in zip(temperatures, temperatures[1:])),
                 f"{label}: temperatures must be finite and strictly increasing")
        _require(all(math.isfinite(v) and v > 0 for v in values),
                 f"{label}: nonpositive or nonfinite table value")
        source_bounds = [temperatures[0], temperatures[-1]]
        parameters = {"temperature_K": _kelvin(temperatures), "values": values}
    elif rule == "published_polynomial_in_kelvin":
        _require(reference["collection"] == "equations", f"{label}: expected published equation")
        coefficients = record["coefficients_ascending"]
        _require(coefficients and all(math.isfinite(v) for v in coefficients),
                 f"{label}: invalid polynomial coefficients")
        _require(record["temperature_variable"] == "temperature_K = temperature_C + 273.15",
                 f"{label}: unsupported polynomial temperature convention")
        source_bounds = record["valid_temperature_range_C"]
        _require(source_bounds is not None, f"{label}: missing polynomial temperature range")
        parameters = {"coefficients_ascending": coefficients}
    elif rule == "constant":
        _require(reference["collection"] == "constants", f"{label}: expected scalar constant")
        _require(math.isfinite(record["value"]) and record["value"] > 0, f"{label}: invalid constant")
        source_bounds = record.get("valid_temperature_range_C")
        parameters = {"value": record["value"]}
    else:
        raise ValueError(f"{label}: unsupported representation {rule}")

    bounds = model["model_temperature_range_C"]
    if source_bounds is not None:
        lo, hi = _interval(source_bounds, label)
        _require(lo <= bounds[0] and bounds[1] <= hi, f"{label}: model domain exceeds property evidence")
    return {
        "record_reference": reference,
        "source_record": record,
        "representation": rule,
        "unit": record["unit"],
        "parameters": parameters,
        "model_temperature_range_K": _kelvin(bounds),
        "source_temperature_range_K": _kelvin(source_bounds) if source_bounds is not None else None,
        "extrapolation": "forbidden",
    }


def _definitions(database):
    records = {}
    for collection, id_key in ID_KEYS.items():
        rows = database[collection]
        records[collection] = {r[id_key]: r for r in rows}
        _require(len(records[collection]) == len(rows), f"Duplicate IDs in {collection}")

    models = []
    for model in database["material_models"]:
        if not model.get("complete_thermal_property_set"):
            continue
        label = model["model_id"]
        _require(model.get("material_state_id") and model.get("condition") and model.get("pairing_basis"),
                 f"{label}: missing material-state definition")
        bounds = _interval(model["model_temperature_range_C"], label)
        _require(model["interpolation"]["extrapolation"] == "forbidden",
                 f"{label}: extrapolation policy must be explicit")
        props = {p: _resolve_property(p, model, records, database["source_registry"]) for p in UNITS}
        _require(math.isclose(props["rho"]["parameters"]["value"], model["nominal_density_kg_m3"],
                              rel_tol=1e-12), f"{label}: reference density disagrees with nominal density")
        _require(model["supports_initial_25C"] == (bounds[0] <= 25 <= bounds[1]),
                 f"{label}: incorrect initial-temperature flag")
        models.append({
            **model,
            "model_temperature_range_K": _kelvin(bounds),
            "property_definitions": props,
            "resolved_conductivity_direction": (
                model.get("conductivity_direction") or props["k"]["source_record"].get("direction")),
        })

    models.sort(key=lambda m: (m["family_id"], m["model_id"]))
    _require(len({m["model_id"] for m in models}) == len(models), "Duplicate model IDs")
    coverage = database["coverage"]
    _require(len(models) == coverage["complete_material_models"], "Coverage count mismatch")
    for family, count in Counter(m["family_id"] for m in models).items():
        _require(count == coverage["by_class"][family]["complete_property_sets"],
                 f"{family}: family coverage count mismatch")
    return models


def _index(models):
    # Some source models also specify surface emissivity, a boundary condition.
    return [{
        "model_id": m["model_id"],
        "model_temperature_range_K": m["model_temperature_range_K"],
        "properties": {p: m["properties"][p] for p in UNITS},
    } for m in models]


def build_manifest(database_bytes, database_name):
    """Export only the ordered model IDs, operating bounds and source references."""
    return {
        "schema_version": SCHEMA_VERSION,
        "source_database": database_name,
        "source_database_sha256": hashlib.sha256(database_bytes).hexdigest(),
        "models": _index(_definitions(json.loads(database_bytes))),
    }


def resolve_manifest(manifest, database_bytes):
    """Reconstruct source definitions in memory and reject stale or altered pairings."""
    _require(manifest["schema_version"] == SCHEMA_VERSION, "Unsupported material manifest version")
    _require(hashlib.sha256(database_bytes).hexdigest() == manifest["source_database_sha256"],
             "Material manifest is stale; regenerate it from the source database")
    models = _definitions(json.loads(database_bytes))
    _require(manifest["models"] == _index(models),
             "Manifest model IDs, bounds or property references differ from the database")
    return {**manifest, "models": models}


def load_manifest(manifest_path=DEFAULT_MANIFEST, *, database_path=None):
    """Load a verified index with its companion database or an explicit database."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_bytes())
    if database_path is None:
        database_path = path.with_name(manifest["source_database"])
        if not database_path.exists() and manifest["source_database"] == DEFAULT_DATABASE.name:
            database_path = DEFAULT_DATABASE
    return resolve_manifest(manifest, Path(database_path).read_bytes())
