"""Measured, bounded property curves; all runtime evaluations are float64 JAX.

PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) is C1 and preserves monotonicity on each data interval. A globally
monotone interpolant is only possible if the observations themselves are
monotone. Nonmonotone conductivity and duplicate averaging require explicit
opt-in and are retained in the provenance; extrapolation always returns NaN.
"""

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly


@dataclass(eq=False, frozen=True)
class PropertyCurve:
    knots: object
    coefficients: object
    name: str = ""

    def __post_init__(self):
        x, c = np.asarray(self.knots), np.asarray(self.coefficients)
        if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0) or not np.all(np.isfinite(x)):
            raise ValueError("Curve knots must be finite and strictly increasing")
        if c.ndim != 2 or c.shape[1] != len(x)-1 or not np.all(np.isfinite(c)):
            raise ValueError("One finite polynomial coefficient column is required per interval")
        # Resolve host bounds before any JIT tracing.
        _ = self.bounds

    @classmethod
    def interpolate(cls, temperature, values, *, name="", require_monotone=True):
        x, y = np.asarray(temperature, float), np.asarray(values, float)
        if x.ndim != 1 or y.shape != x.shape or len(x) < 2:
            raise ValueError("A curve needs at least two paired observations")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(np.diff(x) <= 0):
            raise ValueError("Temperatures must be finite, unique, and increasing")
        if require_monotone and not (np.all(np.diff(y) >= 0) or np.all(np.diff(y) <= 0)):
            raise ValueError(f"{name}: nonmonotone observations cannot have a monotone interpolant")
        spline = PchipInterpolator(x, y, extrapolate=False)
        return cls(jnp.asarray(x), jnp.asarray(spline.c), name)

    @cached_property
    def bounds(self):
        knots = np.asarray(self.knots)
        return float(knots[0]), float(knots[-1])

    def __call__(self, temperature):
        t = jnp.asarray(temperature)
        index = jnp.clip(jnp.searchsorted(self.knots, t, side="right") - 1, 0, len(self.knots) - 2)
        dx = t - self.knots[index]
        value = jnp.zeros_like(t)
        for coefficient in self.coefficients:
            value = value * dx + jnp.asarray(coefficient)[index]
        return jnp.where((t >= self.knots[0]) & (t <= self.knots[-1]), value, jnp.nan)

    def derivative(self):
        degree = len(self.coefficients) - 1
        coefficients = np.asarray(self.coefficients)[:-1] * np.arange(degree, 0, -1)[:, None]
        if degree == 0:
            coefficients = np.zeros((1, len(self.knots)-1))
        return PropertyCurve(self.knots, coefficients, self.name + " derivative")

    def integral(self):
        # Integrate each polynomial exactly and choose constants for continuity.
        integral = PPoly(np.asarray(self.coefficients), np.asarray(self.knots)).antiderivative()
        return PropertyCurve(self.knots, jnp.asarray(integral.c), self.name + " integral")


@dataclass(eq=False, frozen=True)
class ThermalMaterial:
    name: str
    density: float
    conductivity: PropertyCurve
    enthalpy: PropertyCurve
    provenance: dict

    def __post_init__(self):
        lo, hi = self.bounds
        if not np.isfinite(self.density) or self.density <= 0 or lo >= hi:
            raise ValueError("Positive density and overlapping property ranges are required")
        # Check every polynomial extremum, not just a sampling grid.
        for curve in (self.conductivity, self.enthalpy.derivative()):
            polynomial = PPoly(np.asarray(curve.coefficients), np.asarray(curve.knots), extrapolate=False)
            roots = polynomial.derivative().roots(extrapolate=False)
            points = np.unique(np.r_[lo, hi, curve.knots, roots[np.isfinite(roots)]])
            points = points[(points >= lo) & (points <= hi)]
            values = polynomial(points)
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError("Conductivity and dh/dT must remain positive throughout the usable range")

    @cached_property
    def bounds(self):
        return max(self.conductivity.bounds[0], self.enthalpy.bounds[0]), min(self.conductivity.bounds[1], self.enthalpy.bounds[1])

    def heat_capacity(self, temperature):
        return self.enthalpy.derivative()(temperature)

    def frozen_at(self, temperature):
        lo, hi = self.bounds
        if not lo <= temperature <= hi:
            raise ValueError("Reference temperature lies outside measured range")
        k = float(self.conductivity(temperature))
        cp = float(self.enthalpy.derivative()(temperature))
        return ThermalMaterial(self.name, self.density,
            PropertyCurve.interpolate([lo, hi], [k, k], name="constant k"),
            PropertyCurve.interpolate([lo, hi], [0, cp*(hi-lo)], name="constant cp enthalpy"),
            {**self.provenance, "frozen_at_K": temperature})


def analytic_material(name="analytic", rho=1., k=1., k_slope=.01, cp=1., cp_slope=.002,
                      bounds=(250., 1800.), reference=300.):
    """Fictitious positive linear k, linear cp, exactly quadratic h (SI units)."""
    lo, hi = bounds
    d = lo-reference
    knots = jnp.array([lo, hi])
    conductivity = PropertyCurve(knots, jnp.array([[k_slope], [k+k_slope*d]]), "analytic k")
    enthalpy = PropertyCurve(knots, jnp.array([[cp_slope/2], [cp+cp_slope*d],
                                             [cp*d+cp_slope*d*d/2]]), "analytic h")
    return ThermalMaterial(name, rho, conductivity, enthalpy,
                           {"basis": "fictitious analytical", "reference_K": reference})


def material_from_records(k_record, caloric_record, density, *, density_source,
                          average_repeats=False, allow_nonmonotone_k=False):
    """Build a measured model from explicitly chosen, state-compatible series.

    The caller must establish specimen/pressure/state compatibility; matching
    material names alone is insufficient. Never merges different series.
    Density is a fixed reference-volume density (no expansion in this model).
    """
    if k_record["material"] != caloric_record["material"]:
        raise ValueError("Cannot combine different materials")
    if any(r.get("origin") != "measured" for r in (k_record, caloric_record)):
        raise ValueError("Phase 3 production curves require measured records")
    if not density_source:
        raise ValueError("Density requires a source/locator")
    if k_record["property"] != "k" or k_record["unit"] != "W/(m K)":
        raise ValueError("Expected measured conductivity in W/(m K)")
    if (caloric_record["property"], caloric_record["unit"]) not in (("cp", "J/(kg K)"), ("specific_enthalpy", "J/kg")):
        raise ValueError("Expected specific enthalpy or mass-specific heat capacity")
    summaries = []
    def prepare(record, monotone):
        x, y = np.asarray(record["temperature_C"], float) + 273.15, np.asarray(record["values"], float)
        order = np.argsort(x)
        x, y = x[order], y[order]
        unique, counts = np.unique(x, return_counts=True)
        if np.any(counts > 1):
            if not average_repeats:
                raise ValueError(f"{record['series_id']}: duplicate temperatures require explicit averaging policy")
            y = np.array([y[x == t].mean() for t in unique])
            x = unique
        summaries.append({"series_id": record["series_id"], "source_id": record["source_id"],
                          "page": record.get("page"), "locator": record.get("locator"),
                          "averaged_repeats": bool(np.any(counts > 1)), "raw_record": record})
        return PropertyCurve.interpolate(x, y, name=record["series_id"], require_monotone=monotone)
    k = prepare(k_record, not allow_nonmonotone_k)
    h = prepare(caloric_record, caloric_record["property"] == "specific_enthalpy")
    if caloric_record["property"] == "cp":
        if np.any(np.asarray(h.coefficients[-1]) <= 0):
            raise ValueError("Heat capacity must be positive")
        h = h.integral()
    return ThermalMaterial(k_record["material"], density, k, h,
                           {"basis": "measured", "records": summaries, "density_source": density_source,
                            "allow_nonmonotone_k": allow_nonmonotone_k})


def load_material(path, k_id, caloric_id, density, **policies):
    records = {r["series_id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))["series"]}
    return material_from_records(records[k_id], records[caloric_id], density, **policies)
