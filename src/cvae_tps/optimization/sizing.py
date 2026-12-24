"""Exhaustive discrete enumeration and bracketed thickness bisection.

An 'exact discrete optimum' exhausts the supplied candidate set, at the stated
FE/time resolution and thickness tolerance. It is not an exact PDE solution.
Material-range or solver failures are errors, never converted to infeasibility.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass
class ThicknessBracket:
    lower_m: float
    upper_m: float
    peak_lower_K: float
    peak_upper_K: float
    evaluations: list
    at_lower_bound: bool = False


def bisect_thickness(peak_temperature, bounds, limit, *, tolerance=1e-5,
                     monotonicity_tolerance=.01, probes=9):
    """Return the feasible upper side of an infeasible/feasible bracket.

    Sampling checks the monotonicity assumption; it is not a mathematical
    proof between samples. Refuse a sampled reversal instead of reporting an
    unjustified optimum. The entire allowed interval must be evaluable.
    """
    lower, upper = map(float, bounds)
    if not 0 < lower < upper or not np.isfinite([lower, upper, limit, tolerance]).all() or tolerance <= 0:
        raise ValueError("Positive ordered thickness bounds and tolerance are required")
    if probes < 3 or monotonicity_tolerance < 0:
        raise ValueError("Use at least three monotonicity probes and a nonnegative tolerance")
    cache = {}
    def evaluate(thickness):
        if thickness not in cache:
            cache[thickness] = float(peak_temperature(thickness))
            if not np.isfinite(cache[thickness]):
                raise ValueError("Nonfinite peak temperature; this is not a valid infeasible design")
            ordered = sorted(cache.items())
            if np.any(np.diff([p for _, p in ordered]) > monotonicity_tolerance):
                raise ValueError("Peak temperature is not monotonically decreasing with thickness")
        return cache[thickness]
    for value in np.linspace(lower, upper, probes):
        evaluate(float(value))
    if evaluate(upper) > limit:
        raise ValueError("No feasible thickness within the supplied bounds")
    at_lower = evaluate(lower) <= limit
    if at_lower:
        upper = lower
    else:
        while upper-lower > tolerance:
            middle = (lower+upper)/2
            if evaluate(middle) <= limit:
                upper = middle
            else:
                lower = middle
    return ThicknessBracket(lower, upper, evaluate(lower), evaluate(upper),
                            [dict(thickness_m=x, peak_K=y) for x, y in sorted(cache.items())], at_lower)


def enumerate_combinations(candidate_layers, size_combination):
    """Evaluate every Cartesian-product choice; rank by total areal mass."""
    if not candidate_layers or any(len(layer) == 0 for layer in candidate_layers):
        raise ValueError("Every layer needs at least one candidate")
    rows = []
    for combination in product(*candidate_layers):
        row = dict(size_combination(combination))
        row["materials"] = [m.name for m in combination]
        if not np.isfinite(row["areal_mass_kg_m2"]) or row["areal_mass_kg_m2"] <= 0:
            raise ValueError("Sizing must return a positive finite areal mass")
        rows.append(row)
    rows.sort(key=lambda row: row["areal_mass_kg_m2"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows
