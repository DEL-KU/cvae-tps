"""Evaluate the selected table equations in Kelvin; forbid extrapolation.

Shomate coefficients are mass-specific (A/M, B/M, C/M, D/M, E/M).
This avoids assigning a fictitious molar mass to a composite.
"""

import jax.numpy as jnp
import numpy as np

from .equations import bernstein, quadratic


def shomate_basis(temperature):
    t = np.asarray(temperature, float) / 1000
    if not np.isfinite(t).all() or np.any(t <= 0):
        raise ValueError('Temperatures must be positive finite Kelvin values')
    return np.stack([np.ones_like(t), t, t**2, t**3, 1/t**2], axis=-1)


def fit_shomate(temperature, values):
    """Minimize squared relative residuals at supplied source points only."""
    basis = shomate_basis(temperature)
    y = np.asarray(values, float)
    if basis.ndim != 2 or y.shape != (len(basis),) or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError('Expected positive finite property values, one per temperature')
    matrix = basis / y[:, None]
    scale = np.linalg.norm(matrix, axis=0)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix/scale, np.ones(len(y)), rcond=None)
    if rank != 5:
        raise ValueError('Five independent temperature samples are needed for Shomate fitting')
    return coefficients / scale


def shomate_minimum(coefficients, bounds):
    """Check endpoints and every stationary point, not just a plotting grid."""
    a, b, c, d, e = coefficients
    roots = np.polynomial.polynomial.polyroots([-2*e, 0, 0, b, 2*c, 3*d])
    lo, hi = np.asarray(bounds)/1000
    interior = [r.real*1000 for r in roots if abs(r.imag) < 1e-9 and lo < r.real < hi]
    return float(np.min(shomate_basis([*bounds, *interior]) @ coefficients))


def _value(curve, temperature):
    t = jnp.asarray(temperature, dtype=float)
    kind = curve['kind']
    if kind == 'quadratic':
        return quadratic(t, curve['bernstein_coefficients'], curve['temperature_range_K'])
    if kind == 'quartic':
        return bernstein(t, curve['bernstein_coefficients'], curve['temperature_range_K'])
    if kind == 'shomate':
        a, b, c, d, e = curve['coefficients']
        x = t/1000
        return a+b*x+c*x**2+d*x**3+e/x**2
    if kind == 'polynomial':
        return jnp.polyval(jnp.asarray(curve['coefficients'][::-1]), t)
    if kind == 'piecewise_linear':
        return jnp.interp(t, jnp.asarray(curve['temperature_K']), jnp.asarray(curve['values']))
    if kind == 'constant':
        return jnp.full_like(t, curve['value'])
    if kind == 'diffusivity_product':
        return _value(curve['alpha'], t)*curve['density']*_value(curve['cp'], t)
    if kind == 'anchored_mixture':
        return sum(weight*_value(donor, t) for weight, donor
                   in zip(curve['scaled_weights'], curve['donor_curves']))
    if kind == 'enthalpy':
        return curve['reference_enthalpy_J_kg'] + integrate_heat_capacity(
            curve['cp'], t, curve['reference_temperature_K'])
    raise ValueError(f'Unknown curve kind: {kind}')


def evaluate_curve(curve, temperature):
    if curve['status'] == 'blocked':
        raise ValueError(curve['reason'])
    t = jnp.asarray(temperature, dtype=float)
    lo, hi = curve['temperature_range_K']
    return jnp.where((t >= lo) & (t <= hi), _value(curve, t), jnp.nan)


def integrate_heat_capacity(curve, temperature, reference):
    """Exact integral for each retained heat-capacity representation."""
    def primitive(t):
        t = jnp.asarray(t, dtype=float)
        if curve['kind'] == 'anchored_mixture':
            return sum(weight*integrate_heat_capacity(donor, t, reference)
                       for weight, donor in zip(curve['scaled_weights'], curve['donor_curves']))
        if curve['kind'] == 'constant':
            return curve['value']*t
        if curve['kind'] in ('quadratic', 'quartic'):
            # Integral of a degree-n Bernstein curve has cumulative coefficients.
            coefficients = jnp.asarray(curve['bernstein_coefficients'])
            lo, hi = curve['temperature_range_K']
            integrated = (hi-lo)*jnp.r_[0., jnp.cumsum(coefficients)/len(coefficients)]
            return bernstein(t, integrated, (lo, hi))
        if curve['kind'] == 'shomate':
            a, b, c, d, e = curve['coefficients']
            x = t/1000
            return 1000*(a*x+b*x**2/2+c*x**3/3+d*x**4/4-e/x)
        if curve['kind'] == 'polynomial':
            return sum(c*t**(i+1)/(i+1) for i, c in enumerate(curve['coefficients']))
        if curve['kind'] == 'piecewise_linear':
            knots = jnp.asarray(curve['temperature_K'])
            values = jnp.asarray(curve['values'])
            dt = jnp.clip(t[..., None]-knots[:-1], 0, jnp.diff(knots))
            slopes = jnp.diff(values)/jnp.diff(knots)
            return jnp.sum(values[:-1]*dt+slopes*dt**2/2, axis=-1)
        raise ValueError('Unsupported heat-capacity integral')
    lo, hi = curve['temperature_range_K']
    t = jnp.asarray(temperature, dtype=float)
    valid = (t >= lo) & (t <= hi) & (reference >= lo) & (reference <= hi)
    return jnp.where(valid, primitive(t)-primitive(reference), jnp.nan)
