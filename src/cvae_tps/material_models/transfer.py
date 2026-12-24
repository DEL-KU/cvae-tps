"""Anchor-normalized trajectory weighting and bounded donor mixtures."""

import numpy as np
import jax.numpy as jnp
from jax.scipy.special import logsumexp

from .equations import quadratic_basis
from .table_curves import evaluate_curve


DEFAULT_BANDWIDTH = 0.1


def normalize_trajectory_samples(target, donors, target_anchor, donor_anchors):
    """Divide each positive trajectory by its own positive reference value.

    Arrays have shapes (temperatures,), (donors, temperatures), scalar and
    (donors,), respectively. This operation supports JAX differentiation.
    """
    return (jnp.asarray(target)/target_anchor,
            jnp.asarray(donors)/jnp.asarray(donor_anchors)[:, None])


def smooth_trajectory_weights(target_values, donor_values, bandwidth=DEFAULT_BANDWIDTH):
    """JAX weights: average squared log ratios over temperatures, then properties.

    One array per property: target (temperatures,), donors (donors, temperatures).
    Inputs are anchor-normalized shapes; only available target observations belong here.
    """
    per_property = jnp.stack([
        jnp.mean((jnp.log(jnp.asarray(donor))-jnp.log(jnp.asarray(target)))**2, axis=1)
        for target, donor in zip(target_values, donor_values)
    ])
    scores = -jnp.mean(per_property, axis=0)/bandwidth**2
    return jnp.exp(scores-logsumexp(scores))


def trajectory_distance_weights(target_values, donor_values, bandwidth=DEFAULT_BANDWIDTH):
    """Validate positive trajectory samples and return log-RMS distances/weights."""
    if len(target_values) != len(donor_values) or not len(target_values):
        raise ValueError('Supply matching nonempty property lists')
    count = None
    for target, donor in zip(target_values, donor_values):
        target, donor = np.asarray(target), np.asarray(donor)
        if target.ndim != 1 or not len(target) or donor.ndim != 2 or donor.shape[1] != len(target) or not len(donor):
            raise ValueError('Expected target (temperatures,) and donor (donors, temperatures) arrays')
        if count is not None and len(donor) != count:
            raise ValueError('Every property must use the same donor set')
        count = len(donor)
        if not np.isfinite(target).all() or not np.isfinite(donor).all() or np.any(target <= 0) or np.any(donor <= 0):
            raise ValueError('Trajectory values must be positive and finite')
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Bandwidth must be positive and finite')
    squared = np.mean([np.mean(np.log(np.asarray(d)/np.asarray(t))**2, axis=1)
                       for t, d in zip(target_values, donor_values)], axis=0)
    return np.sqrt(squared), np.asarray(smooth_trajectory_weights(target_values, donor_values, bandwidth))


def transfer_quadratics(donor_curves, weights, bounds, anchor_temperature, anchor_value):
    """Rebase, normalize, average, and anchor; never extrapolate donor curves.

    Returns Bernstein coefficients on the common interval. Material-state
    compatibility must be justified by the caller before invoking this function.
    """
    weights = np.asarray(weights, float)
    if weights.shape != (len(donor_curves),) or not len(weights) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Use one nonnegative weight per donor, summing to one')
    lo, hi = bounds
    if not np.isfinite([anchor_temperature, anchor_value]).all() or anchor_value <= 0 or not lo <= anchor_temperature <= hi:
        raise ValueError('Use a positive anchor inside the common interval')
    anchor_basis = quadratic_basis(anchor_temperature, bounds)
    normalized = []
    for curve in donor_curves:
        if curve['kind'] != 'quadratic' or not curve.get('passes_representation_screen', False):
            raise ValueError('Coefficient averaging requires screened quadratic donors')
        source_lo, source_hi = curve['temperature_range_K']
        if lo < source_lo or hi > source_hi:
            raise ValueError('The common interval must lie inside every donor interval')
        # Three evaluations exactly change the basis of an existing quadratic.
        values = quadratic_basis([lo, (lo+hi)/2, hi], (source_lo, source_hi)) @ curve['bernstein_coefficients']
        coefficients = np.array([values[0], 2*values[1]-(values[0]+values[2])/2, values[2]])
        if np.any(coefficients <= 0):
            raise ValueError('Expected positive coefficients on the restricted interval')
        normalized.append(coefficients/(anchor_basis @ coefficients))
    coefficients = anchor_value * (weights @ np.asarray(normalized))
    return coefficients


def make_family_trajectory(donor_curves, weights, bounds, anchor_temperature, anchor_value, unit='W/(m K)'):
    """Build an anchored trajectory without converting unlike equation forms.

    Quadratics use exact coefficient averaging on a common basis. Other forms
    retain their equations inside an explicit weighted sum of normalized curves.
    """
    weights = np.asarray(weights, float)
    if weights.shape != (len(donor_curves),) or not len(weights) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('Use one nonnegative weight per donor, summing to one')
    lo, hi = bounds
    if not np.isfinite([lo, hi, anchor_temperature, anchor_value]).all() or not 0 < lo < hi or not lo <= anchor_temperature <= hi or anchor_value <= 0:
        raise ValueError('Use a positive anchor inside a finite common interval')
    for curve in donor_curves:
        if curve.get('unit', unit) != unit:
            raise ValueError('Donor units must match the transferred property')
        if curve['status'] == 'blocked' or lo < curve['temperature_range_K'][0] or hi > curve['temperature_range_K'][1]:
            raise ValueError('Donors must be evaluable throughout the common interval')
    result = dict(status='candidate_transfer', temperature_range_K=list(bounds),
                  unit=unit, transfer_validated=False,
                  anchor_temperature_K=anchor_temperature, anchor_value=anchor_value)
    if all(c['kind'] == 'quadratic' for c in donor_curves):
        coefficients = transfer_quadratics(donor_curves, weights, bounds, anchor_temperature, anchor_value)
        return {**result, 'kind': 'quadratic', 'bernstein_coefficients': coefficients.tolist()}
    anchors = np.array([float(evaluate_curve(c, anchor_temperature)) for c in donor_curves])
    if not np.isfinite(anchors).all() or np.any(anchors <= 0):
        raise ValueError('Every donor must have a positive finite anchor value')
    return {**result, 'kind': 'anchored_mixture', 'donor_curves': donor_curves,
            'scaled_weights': (anchor_value*weights/anchors).tolist()}
