"""Five-family normalized trajectory reconstruction with held-out source points."""

import numpy as np

from .donors import source_points
from .fitting import errors
from .response_groups import FAMILIES, family_members
from .table_curves import evaluate_curve
from .transfer import (DEFAULT_BANDWIDTH, make_family_trajectory,
                       normalize_trajectory_samples, trajectory_distance_weights)


def source_value(definition, temperature):
    """Evaluate available source data, never a fit to hidden target values."""
    t = np.asarray(temperature)
    parameters = definition['parameters']
    representation = definition['representation']
    if representation == 'constant':
        return np.full_like(t, parameters['value'], dtype=float)
    lo, hi = definition['source_temperature_range_K']
    if np.any(t < lo) or np.any(t > hi):
        raise ValueError('Source extrapolation is forbidden')
    if representation == 'piecewise_linear':
        return np.interp(t, parameters['temperature_K'], parameters['values'])
    if representation == 'published_polynomial_in_kelvin':
        return np.polynomial.polynomial.polyval(t, parameters['coefficients_ascending'])
    raise ValueError('Unsupported source representation')


def comparison_samples(definition, bounds, anchor):
    """Known auxiliary trajectory: source knots, or an explicitly sampled equation."""
    if definition['representation'] == 'constant':
        return np.array([anchor]), 'source_constant'
    if definition['representation'] == 'published_polynomial_in_kelvin':
        return np.linspace(*bounds, 31), '31_equation_evaluations_not_independent_observations'
    t = np.asarray(definition['parameters']['temperature_K'])
    t = t[(t >= bounds[0]) & (t <= bounds[1])]
    if len(t):
        return t, 'stored_source_knots'
    return np.array([anchor]), 'source_interpolation_at_anchor_no_interior_knots'


def predict_target(target_id, sources, donors, property_name='k'):
    """Retain alternating source points and reconstruct without reading hidden values.

    The anchor is the source point nearest 298.15 K within common support.
    Auxiliary properties use available source trajectories, except conductivity
    derived from caloric assumptions when reconstructing heat capacity.
    The target's own fitted curve is never used.
    """
    if property_name not in ('k', 'cp'):
        raise ValueError('Use k or cp')
    target = sources[target_id]
    members = family_members(sources, target['family_id'])
    donor_ids = [key for key in members if key != target_id]
    result = dict(model_id=target_id, material=target['material'], family_id=target['family_id'],
                  property=property_name, protocol='alternating', bandwidth_h=DEFAULT_BANDWIDTH,
                  distance_mode='anchor_normalized', donor_ids=donor_ids, transfer_validated=False)
    if not donor_ids:
        return {**result, 'status': 'no_family_donor',
                'reason': 'Only one material in this database family in the source library.'}
    definition = target['property_definitions'][property_name]
    if definition['representation'] != 'piecewise_linear':
        return {**result, 'status': 'no_stored_target_points',
                'reason': 'Target has a published equation or constant, not stored temperature-resolved points to withhold. It remains available as a donor.'}
    bounds = [max(sources[key]['model_temperature_range_K'][0] for key in members),
              min(sources[key]['model_temperature_range_K'][1] for key in members)]
    if bounds[0] >= bounds[1]:
        return {**result, 'status': 'no_common_interval',
                'reason': 'No supported interval shared by the target and family donors.'}
    temperatures = np.asarray(definition['source_record']['temperature_C'])+273.15
    indices = np.flatnonzero((temperatures >= bounds[0]) & (temperatures <= bounds[1]))
    if len(indices) < 2:
        return {**result, 'status': 'insufficient_target_points', 'temperature_range_K': bounds,
                'reason': 'Fewer than two stored target points inside common support; cannot retain an anchor and score a hidden value.'}
    anchor_index = int(indices[np.argmin(abs(temperatures[indices]-298.15))])
    observed = np.unique(np.append(indices[::2], anchor_index))
    hidden = np.setdiff1d(indices, observed)
    if not len(hidden):
        return {**result, 'status': 'insufficient_target_points', 'reason': 'No held-out point remains.'}
    anchor = float(temperatures[anchor_index])
    anchor_value = float(definition['source_record']['values'][anchor_index])
    features = ['k', 'cp']
    omitted = {}
    if property_name == 'cp' and target['property_definitions']['k']['source_record'].get('origin') in ('calculated', 'inverse_estimated'):
        features.remove('k')
        omitted['k'] = 'Source conductivity depends on caloric assumptions; excluded to prevent hidden-cp leakage.'

    normalized_target, normalized_donors = [], []
    comparison, shape_samples = {}, {}
    shape_omissions = {'rho': 'Constant density has no normalized temperature dependence.'}
    for prop in features:
        source = target['property_definitions'][prop]
        if prop == property_name:
            t, sample_kind = temperatures[observed], 'retained_target_observations'
            values = np.array([source['source_record']['values'][i] for i in observed])
            reference = anchor_value
        else:
            t, sample_kind = comparison_samples(source, bounds, anchor)
            values = source_value(source, t)
            reference = float(source_value(source, anchor))
        curves = [donors[key]['properties'][prop] for key in donor_ids]
        values_i = np.array([evaluate_curve(curve, t) for curve in curves])
        reference_i = np.array([float(evaluate_curve(curve, anchor)) for curve in curves])
        comparison[prop] = dict(temperature_K=t.tolist(), target_values=values.tolist(),
                                donor_values=values_i.tolist(), sampling=sample_kind)
        if not np.any(np.abs(t-anchor) > 1e-8):
            shape_omissions[prop] = 'Only the anchor is available; its normalized value is one for every material.'
            continue
        target_shape, donor_shapes = normalize_trajectory_samples(values, values_i, reference, reference_i)
        normalized_target.append(np.asarray(target_shape))
        normalized_donors.append(np.asarray(donor_shapes))
        shape_samples[prop] = dict(temperature_K=t.tolist(),
                                  target_values=np.asarray(target_shape).tolist(),
                                  donor_values=np.asarray(donor_shapes).tolist(),
                                  target_anchor=reference, donor_anchors=reference_i.tolist())
    if normalized_target:
        distances, weights = trajectory_distance_weights(normalized_target, normalized_donors)
    else:
        # With no shape information, identical zero scores give uniform weights.
        distances = np.zeros(len(donor_ids))
        weights = np.full(len(donor_ids), 1/len(donor_ids))
    curves = [donors[key]['properties'][property_name] for key in donor_ids]
    trajectory = make_family_trajectory(curves, weights, bounds, anchor, anchor_value,
                                       unit='W/(m K)' if property_name == 'k' else 'J/(kg K)')
    result.update(status='evaluated', reason='', temperature_range_K=bounds,
                  anchor_temperature_K=anchor, anchor_index=anchor_index, anchor_value=anchor_value,
                  observed_indices=observed.tolist(), hidden_indices=hidden.tolist(),
                  n_target_values_used=len(observed), omitted_features=omitted,
                  comparison_samples=comparison, shape_samples=shape_samples,
                  shape_properties=list(shape_samples), shape_omissions=shape_omissions,
                  shape_informative=bool(shape_samples), distances=distances.tolist(),
                  weights=weights.tolist(), trajectory=trajectory,
                  source_records={prop: target['property_definitions'][prop]['record_reference'] for prop in features})
    if property_name == 'cp':
        result['enthalpy'] = dict(kind='enthalpy', status='candidate_transfer', unit='J/kg',
                                 temperature_range_K=bounds, reference_temperature_K=anchor,
                                 reference_enthalpy_J_kg=0., cp=trajectory, transfer_validated=False)
    return result


def validate_transfers(manifest, library, property_name='k'):
    """Leave each material out of its donor pool; score withheld source points."""
    sources = {m['model_id']: m for m in manifest['models']}
    donors = {d['model_id']: d for d in library['donors']}
    if set(sources) != set(donors) or set(m['family_id'] for m in sources.values())-set(FAMILIES):
        raise ValueError('Manifest and donor library must match the five database families')
    results = []
    for target_id in sources:
        result = predict_target(target_id, sources, donors, property_name)
        if result['status'] == 'evaluated':
            # Reveal scoring values only after weights and trajectory are fixed.
            t, values = source_points(sources[target_id]['property_definitions'][property_name])
            hidden = result['hidden_indices']
            predicted = np.asarray(evaluate_curve(result['trajectory'], t[hidden]))
            if not np.isfinite(predicted).all() or np.any(predicted <= 0):
                raise ValueError('Transfer must produce finite positive property values')
            lo, hi = result['temperature_range_K']
            result.update(n_held_out=len(hidden), n_outside_overlap=int(((t < lo) | (t > hi)).sum()),
                          held_out_temperature_K=t[hidden].tolist(), held_out_source_values=values[hidden].tolist(),
                          predictions=predicted.tolist(), held_out_errors=errors(predicted, values[hidden]))
            result['evidence_note'] = 'Source-table reconstruction, not independent experimental validation. Donor fits contribute to error.'
            if len(hidden) == 1:
                result['evidence_note'] += ' Only one held-out point.'
            if result['family_id'] in ('F1', 'F5'):
                result['evidence_note'] += ' Some family entries share engineering tables or an empirical caloric basis.'
        results.append(result)
    return results
