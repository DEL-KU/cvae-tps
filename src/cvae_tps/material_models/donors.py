"""Build candidate donor curves using explicit source-model assignments.

Empirical conductivity and heat-capacity fits share a source-interpolation
screen. New coefficients do not establish validated donor transfer.
"""

import numpy as np

from .equations import bernstein_basis, kelvin_coefficients
from .fitting import errors, fit_bernstein
from .table_curves import evaluate_curve, fit_shomate, shomate_basis, shomate_minimum
from .table_rules import (
    CONDUCTIVITY_DEGREES, MODEL_RULES, REPRESENTATION_LIMITS, SURROGATE_REASONS, rule_description,
)


def source_points(definition):
    record = definition['source_record']
    return np.asarray(record['temperature_C'])+273.15, np.asarray(record['values'])


def base_record(model, prop, rule):
    source = model['property_definitions'][prop]
    return {
        **rule_description(rule), 'unit': source['unit'],
        'temperature_range_K': model['model_temperature_range_K'],
        'source_record': source['record_reference'],
        'source_id': source['source_record']['source_id'],
        'source_locator': source['source_record'].get('locator'),
        'source_origin': source['source_record'].get('origin'),
        'source_condition': source['source_record'].get('condition'),
        'source_direction': source['source_record'].get('direction'),
        'status': 'candidate_fit', 'transfer_validated': False,
    }


def interpolation_check(source, bounds):
    """Source interpolation on 1001 uniform temperatures plus in-range knots."""
    knots = np.asarray(source['parameters']['temperature_K'])
    values = np.asarray(source['parameters']['values'])
    lo, hi = bounds
    if lo < knots[0] or hi > knots[-1]:
        raise ValueError('Representation screening would require source extrapolation')
    check = np.unique(np.r_[np.linspace(lo, hi, 1001), knots[(knots >= lo) & (knots <= hi)]])
    return check, np.interp(check, knots, values)


def fit_empirical_polynomial(model, prop, rule, degree):
    """Approximate the bounded source interpolation, then screen the residuals."""
    source = model['property_definitions'][prop]
    if source['representation'] != 'piecewise_linear':
        raise ValueError('Empirical polynomial fitting expects a tabulated source curve')
    if degree not in (2, 4):
        raise ValueError('Only the assigned quadratic and quartic surrogates are supported')
    kind = 'quadratic' if degree == 2 else 'quartic'
    curve = base_record(model, prop, rule)
    bounds = curve['temperature_range_K']
    knots = np.asarray(source['parameters']['temperature_K'])
    values = np.asarray(source['parameters']['values'])
    if bounds[0] < knots[0] or bounds[1] > knots[-1]:
        raise ValueError('Polynomial fitting would require source extrapolation')
    train = np.linspace(*bounds, 201)
    coefficients = fit_bernstein(train, np.interp(train, knots, values), bounds,
                                 degree=degree, relative_error=True)
    check, reference = interpolation_check(source, bounds)
    metrics = errors(bernstein_basis(check, bounds, degree) @ coefficients, reference)
    passed = bool(np.all(coefficients > 0) and all(metrics[key] <= limit for key, limit in REPRESENTATION_LIMITS.items()))
    curve.update(
        kind=kind, degree=degree, status='empirical_fit' if passed else 'blocked',
        bernstein_coefficients=coefficients.tolist(),
        kelvin_coefficients_ascending=kelvin_coefficients(coefficients, bounds).tolist(),
        fit_method='Least squares of relative errors at 201 uniformly spaced source-interpolation evaluations; derived values, not new observations',
        n_fit_evaluations=len(train), n_check_evaluations=len(check),
        representation_errors=metrics, representation_limits=REPRESENTATION_LIMITS,
        passes_representation_screen=passed,
        applicability='Empirical approximation on the source model interval; coefficients are not transport-mechanism parameters.',
    )
    if not passed:
        curve['reason'] = f'Degree-{degree} polynomial fails the provisional positivity / 5% RMS / 15% maximum representation screen'
    return curve


def fit_empirical_conductivity(model, physical_rule, degree=2):
    kind = 'quadratic' if degree == 2 else 'quartic'
    curve = fit_empirical_polynomial(model, 'k', f'empirical_{kind}', degree)
    curve.update(physical_rule_considered=rule_description(physical_rule),
                 surrogate_reason=SURROGATE_REASONS[physical_rule])
    return curve


def build_property(model, prop, rule):
    source = model['property_definitions'][prop]
    curve = base_record(model, prop, rule)
    if rule == 'empirical_cp_quartic':
        if prop != 'cp':
            raise ValueError('The heat-capacity quartic requires cp data')
        return fit_empirical_polynomial(model, prop, rule, degree=4)
    if rule in SURROGATE_REASONS:
        if prop != 'k':
            raise ValueError('Empirical polynomial exception is for conductivity only')
        return fit_empirical_conductivity(model, rule, CONDUCTIVITY_DEGREES.get(model['model_id'], 2))
    if rule in ('steel_linear', 'pekk_linear', 'ultem_linear'):
        if source['representation'] != 'piecewise_linear':
            raise ValueError('The assigned interpolation rule requires tabulated knots')
        curve.update(kind='piecewise_linear', status='source_rule_retained', **source['parameters'])
    elif rule == 'peek_cubic':
        if source['representation'] != 'published_polynomial_in_kelvin':
            raise ValueError('PEEK requires its published Kelvin polynomial')
        coefficients = source['parameters']['coefficients_ascending']
        if len(coefficients) != 4:
            raise ValueError('Expected four published cubic coefficients')
        curve.update(kind='polynomial', status='source_rule_retained', coefficients=coefficients)
    elif rule == 'shomate':
        curve.update(kind='shomate', coefficient_convention='[A/M, B/M, C/M, D/M, E/M]; t=T/1000',
                     applicability='Candidate fit to this source state; single-phase applicability and coefficients are not independently validated.')
        if source['representation'] == 'constant':
            coefficients = [source['parameters']['value'], 0, 0, 0, 0]
            curve.update(status='source_constant_retained', fit_method='Constant source value; Shomate temperature terms zero')
        else:
            t, y = source_points(source)
            coefficients = fit_shomate(t, y).tolist()
            curve.update(fit_method='Least squares of relative residuals at source points; equal weight per point',
                         n_source_points=len(t), residual_degrees_of_freedom=len(t)-5,
                         fit_temperature_range_K=[float(min(t)), float(max(t))],
                         source_fit_errors=errors(shomate_basis(t) @ coefficients, y))
        curve['coefficients'] = coefficients
        curve['minimum_over_model_interval'] = shomate_minimum(coefficients, curve['temperature_range_K'])
        if source['representation'] != 'constant':
            check, reference = interpolation_check(source, curve['temperature_range_K'])
            metrics = errors(shomate_basis(check) @ coefficients, reference)
            passed = bool(curve['minimum_over_model_interval'] > 0
                          and all(metrics[key] <= limit for key, limit in REPRESENTATION_LIMITS.items()))
            curve.update(status='empirical_fit' if passed else 'blocked',
                         representation_errors=metrics, representation_limits=REPRESENTATION_LIMITS,
                         passes_representation_screen=passed, n_check_evaluations=len(check))
            if not passed:
                curve['reason'] = 'Shomate fit fails the positivity / 5% RMS / 15% maximum representation screen'
                # Preserve the failed fit for audit; use the original source knots.
                return {**base_record(model, prop, 'cp_linear_fallback'),
                        'kind': 'piecewise_linear', 'status': 'source_interpolation_fallback',
                        **source['parameters'], 'rejected_fit': curve,
                        'fallback_reason': curve['reason']}
        elif curve['minimum_over_model_interval'] <= 0:
            curve.update(status='blocked', reason='Fitted heat capacity is nonpositive inside the model interval')
    else:
        raise ValueError(f'No implementation for assigned rule: {rule}')
    return curve


def carbon_conductivity(model, database, cp):
    """Enforce k=alpha*rho*cp with explicitly linked, matched source records."""
    curve = base_record(model, 'k', 'carbon_k')
    source = model['property_definitions']['k']['source_record']
    inputs = source['calculation_inputs']
    alpha = next(s for s in database['series'] if s['series_id'] == inputs['thermal_diffusivity_id'])
    for field in ('material_state_id', 'source_id', 'condition', 'direction'):
        if alpha.get(field) != source.get(field):
            raise ValueError(f'Carbon-carbon diffusivity mismatch: {field}')
    density = model['property_definitions']['rho']
    if density['record_reference']['id'] != inputs['density_id']:
        raise ValueError('Carbon-carbon density does not match the source calculation')
    for prop in ('cp', 'rho'):
        record = model['property_definitions'][prop]['source_record']
        for field in ('material_state_id', 'source_id', 'condition'):
            if record.get(field) != source.get(field):
                raise ValueError(f'Carbon-carbon {prop} mismatch: {field}')
    if alpha['unit'] != 'm2/s' or density['unit'] != 'kg/m3' or cp['unit'] != 'J/(kg K)':
        raise ValueError('Carbon-carbon product requires SI diffusivity, density and heat capacity')
    knots = (np.asarray(alpha['temperature_C'])+273.15).tolist()
    lo, hi = curve['temperature_range_K']
    if lo < min(knots) or hi > max(knots):
        raise ValueError('Carbon-carbon diffusivity would require extrapolation')
    if cp['status'] == 'blocked':
        return {**curve, 'status': 'blocked', 'kind': 'unavailable', 'reason': 'Heat-capacity fit is blocked'}
    curve.update(kind='diffusivity_product', status='source_relation_reconstructed',
                 density=density['parameters']['value'], cp=cp,
                 alpha={'kind': 'piecewise_linear', 'temperature_K': knots, 'values': alpha['values'],
                        'source_record': {'collection': 'series', 'id': alpha['series_id']},
                        'unit': alpha['unit']},
                 interpolation_note='Linear interpolation of source diffusivity is an implementation choice; k is always alpha*rho*cp. Not globally C1 at diffusivity knots.')
    return curve


def add_diagnostics(curve, source):
    """Compare only stored source points inside the evaluation domain."""
    if curve['status'] == 'blocked' or 'values' not in source['source_record']:
        return
    t, y = source_points(source)
    lo, hi = curve['temperature_range_K']
    inside = (t >= lo) & (t <= hi)
    curve['n_source_points_inside_model_interval'] = int(inside.sum())
    if inside.any():
        curve['in_domain_source_errors'] = errors(evaluate_curve(curve, t[inside]), y[inside])


def fit_donor_library(manifest, database):
    models = manifest['models']
    if {m['model_id'] for m in models} != set(MODEL_RULES):
        raise ValueError('Update the explicit rule mapping when the model catalog changes')
    donors = []
    for model in models:
        k_rule, cp_rule = MODEL_RULES[model['model_id']]
        cp = build_property(model, 'cp', cp_rule)
        k = (carbon_conductivity(model, database, cp) if k_rule == 'carbon_k'
             else build_property(model, 'k', k_rule))
        for prop, curve in [('k', k), ('cp', cp)]:
            add_diagnostics(curve, model['property_definitions'][prop])
        rho = {**base_record(model, 'rho', 'density'), 'kind': 'constant',
               'status': 'source_constant_retained',
               'reference_temperature_C': model['property_definitions']['rho']['source_record'].get('temperature_C'),
               'value': model['property_definitions']['rho']['parameters']['value']}
        h = {**rule_description('enthalpy'), 'kind': 'enthalpy', 'unit': 'J/kg',
             'temperature_range_K': model['model_temperature_range_K'], 'cp': cp,
             'reference_temperature_K': model['enthalpy']['reference_temperature_C']+273.15,
             'reference_enthalpy_J_kg': model['enthalpy']['reference_enthalpy_J_kg'],
             'status': 'derived' if cp['status'] != 'blocked' else 'blocked',
             'transfer_validated': False}
        if h['status'] == 'blocked':
            h['reason'] = 'Heat-capacity fit is blocked'
        donors.append({
            'model_id': model['model_id'], 'material': model['material'],
            'family_id': model['family_id'], 'material_state_id': model['material_state_id'],
            'condition': model['condition'], 'source_ids': model['source_ids'],
            'pairing_basis': model['pairing_basis'],
            'temperature_restrictions': model.get('temperature_restrictions', []),
            'source_model_notes': model.get('notes', []),
            'conductivity_pressure_Pa': model.get('conductivity_pressure_Pa'),
            'temperature_range_K': model['model_temperature_range_K'], 'extrapolation': 'forbidden',
            'properties': dict(k=k, cp=cp, rho=rho, h=h),
            'all_properties_evaluable': k['status'] != 'blocked' and cp['status'] != 'blocked',
            'transfer_validated': False,
        })
    return donors
