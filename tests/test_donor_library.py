"""Equation and provenance checks, not experimental or donor-transfer validation."""

from copy import deepcopy
import json
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.integrate import quad

from cvae_tps.material_models.manifest import load_manifest
from cvae_tps.material_models.donors import fit_donor_library, carbon_conductivity, fit_empirical_conductivity
from cvae_tps.material_models.equations import bernstein, bernstein_basis, quadratic_basis
from cvae_tps.material_models.fitting import errors, fit_bernstein
from cvae_tps.material_models.table_curves import (
    evaluate_curve, fit_shomate, integrate_heat_capacity, shomate_basis, shomate_minimum,
)

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def library():
    manifest = load_manifest()
    database = json.loads((ROOT/'data/properties_thermal_nonablative.json').read_text())
    donors = fit_donor_library(manifest, database)
    return manifest, database, {d['model_id']: d for d in donors}


def test_shomate_recovers_coefficients_and_unit_scaling():
    t = np.linspace(300, 1800, 31)
    coefficients = np.array([700, 200, -30, 5, -10])
    y = shomate_basis(t) @ coefficients
    np.testing.assert_allclose(fit_shomate(t, y), coefficients, atol=1e-8)
    np.testing.assert_allclose(fit_shomate(t, y*1000)/1000, coefficients, atol=1e-8)
    with pytest.raises(ValueError, match='Five independent'):
        fit_shomate([300, 400, 500], [100, 200, 300])
    with pytest.raises(ValueError, match='positive finite'):
        fit_shomate(t, -y)


def test_shomate_minimum_detects_interior_negative_value():
    # cp=(t-1)^2-0.01 has positive endpoints and a negative interior minimum.
    assert shomate_minimum([.99, -2, 1, 0, 0], [500, 1500]) == pytest.approx(-.01)
    assert shomate_minimum([42, 0, 0, 0, 0], [500, 1500]) == 42


def test_assignments_are_explicit_and_blocked_curves_cannot_be_used(library):
    manifest, database, donors = library
    assert len(donors) == 25
    assert sum(d['all_properties_evaluable'] for d in donors.values()) == 25
    assert sum(d['properties']['k']['status'] == 'empirical_fit' for d in donors.values()) == 15
    assert sum(d['properties']['k']['kind'] == 'quadratic' for d in donors.values()) == 14
    for donor in donors.values():
        assert donor['transfer_validated'] is False
        k = donor['properties']['k']
        if k['status'] == 'blocked':
            assert k['reason'] and not k['passes_representation_screen']
            with pytest.raises(ValueError):
                evaluate_curve(k, np.mean(donor['temperature_range_K']))
    ti = donors['myers2000_ti64']['properties']
    assert ti['cp']['rule_id'] == 'empirical_cp_quartic'
    assert ti['cp']['kind'] == 'quartic' and ti['cp']['passes_representation_screen']
    assert ti['k']['status'] == 'empirical_fit'
    assert ti['k']['rule_id'] == 'empirical_quartic'
    assert ti['k']['degree'] == 4
    assert ti['k']['physical_rule_considered']['rule_id'] == 'cryogenic_k'
    model = next(m for m in manifest['models'] if m['model_id'] == 'myers2000_ti64')
    rejected = fit_empirical_conductivity(model, 'cryogenic_k', degree=2)
    assert rejected['status'] == 'blocked'
    with pytest.raises(ValueError, match='fails'):
        evaluate_curve(rejected, 300.)
    changed = deepcopy(manifest)
    changed['models'][0]['model_id'] = 'unassigned_material'
    with pytest.raises(ValueError, match='explicit rule mapping'):
        fit_donor_library(changed, database)


def test_source_interpolation_and_published_coefficients_are_preserved(library):
    manifest, _, donors = library
    for model in manifest['models']:
        for prop in ('k', 'cp'):
            curve = donors[model['model_id']]['properties'][prop]
            source = model['property_definitions'][prop]
            if curve['kind'] == 'piecewise_linear':
                assert curve['temperature_K'] == source['parameters']['temperature_K']
                assert curve['values'] == source['parameters']['values']
                t = np.linspace(*curve['temperature_range_K'], 51)
                np.testing.assert_allclose(evaluate_curve(curve, t),
                                           np.interp(t, curve['temperature_K'], curve['values']))
            if curve['kind'] == 'polynomial':
                assert curve['coefficients'] == source['parameters']['coefficients_ascending']


def test_relative_quadratic_fit_and_units():
    t = np.linspace(300, 1300, 41)
    truth = np.array([.1, .2, .6])
    values = quadratic_basis(t, (300, 1300)) @ truth
    for scale in (1, 1000):
        actual = fit_bernstein(t, values*scale, (300, 1300), degree=2, relative_error=True)
        np.testing.assert_allclose(actual/scale, truth, rtol=1e-9)


def test_empirical_polynomial_screen_matches_source_and_derivatives(library):
    manifest, _, donors = library
    for model in manifest['models']:
        curve = donors[model['model_id']]['properties']['k']
        if curve['kind'] not in ('quadratic', 'quartic'):
            continue
        bounds = curve['temperature_range_K']
        source = model['property_definitions']['k']['parameters']
        knots = np.array(source['temperature_K'])
        t = np.unique(np.r_[np.linspace(*bounds, 1001), knots[(knots >= bounds[0]) & (knots <= bounds[1])]])
        coefficients = np.array(curve['bernstein_coefficients'])
        predicted = bernstein_basis(t, bounds, curve['degree']) @ coefficients
        expected = errors(predicted, np.interp(t, knots, source['values']))
        assert expected == curve['representation_errors']
        passed = all(expected[key] <= limit for key, limit in curve['representation_limits'].items())
        assert passed == curve['passes_representation_screen']
        np.testing.assert_allclose(np.polynomial.polynomial.polyval(t, curve['kelvin_coefficients_ascending']), predicted, rtol=1e-9)
        if passed:
            derivative = jax.grad(lambda x: evaluate_curve(curve, x))(np.mean(bounds))
            power_derivative = np.polynomial.polynomial.polyder(curve['kelvin_coefficients_ascending'])
            assert float(derivative) == pytest.approx(np.polynomial.polynomial.polyval(np.mean(bounds), power_derivative))


def test_quartic_fit_units_and_coefficient_gradients():
    bounds = (33., 1145.)
    t = np.linspace(*bounds, 41)
    truth = np.array([2., 12., 1.8, 19., 17.])
    values = bernstein_basis(t, bounds, 4) @ truth
    for scale in (1, 1000):
        fitted = fit_bernstein(t, values*scale, bounds, degree=4, relative_error=True)
        np.testing.assert_allclose(fitted/scale, truth, rtol=1e-9)
    gradient = jax.grad(bernstein, argnums=1)(300., truth, bounds)
    np.testing.assert_allclose(gradient, bernstein_basis(300., bounds, 4), rtol=1e-12)
    np.testing.assert_allclose(jax.jit(bernstein)(t, truth, bounds), values, rtol=1e-12)


def test_carbon_relation_and_input_compatibility(library):
    manifest, database, donors = library
    for model in manifest['models']:
        k = donors[model['model_id']]['properties']['k']
        if k['kind'] != 'diffusivity_product':
            continue
        t = np.linspace(*k['temperature_range_K'], 43)
        alpha = np.interp(t, k['alpha']['temperature_K'], k['alpha']['values'])
        np.testing.assert_allclose(evaluate_curve(k, t), alpha*k['density']*evaluate_curve(k['cp'], t))
        bad = deepcopy(model)
        bad['property_definitions']['cp']['source_record']['condition'] = 'different processing state'
        with pytest.raises(ValueError, match='cp mismatch'):
            carbon_conductivity(bad, database, k['cp'])


def test_all_evaluable_properties_respect_bounds_and_are_positive(library):
    _, _, donors = library
    for donor in donors.values():
        lo, hi = donor['temperature_range_K']
        for prop in ('k', 'cp', 'rho'):
            curve = donor['properties'][prop]
            if curve['status'] == 'blocked':
                continue
            assert np.all(np.asarray(evaluate_curve(curve, np.linspace(lo, hi, 201))) > 0)
            assert np.isnan(evaluate_curve(curve, lo-1))
            assert np.isnan(evaluate_curve(curve, hi+1))


def test_enthalpy_reference_and_derivative_for_every_model(library):
    _, _, donors = library
    for donor in donors.values():
        cp, h = [donor['properties'][p] for p in ('cp', 'h')]
        assert float(evaluate_curve(h, h['reference_temperature_K'])) == pytest.approx(h['reference_enthalpy_J_kg'])
        lo, hi = donor['temperature_range_K']
        t = lo+.417*(hi-lo)  # Interior point, away from tabulation knots.
        derivative = jax.grad(lambda x: evaluate_curve(h, x))(t)
        np.testing.assert_allclose(derivative, evaluate_curve(cp, t), rtol=1e-10)


@pytest.mark.parametrize('model_id', ['jardin2020_m4', 'kurz2021_peek_plate', 'myers2000_ti64'])
def test_analytic_integral_matches_independent_quadrature(library, model_id):
    cp = library[2][model_id]['properties']['cp']
    lo, hi = cp['temperature_range_K']
    knots = [t for t in cp.get('temperature_K', []) if lo < t < hi]
    expected = quad(lambda t: float(evaluate_curve(cp, t)), lo, hi, points=knots, epsabs=1e-6)[0]
    assert float(integrate_heat_capacity(cp, hi, lo)) == pytest.approx(expected, rel=1e-10)
    assert float(integrate_heat_capacity(cp, lo, hi)) == pytest.approx(-expected, rel=1e-10)


def test_heat_capacity_screen_matches_source_interpolation(library):
    manifest, _, donors = library
    fitted = 0
    for model in manifest['models']:
        curve = donors[model['model_id']]['properties']['cp']
        if 'passes_representation_screen' not in curve:
            assert curve['status'] in ('source_rule_retained', 'source_constant_retained')
            continue
        fitted += 1
        source = model['property_definitions']['cp']['parameters']
        knots = np.array(source['temperature_K'])
        lo, hi = model['model_temperature_range_K']
        temperatures = np.unique(np.r_[np.linspace(lo, hi, 1001), knots[(knots >= lo) & (knots <= hi)]])
        if curve['kind'] == 'quartic':
            coefficients = np.array(curve['bernstein_coefficients'])
            predicted = bernstein_basis(temperatures, (lo, hi), 4) @ coefficients
            positive = np.all(coefficients > 0)
        else:
            predicted = shomate_basis(temperatures) @ curve['coefficients']
            positive = shomate_minimum(curve['coefficients'], (lo, hi)) > 0
        expected = errors(predicted, np.interp(temperatures, knots, source['values']))
        assert curve['n_check_evaluations'] == len(temperatures)
        assert curve['representation_errors'] == expected
        assert curve['representation_limits'] == {'relative_rmse_percent': 5., 'max_absolute_relative_error_percent': 15.}
        assert positive and expected['relative_rmse_percent'] <= 5 and expected['max_absolute_relative_error_percent'] <= 15
        assert curve['passes_representation_screen'] and curve['status'] == 'empirical_fit'
    assert fitted == 17


def test_ti64_quartic_heat_capacity_and_integral_are_smooth(library):
    manifest, _, donors = library
    cp = donors['myers2000_ti64']['properties']['cp']
    model = next(m for m in manifest['models'] if m['model_id'] == 'myers2000_ti64')
    source = model['property_definitions']['cp']['parameters']
    bounds = cp['temperature_range_K']
    training = np.linspace(*bounds, 201)
    cubic = fit_bernstein(training, np.interp(training, source['temperature_K'], source['values']),
                          bounds, degree=3, relative_error=True)
    knots = np.array(source['temperature_K'])
    check = np.unique(np.r_[np.linspace(*bounds, 1001), knots])
    cubic_errors = errors(bernstein_basis(check, bounds, 3) @ cubic,
                          np.interp(check, knots, source['values']))
    assert cubic_errors['relative_rmse_percent'] > 5
    assert cubic_errors['max_absolute_relative_error_percent'] > 15
    assert cp['representation_errors']['relative_rmse_percent'] == pytest.approx(2.1591874385)
    assert cp['representation_errors']['max_absolute_relative_error_percent'] == pytest.approx(9.0117708116)
    power = cp['kelvin_coefficients_ascending']
    np.testing.assert_allclose(evaluate_curve(cp, check), np.polynomial.polynomial.polyval(check, power), rtol=1e-12)
    power_derivative = np.polynomial.polynomial.polyder(power)
    for t in knots[1:-1]:
        assert float(jax.grad(lambda x: evaluate_curve(cp, x))(t)) == pytest.approx(np.polynomial.polynomial.polyval(t, power_derivative))
        assert float(jax.grad(lambda x: integrate_heat_capacity(cp, x, 298.15))(t)) == pytest.approx(float(evaluate_curve(cp, t)))
    expected = quad(lambda t: float(evaluate_curve(cp, t)), *bounds)[0]
    assert float(integrate_heat_capacity(cp, bounds[1], bounds[0])) == pytest.approx(expected, rel=1e-12)
