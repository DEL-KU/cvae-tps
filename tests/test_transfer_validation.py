"""Five-family grouping, trajectory distances, leakage isolation and enthalpy."""

from copy import deepcopy
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from cvae_tps.material_models.manifest import load_manifest
from cvae_tps.material_models.equations import quadratic_basis
from cvae_tps.material_models.table_curves import evaluate_curve
from cvae_tps.material_models.transfer import (make_family_trajectory, trajectory_distance_weights,
                                         smooth_trajectory_weights, transfer_quadratics)
from cvae_tps.material_models.transfer_validation import predict_target, validate_transfers

jax.config.update('jax_enable_x64', True)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def inputs():
    manifest = load_manifest()
    library = json.loads((ROOT/'artifacts/materials/donor_library.json').read_text(encoding='utf-8'))
    return manifest, library


@pytest.fixture(scope='module')
def batches(inputs):
    return {prop: validate_transfers(*inputs, prop) for prop in ('k', 'cp')}


def test_distance_uses_shape_and_gives_properties_equal_weight():
    target = [np.array([1., 2., 4.]), np.array([10.])]
    donors = [np.array([[1., 2., 4.], [1., 1., 1.]]), np.array([[10.], [10.]])]
    distance, weights = trajectory_distance_weights(target, donors)
    # Both donors match the reference; only the full trajectory distinguishes them.
    _, reference = trajectory_distance_weights([t[:1] for t in target], [d[:, :1] for d in donors])
    np.testing.assert_allclose(reference, [.5, .5])
    assert weights[0] > .999 and distance[0] == 0
    assert distance[1] == pytest.approx(np.sqrt(np.mean(np.log([1., .5, .25])**2)/2))
    # Repeating one property's samples does not increase that property's weight.
    repeated = trajectory_distance_weights([np.tile(target[0], 4), target[1]],
                                           [np.tile(donors[0], (1, 4)), donors[1]])
    np.testing.assert_allclose(repeated[0], distance)
    scaled = trajectory_distance_weights([target[0]*1000, target[1]*.01],
                                         [donors[0]*1000, donors[1]*.01])
    np.testing.assert_allclose(scaled[0], distance, atol=1e-14)
    gradient = jax.jacrev(lambda x: smooth_trajectory_weights([x, target[1]], donors))(target[0])
    assert np.isfinite(gradient).all()
    with pytest.raises(ValueError, match='same donor set'):
        trajectory_distance_weights(target, [donors[0], donors[1][:1]])
    with pytest.raises(ValueError, match='positive'):
        trajectory_distance_weights([np.array([0.])], [np.array([[1.]])])


def test_anchor_normalization_selects_relative_shape_and_is_scale_invariant():
    from cvae_tps.material_models.transfer import normalize_trajectory_samples

    target = np.array([.1, .2, .3])
    donors = np.array([[.2, .4, .6], [.1, .12, .15]])
    t, d = normalize_trajectory_samples(target, donors, .1, [.2, .1])
    np.testing.assert_allclose(t, [1, 2, 3])
    np.testing.assert_allclose(d[0], t)
    distances, weights = trajectory_distance_weights([t], [d])
    assert distances[0] == pytest.approx(0, abs=1e-15)
    assert weights[0] > .999
    # Independent vertical rescaling of each donor and the target cancels exactly.
    t2, d2 = normalize_trajectory_samples(target*7, donors*np.array([3, 20])[:, None],
                                          .1*7, np.array([.2, .1])*[3, 20])
    np.testing.assert_allclose(t2, t)
    np.testing.assert_allclose(d2, d)
    def weighted(x):
        target_shape, donor_shapes = normalize_trajectory_samples(x, donors, x[0], [.2, .1])
        return smooth_trajectory_weights([target_shape], [donor_shapes], bandwidth=1.)
    assert np.isfinite(jax.jacrev(weighted)(target)).all()


def test_same_family_pools_anchors_and_supported_bounds(inputs, batches):
    sources = {m['model_id']: m for m in inputs[0]['models']}
    assert set(m['family_id'] for m in sources.values()) == {'F1', 'F2', 'F3', 'F4', 'F5'}
    for prop, results in batches.items():
        assert len(results) == 25
        evaluated = [r for r in results if r['status'] == 'evaluated']
        assert len(evaluated) == (17 if prop == 'k' else 21)
        for r in results:
            expected = [key for key, source in sources.items()
                        if source['family_id'] == r['family_id'] and key != r['model_id']]
            assert r['donor_ids'] == expected
            assert r['bandwidth_h'] == .1
            if r['status'] != 'evaluated':
                assert r['reason'] and 'trajectory' not in r
                continue
            assert not set(r['observed_indices']) & set(r['hidden_indices'])
            assert r['anchor_index'] in r['observed_indices']
            curve = r['trajectory']
            assert float(evaluate_curve(curve, r['anchor_temperature_K'])) == pytest.approx(r['anchor_value'])
            lo, hi = r['temperature_range_K']
            assert np.isnan(evaluate_curve(curve, lo-1))
            assert np.isnan(evaluate_curve(curve, hi+1))
            assert np.all(np.asarray(evaluate_curve(curve, np.linspace(lo, hi, 101))) > 0)
            assert sum(r['weights']) == pytest.approx(1)
            assert len(r['predictions']) == r['n_held_out']
            assert 'rho' not in r['shape_properties']
            for prop_name, sample in r['shape_samples'].items():
                raw = r['comparison_samples'][prop_name]
                np.testing.assert_allclose(sample['target_values'], np.array(raw['target_values'])/sample['target_anchor'])
                np.testing.assert_allclose(sample['donor_values'], np.array(raw['donor_values'])/np.array(sample['donor_anchors'])[:, None])


def test_normalized_predictions_cannot_read_hidden_values(inputs, batches):
    sources = {m['model_id']: m for m in inputs[0]['models']}
    donors = {d['model_id']: d for d in inputs[1]['donors']}
    for prop, results in batches.items():
        for r in results:
            if r['status'] != 'evaluated':
                continue
            changed_sources, changed_donors = deepcopy(sources), deepcopy(donors)
            target = r['model_id']
            definition = changed_sources[target]['property_definitions'][prop]
            for part in ('source_record', 'parameters'):
                definition[part]['values'] = [v if i in r['observed_indices'] else v*1000
                                               for i, v in enumerate(definition[part]['values'])]
            changed_donors[target]['properties'][prop] = {'status': 'blocked'}
            if prop == 'cp' and 'k' in r['omitted_features']:
                changed_sources[target]['property_definitions']['k']['parameters'] = {}
            changed = predict_target(target, changed_sources, changed_donors, prop)
            for name in ('shape_samples', 'weights', 'trajectory'):
                assert changed[name] == r[name]


def test_transferred_cp_integrates_to_consistent_enthalpy(batches):
    from scipy.integrate import quad

    for r in batches['cp']:
        if r['status'] != 'evaluated':
            continue
        cp, h = r['trajectory'], r['enthalpy']
        anchor = r['anchor_temperature_K']
        lo, hi = r['temperature_range_K']
        t = lo+.431*(hi-lo)
        assert cp['unit'] == 'J/(kg K)'
        assert float(evaluate_curve(h, anchor)) == pytest.approx(0, abs=1e-9)
        assert float(jax.grad(lambda x: evaluate_curve(h, x))(t)) == pytest.approx(float(evaluate_curve(cp, t)))
        knots = sorted({k for c in cp['donor_curves'] for k in c.get('temperature_K', [])
                        if min(anchor, t) < k < max(anchor, t)})
        integral = quad(lambda x: float(evaluate_curve(cp, x)), anchor, t, points=knots)[0]
        assert float(evaluate_curve(h, t)) == pytest.approx(integral)
        assert np.isnan(evaluate_curve(h, hi+1))


def test_normalized_mixture_preserves_donor_equations_and_derivatives():
    curves = [dict(kind='polynomial', coefficients=[.1, .0002], status='source_rule_retained', temperature_range_K=[300, 900]),
              dict(kind='piecewise_linear', temperature_K=[250, 500, 1000], values=[.2, .3, .8],
                   status='source_rule_retained', temperature_range_K=[250, 1000])]
    bounds, anchor, value, weights = (300, 900), 400., .15, [.4, .6]
    curve = make_family_trajectory(curves, weights, bounds, anchor, value)
    t = np.linspace(*bounds, 51)
    expected = sum(value*w*evaluate_curve(d, t)/evaluate_curve(d, anchor) for w, d in zip(weights, curves))
    np.testing.assert_allclose(evaluate_curve(curve, t), expected)
    derivative = jax.grad(lambda x: evaluate_curve(curve, x))(600.)
    numerical = (evaluate_curve(curve, 600.001)-evaluate_curve(curve, 599.999))/.002
    assert float(derivative) == pytest.approx(float(numerical), rel=1e-8)


def test_uniform_fallback_when_only_anchor_shape_is_available(inputs):
    manifest, library = deepcopy(inputs)
    sources = {m['model_id']: m for m in manifest['models']}
    donors = {d['model_id']: d for d in library['donors']}
    target = 'ohlhorst1997_larc7a'  # Its k depends on cp and is excluded.
    definition = sources[target]['property_definitions']['cp']
    for part, temperature_key in [('source_record', 'temperature_C'), ('parameters', 'temperature_K')]:
        definition[part][temperature_key] = definition[part][temperature_key][:2]
        definition[part]['values'] = definition[part]['values'][:2]
    result = predict_target(target, sources, donors, 'cp')
    assert result['status'] == 'evaluated'
    assert result['n_target_values_used'] == 1
    assert not result['shape_informative']
    assert 'k' in result['omitted_features']
    np.testing.assert_allclose(result['weights'], 1/len(result['donor_ids']))
    np.testing.assert_allclose(result['distances'], 0)


def test_lse_remains_stable_and_has_correct_gradients():
    target = np.array([1., 1.2, 1.5])
    donors = [np.array([target, [1., 1.3, 1.7]])]
    def weights(x):
        return smooth_trajectory_weights([x], donors)
    jacobian = jax.jacrev(weights)(target)
    for i in range(len(target)):
        step = np.eye(3)[i]*target[i]*1e-5
        numerical = (weights(target+step)-weights(target-step))/(2*step[i])
        np.testing.assert_allclose(jacobian[:, i], numerical, rtol=1e-6, atol=1e-9)
    # Direct exponentials underflow, but normalized LSE weights remain finite.
    extreme = [np.array([[1., 1e10, 1e11], [1., 1e11, 1e12]])]
    w = jax.jit(smooth_trajectory_weights)([target], extreme)
    assert np.isfinite(w).all() and float(w.sum()) == pytest.approx(1)


def donor(bounds, coefficients):
    return dict(kind='quadratic', temperature_range_K=bounds,
                bernstein_coefficients=coefficients, passes_representation_screen=True)


def test_rebasing_matches_direct_curve_average_and_preserves_anchor():
    curves = [donor((200, 1600), [.04, .1, .3]), donor((250, 1500), [.05, .15, .4])]
    bounds, anchor_t, anchor_k = (300, 1400), 350, .06
    weights = [.7, .3]
    coefficients = transfer_quadratics(curves, weights, bounds, anchor_t, anchor_k)
    t = np.linspace(*bounds, 51)
    expected = np.zeros(len(t))
    for curve, weight in zip(curves, weights):
        original = quadratic_basis(t, curve['temperature_range_K']) @ curve['bernstein_coefficients']
        anchor = quadratic_basis(anchor_t, curve['temperature_range_K']) @ curve['bernstein_coefficients']
        expected += anchor_k*weight*original/anchor
    np.testing.assert_allclose(quadratic_basis(t, bounds) @ coefficients, expected, rtol=1e-12)
    assert quadratic_basis(anchor_t, bounds) @ coefficients == pytest.approx(anchor_k)
    assert np.all(coefficients > 0)


def test_transfer_rejects_extrapolation_and_unlike_forms():
    curve = donor((300, 1000), [.1, .2, .3])
    with pytest.raises(ValueError, match='inside every donor'):
        transfer_quadratics([curve], [1], (250, 1000), 300, .1)
    curve['kind'] = 'quartic'
    with pytest.raises(ValueError, match='screened quadratic'):
        transfer_quadratics([curve], [1], (300, 1000), 300, .1)
