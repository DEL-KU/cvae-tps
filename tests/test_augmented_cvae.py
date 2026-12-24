"""Independent preprocessing, SI-space errors, and paired aggregation checks."""

import json

import jax
import numpy as np
import pytest

from cvae_tps.cvae.expanded import ROOT, prepare_expanded
from cvae_tps.cvae.cross_validation import make_training_functions
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE
from cvae_tps.cvae.reporting import summarize_errors
from cvae_tps.cvae.reporting import property_changes, beta_assessment
from cvae_tps.cvae.persistence import parameter_count


@pytest.fixture(scope='module')
def expanded_data():
    jax.config.update('jax_enable_x64', True)
    settings = json.loads((ROOT / 'configs/cvae_studies.json').read_text())
    expanded, prepared = prepare_expanded(settings)
    return settings, expanded, prepared


def test_preprocessing_uses_only_each_expanded_training_dataset(expanded_data):
    settings, expanded, prepared = expanded_data
    from workflows.cvae.build_augmented_folds import build_folds
    exports = build_folds()
    for number, (normalization, batches) in enumerate(prepared, 1):
        export = exports[number - 1]
        values = [np.concatenate([m['samples'][prop] for m in export['materials']])
                  for prop in ('k_W_mK', 'cp_J_kgK')]
        values.append(np.array([m['samples']['rho_kg_m3'] for m in export['materials']]))
        np.testing.assert_allclose(normalization.log_mean, [np.log10(v).mean() for v in values])
        np.testing.assert_allclose(normalization.log_scale, [np.log10(v).std() for v in values])
        assert not np.allclose(normalization.log_scale, settings['normalizations'][str(number)]['log_scale'])
        assert expanded['protocol']['folds'][number - 1]['validation'] == settings['protocol']['folds'][number - 1]['validation']
        assert len(batches['training']['density']) == [30, 31, 30, 30, 30][number - 1]
        # Expanded materials remain within the original global temperature envelope.
        original = settings['normalizations'][str(number)]
        assert len(batches['validation']['density']) == 5
        assert normalization.temperature_bounds == tuple(original['temperature_bounds_K'])


def test_rrms_matches_explicit_inverse_to_physical_units(expanded_data):
    _, _, prepared = expanded_data
    normalization, batches = prepared[3]
    batch = batches['validation']
    model = TrajectoryVAE(3, (32,))
    parameters = model.initialize(jax.random.key(42))
    prediction = model.forward(parameters, batch, batch['samples'][..., 0])
    actual, density = normalization.inverse_properties(prediction['properties'], prediction['density'])
    target, target_density = normalization.inverse_properties(batch['samples'][..., 1:], batch['density'])
    expected = np.column_stack((100 * np.sqrt(np.mean(((actual - target) / target) ** 2, axis=1)),
                                100 * np.abs((density - target_density) / target_density)))
    measured = make_training_functions(model)[-1](parameters, batch, normalization.log_scale, .001)
    np.testing.assert_allclose(measured['material_errors'], expected, rtol=1e-12, atol=1e-12)




def test_expanded_training_allows_unequal_repeats_but_validation_stays_balanced():
    rows = [dict(material_id=identity, seed=seed, fold=fold, step=250, errors=errors)
            for seed in (42, 43)
            for identity, fold, errors in [('A', 1, [1., 2., 3.]), ('A', 2, [3., 4., 5.]),
                                           ('B', 1, [8., 9., 10.])]]
    with pytest.raises(ValueError, match='repetition counts'):
        summarize_errors(rows, [42, 43])
    result = summarize_errors(rows, [42, 43], require_equal_repeats=False)
    np.testing.assert_allclose(result['mean'], [4., 5., 6.])
    assert result['per_material']['A']['evaluations'] == 4
    assert result['per_material']['B']['evaluations'] == 2


def test_property_review_detects_worst_case_tradeoff_despite_better_mean():
    reference = dict(mean=[10., 8., 5.], maximum=[30., 20., 15.])
    candidate = dict(mean=[9., 6., 4.], maximum=[31., 18., 14.])
    rows = property_changes(reference, candidate)
    assert rows[0]['mean_improvement_percent'] == 10.
    assert rows[0]['maximum_improvement_percent'] < 0
    assert not rows[0]['mean_and_maximum_not_worse']
    assert all(r['mean_and_maximum_not_worse'] for r in rows[1:])




@pytest.mark.parametrize('width', [16, 32, 64, 128])
def test_width_study_changes_only_hidden_width(width):
    settings = json.loads((ROOT / 'configs/cvae_expanded.json').read_text())
    config = settings['configurations'][f'dz3_h{width}_beta0.001']
    assert config == dict(latent_dim=3, hidden_sizes=[width], activation='silu', beta=.001)
    model = TrajectoryVAE(3, (width,))
    assert parameter_count(model.initialize(jax.random.key(42))) == 24 * width + 15


@pytest.mark.parametrize('depth', [1, 2, 3])
def test_depth_study_changes_only_hidden_layer_count(depth):
    settings = json.loads((ROOT / 'configs/cvae_expanded.json').read_text())
    original = json.loads((ROOT / 'configs/cvae_studies.json').read_text())
    configuration = 'dz3_h' + 'x'.join(['32'] * depth) + '_beta0.001'
    assert settings['configurations'][configuration] == dict(
        latent_dim=3, hidden_sizes=[32] * depth, activation='silu', beta=.001)
    assert settings['protocol'] == original['protocol']
    parameters = TrajectoryVAE(3, (32,) * depth).initialize(jax.random.key(42))
    assert parameter_count(parameters) == 783 + 3168 * (depth - 1)
    assert len(parameters['samples']) == depth
    assert len(parameters['thermal']) == len(parameters['density']) == depth + 1
    assert len(parameters['posterior']) == 1




def test_kl_study_holds_architecture_fixed():
    settings = json.loads((ROOT / 'configs/cvae_studies.json').read_text())
    study = settings['studies']['kl_width32']
    assert study['values'] == [0., .0001, .001, .01]
    for beta, key in zip(study['values'], study['configurations']):
        assert settings['configurations'][key] == dict(
            latent_dim=3, hidden_sizes=[32], activation='silu', beta=beta)


def test_beta_assessment_uses_paired_minima_without_smallest_architecture_rule():
    values = [0., .0001, .001, .01]
    losses = [.101, .1, .102, .2]
    summaries = {str(beta): {'best': {'validation': {
        'losses': {'reconstruction': loss},
        'variability': {'fold_seed': [[1, 42], [2, 42]],
                        'values': {'reconstruction': [loss - .01, loss + .01]}}
    }}} for beta, loss in zip(values, losses)}
    assessment = beta_assessment(values, summaries, .001)
    assert assessment['reconstruction_minimizer'] == .0001
    assert assessment['lowest_loss_regularized_beta'] == .0001
    assert assessment['reference_loss_above_minimum_percent'] == pytest.approx(2.)
    paired = assessment['paired_vs_reference'][1]
    assert paired['mean_paired_reconstruction_reduction'] == pytest.approx(.002)
    assert paired['improved_runs'] == 2
    assert 'selected' not in assessment  # KL preference also requires property/latent review.
    summaries['0.0001']['best']['validation']['variability']['fold_seed'].reverse()
    with pytest.raises(ValueError, match='pairing'):
        beta_assessment(values, summaries, .001)
