"""Fold isolation, matched updates, and checkpoint selection for the KL study."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest

from cvae_tps.cvae.reporting import checkpoint_step_distribution, summarize_errors
from cvae_tps.cvae.cross_validation import choose_checkpoint, host_metrics, make_training_functions, material_folds
from cvae_tps.cvae.training import evaluate, train
from cvae_tps.cvae.trajectory_data import MaterialTrajectory, TrajectoryNormalization, prepare_batch
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE


def test_material_folds_cover_each_identity_once():
    catalog = {str(index): SimpleNamespace(provenance={'definition': {'material_state_id': f'g{index // 2}'}})
               for index in range(14)}
    folds = material_folds(catalog, 5, seed=42)
    validation = [key for fold in folds for key in fold['validation']]
    assert sorted(validation) == sorted(catalog)
    for fold in folds:
        groups = lambda keys: {catalog[key].provenance['definition']['material_state_id'] for key in keys}
        assert groups(fold['training']).isdisjoint(groups(fold['validation']))
    assert folds == material_folds(catalog, 5, seed=42)


def test_compiled_blocks_match_existing_adam_and_physical_error_metrics():
    trajectories = [MaterialTrajectory(str(index), np.linspace(300., 500., 5),
                                        np.column_stack((np.linspace(1., 2., 5) * (index + 1),
                                                         np.linspace(800., 1000., 5))),
                                        1000. * (index + 1), (300., 500.), np.ones((5, 2), bool))
                    for index in range(2)]
    normalization = TrajectoryNormalization.fit(trajectories)
    batch = prepare_batch(trajectories, normalization)
    model = TrajectoryVAE(hidden_sizes=(8, 8))
    expected, _ = train(model, batch, beta=.001, steps=10, seed=42, log_every=10)
    initialize, parameters, advance, measure = make_training_functions(model, block_size=5)
    initialization_key, sampling_key = jax.random.split(jax.random.key(42))
    state = initialize(model.initialize(initialization_key))
    state = advance(0, state, batch, .001, sampling_key)
    state = advance(5, state, batch, .001, sampling_key)
    actual = parameters(state)
    for expected_array, actual_array in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        np.testing.assert_allclose(actual_array, expected_array, rtol=1e-10, atol=1e-12)
    metrics = host_metrics(measure(actual, batch, normalization.log_scale, .001))
    reference = evaluate(model, actual, batch, normalization, .001)
    np.testing.assert_allclose(metrics['material_errors'], reference['per_material_relative_rms_percent'], rtol=1e-10)
    assert np.isclose(sum(metrics['coordinate_kl']), metrics['losses']['kl'])
    prediction = model.forward(actual, batch, batch['samples'][..., 0])
    mean = np.asarray(prediction['mean'])
    logvar = np.asarray(prediction['log_variance'])
    np.testing.assert_allclose(metrics['posterior_mean_variance'], np.var(mean, axis=0))
    np.testing.assert_allclose(metrics['posterior_variance'], np.exp(logvar).mean(axis=0))
    np.testing.assert_allclose(metrics['coordinate_kl'], .5 * np.mean(mean**2 + np.exp(logvar) - logvar - 1., axis=0))
    np.testing.assert_allclose(metrics['mean_material_error'], np.mean(metrics['material_errors'], axis=0))
    np.testing.assert_allclose(metrics['max_material_error'], np.max(metrics['material_errors'], axis=0))


def test_best_checkpoint_uses_reconstruction_and_earliest_trained_tie():
    history = [dict(step=step, validation={'losses': {'reconstruction': reconstruction, 'total': total}})
               for step, reconstruction, total in [(0, 0., 0.), (250, .2, .3), (500, .1, 5.), (750, .1, .2), (1000, .3, .3)]]
    assert choose_checkpoint(history)['step'] == 500


def test_checkpoint_step_distribution_keeps_pairing_and_budget_boundary():
    runs = [dict(fold=fold, seed=seed, best={'step': step})
            for fold, seed, step in [(2, 43, 10000), (1, 43, 500), (2, 42, 10000), (1, 42, 250)]]
    result = checkpoint_step_distribution(runs, budget=10000)
    assert [row['step'] for row in result['fold_seed_steps']] == [250, 500, 10000, 10000]
    assert result['histogram'] == {'250': 1, '500': 1, '10000': 2}
    assert result['mean'] == 5187.5
    assert result['q1'] == 437.5
    assert result['median'] == 5250
    assert result['q3'] == 10000
    assert result['minimum'] == 250 and result['maximum'] == 10000
    assert result['at_budget'] == result['at_or_after_three_quarter_budget'] == 2


def test_summary_uses_arithmetic_material_means_and_global_maxima():
    rows = [dict(material_id=identity, seed=seed, fold=fold, step=250, errors=errors)
            for identity, seed, fold, errors in [
                ('A', 42, 1, [3., 4., 5.]), ('B', 42, 2, [7., 8., 9.]),
                ('A', 43, 1, [5., 6., 7.]), ('B', 43, 2, [9., 10., 11.])]]
    result = summarize_errors(rows, [42, 43])
    np.testing.assert_allclose(result['mean'], [6., 7., 8.])
    np.testing.assert_allclose(result['maximum'], [9., 10., 11.])
    np.testing.assert_allclose(result['max_material_mean'], [8., 9., 10.])
    np.testing.assert_allclose(result['seed_std'], np.sqrt(2.))
    assert result['worst'][0]['material_id'] == 'B'
    assert result['worst'][0]['seed'] == 43
    with pytest.raises(ValueError, match='repetition counts'):
        summarize_errors(rows[:-1], [42, 43])
