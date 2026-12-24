"""Hand-checked losses, identity isolation, and training/evaluation semantics."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.cvae.dataset import split_catalog
from cvae_tps.cvae.training import evaluate, loss_terms, train, validate_training_batch
from cvae_tps.cvae.trajectory_data import MaterialTrajectory, TrajectoryNormalization, prepare_batch
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE


def hand_example():
    mask = jnp.array([[[1, 1], [1, 1], [0, 0]], [[1, 1], [0, 0], [0, 0]]], dtype=bool)
    samples = jnp.zeros((2, 3, 3))
    batch = dict(samples=samples, valid_mask=mask, density=jnp.zeros(2))
    prediction = dict(properties=jnp.array([[[1., 2.], [3., 4.], [jnp.nan, jnp.nan]],
                                            [[2., 1.], [jnp.nan, jnp.nan], [jnp.nan, jnp.nan]]]),
                      density=jnp.array([3., 1.]), mean=jnp.array([[1., 0., 0.], [0., 2., 0.]]),
                      log_variance=jnp.array([[0., jnp.log(4.), 0.], [0., 0., 0.]]))
    return batch, prediction


def test_loss_matches_hand_computation():
    batch, prediction = hand_example()
    actual = loss_terms(batch, prediction, beta=.01)
    # Material 1: [(1+9)/2 + (4+16)/2 + 9]/3 = 8.
    # Material 2: [4 + 1 + 1]/3 = 2. Average reconstruction = 5.
    # KL = 0.5 * [(4-log(4)) + 4]/2 = 2-log(4)/4.
    expected_kl = 2. - np.log(4.) / 4.
    assert float(actual['reconstruction']) == pytest.approx(5.)
    assert float(actual['kl']) == pytest.approx(expected_kl)
    assert float(actual['total']) == pytest.approx(5. + .01 * expected_kl)
    assert float(loss_terms(batch, prediction, beta=0.)['total']) == pytest.approx(5.)


def test_masked_nan_gradients_and_unequal_property_grids():
    batch, prediction = hand_example()
    gradient = jax.grad(lambda values: loss_terms(batch, {**prediction, 'properties': values}, .01)['total'])(prediction['properties'])
    assert np.isfinite(gradient).all()
    np.testing.assert_array_equal(np.asarray(gradient)[~np.asarray(batch['valid_mask'])], 0.)
    # Remove only the second cp observation: first material's cp mean is now 4.
    mask = batch['valid_mask'].at[0, 1, 1].set(False)
    changed = loss_terms({**batch, 'valid_mask': mask}, prediction, .01)
    assert float(changed['reconstruction']) == pytest.approx((6. + 2.) / 2.)
    # Repeating observations must not increase their weight relative to density.
    repeated = {**batch, 'samples': jnp.repeat(batch['samples'], 2, axis=1),
                'valid_mask': jnp.repeat(batch['valid_mask'], 2, axis=1)}
    reconstructed = {**prediction, 'properties': jnp.repeat(prediction['properties'], 2, axis=1)}
    assert float(loss_terms(repeated, reconstructed, .01)['total']) == pytest.approx(float(loss_terms(batch, prediction, .01)['total']))


def test_grouped_split_keeps_related_records_together():
    catalog = {name: SimpleNamespace(provenance={'definition': {'material_state_id': identity}})
               for name, identity in [('a', 'A'), ('a_variant', 'A'), ('b', 'B'), ('c', 'C'), ('d', 'D')]}
    training, validation = split_catalog(catalog, validation_fraction=.4, seed=42)
    groups = lambda subset: {m.provenance['definition']['material_state_id'] for m in subset.values()}
    assert groups(training).isdisjoint(groups(validation))
    assert set(training) | set(validation) == set(catalog)
    assert ('a' in training) == ('a_variant' in training)
    assert split_catalog(catalog, validation_fraction=.4, seed=42) == (training, validation)


def test_evaluation_uses_means_and_physical_material_balanced_rrms():
    batch, prediction = hand_example()
    normalization = TrajectoryNormalization((300., 500.), np.zeros(3), np.ones(3))
    ratios = jnp.array([[[1.1, 1.2], [.9, .8], [jnp.nan, jnp.nan]],
                        [[1.3, 1.4], [jnp.nan, jnp.nan], [jnp.nan, jnp.nan]]])
    prediction = {**prediction, 'properties': jnp.log10(ratios), 'density': jnp.log10(jnp.array([1.1, .75]))}

    class FixedModel:
        def forward(self, parameters, batch, temperature, key=None):
            assert key is None
            return prediction

    result = evaluate(FixedModel(), {}, batch, normalization, .01)
    expected = 100. * np.sqrt([(.01 + .09) / 2, (.04 + .16) / 2, (.01 + .0625) / 2])
    np.testing.assert_allclose(list(result['relative_rms_percent'].values()), expected, rtol=1e-6)


def test_training_only_preprocessing_and_small_optimizer_smoke():
    trajectory = MaterialTrajectory('training', np.linspace(300., 500., 5),
                                    np.column_stack((np.linspace(1., 2., 5), np.linspace(800., 1000., 5))),
                                    1500., (300., 500.), np.ones((5, 2), bool))
    held_out = MaterialTrajectory('held_out', [600., 800.], [[1e8, 1e9], [2e8, 2e9]],
                                 1e10, (600., 800.), np.ones((2, 2), bool))
    normalization = TrajectoryNormalization.fit([trajectory])
    original = normalization.log_mean.copy()
    batch = prepare_batch([trajectory], normalization)
    validation_batch = prepare_batch([held_out], normalization)
    np.testing.assert_array_equal(normalization.log_mean, original)
    assert normalization.temperature_bounds == (300., 500.)
    assert np.all(np.asarray(validation_batch['samples'][..., 0]) > 1.)
    model = TrajectoryVAE(hidden_sizes=(8, 8))
    parameters, history = train(model, batch, beta=0., steps=40, seed=3, log_every=40)
    assert history[-1]['training']['reconstruction'] < history[0]['training']['reconstruction']
    assert 'sampled_training' in history[-1]
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(parameters))
    missing_cp = {**batch, 'valid_mask': batch['valid_mask'].at[..., 1].set(False)}
    with pytest.raises(ValueError, match='valid k and cp'):
        validate_training_batch(missing_cp)
