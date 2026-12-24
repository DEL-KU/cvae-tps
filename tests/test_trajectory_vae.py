"""Forward-pass contracts only; no VAE training or model-quality claims."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.cvae.persistence import matches_normalization, normalization_record
from cvae_tps.cvae.trajectory_data import (
    MaterialTrajectory, TrajectoryNormalization, prepare_batch,
    sample_catalog_material, sample_property_curves,
)
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE, reparameterize
from cvae_tps.material_models.transfer import make_family_trajectory
from cvae_tps.material_models.catalog import load_catalog


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def trajectories():
    catalog = load_catalog(database_path=ROOT / 'data/properties_thermal_nonablative.json')
    return [sample_catalog_material(identity, material, np.linspace(*material.bounds, 5 + index % 3))
            for index, (identity, material) in enumerate(catalog.items())]


def test_database_forward_pass_and_configurable_architecture(trajectories):
    normalization = TrajectoryNormalization.fit(trajectories[:15])
    batch = prepare_batch(trajectories, normalization)
    temperature = jnp.mean(batch['bounds'], axis=1, keepdims=True)
    for model in (TrajectoryVAE(), TrajectoryVAE(latent_dim=5, hidden_sizes=(12, 8), activation=jnp.tanh)):
        parameters = model.initialize(jax.random.key(0))
        assert tuple(layer['bias'].size for layer in parameters['samples']) == model.hidden_sizes
        result = model.forward(parameters, batch, temperature)
        assert result['mean'].shape == result['log_variance'].shape == (len(trajectories), model.latent_dim)
        assert result['properties'].shape == (len(trajectories), 1, 2)
        assert result['density'].shape == (len(trajectories),)
        np.testing.assert_array_equal(result['latent'], result['mean'])
        properties, density = normalization.inverse_properties(result['properties'], result['density'])
        assert np.isfinite(properties).all() and np.all(properties > 0)
        assert np.isfinite(density).all() and np.all(density > 0)


def test_recorded_log_statistics_allow_only_one_float64_step(trajectories):
    normalization = TrajectoryNormalization.fit(trajectories[:3])
    record = normalization_record(normalization)
    assert matches_normalization(normalization, record)
    for field in ('log_mean', 'log_scale'):
        adjacent = np.nextafter(record[field], np.inf)
        assert matches_normalization(normalization, {**record, field: adjacent.tolist()})
        changed = np.nextafter(adjacent, np.inf)
        assert not matches_normalization(normalization, {**record, field: changed.tolist()})
    assert not matches_normalization(normalization, {**record, 'property_order': ['cp', 'k', 'rho']})
    record['temperature_bounds_K'][0] = np.nextafter(record['temperature_bounds_K'][0], np.inf)
    assert not matches_normalization(normalization, record)


def test_normalization_training_only_and_round_trip(trajectories):
    training = trajectories[:3]
    normalization = TrajectoryNormalization.fit(training)
    for column in range(2):
        logs = np.log10(np.concatenate([trajectory.properties[:, column] for trajectory in training]))
        assert normalization.log_mean[column] == pytest.approx(logs.mean())
        assert normalization.log_scale[column] == pytest.approx(logs.std())
    assert normalization.log_mean[2] == pytest.approx(np.log10([t.density for t in training]).mean())
    lo, hi = normalization.temperature_bounds
    np.testing.assert_allclose(normalization.normalize_temperature([lo, hi]), [0, 1])
    original_mean = normalization.log_mean.copy()
    batch = prepare_batch(trajectories, normalization)  # Held-out transforms never refit.
    np.testing.assert_array_equal(normalization.log_mean, original_mean)
    properties, density = normalization.inverse_properties(batch['samples'][..., 1:], batch['density'])
    for index, trajectory in enumerate(trajectories):
        np.testing.assert_allclose(properties[index, :len(trajectory.temperature)], trajectory.properties, rtol=2e-5)
        np.testing.assert_allclose(density[index], trajectory.density, rtol=2e-5)
    constant = MaterialTrajectory('constant', np.linspace(300., 500., 19),
                                  np.tile([.7, 900.], (19, 1)), 1500., (300., 500.),
                                  np.ones((19, 2), dtype=bool))
    np.testing.assert_array_equal(TrajectoryNormalization.fit([constant]).log_scale, np.ones(3))


def test_masked_samples_and_order_do_not_change_material_latent():
    trajectory = MaterialTrajectory('sparse', [300., 400., 500., np.nan],
                                    [[1., np.nan], [np.nan, 800.], [2., 1000.], [np.nan, np.nan]],
                                    1500., (300., 500.),
                                    [[True, False], [False, True], [True, True], [False, False]])
    normalization = TrajectoryNormalization.fit([trajectory])
    assert normalization.log_scale[2] == 1.
    batch = prepare_batch([trajectory], normalization)
    assert np.isfinite(batch['samples']).all()
    model = TrajectoryVAE()
    parameters = model.initialize(jax.random.key(1))
    expected = model.encode(parameters, batch['samples'], batch['density'], batch['valid_mask'])
    # Poison both missing individual properties and full padding rows.
    samples = batch['samples'].at[..., 1:].set(jnp.where(batch['valid_mask'], batch['samples'][..., 1:], jnp.nan))
    samples = samples.at[:, 3, :].set(jnp.nan)
    samples = jnp.concatenate((samples, jnp.full((1, 2, 3), jnp.nan)), axis=1)
    mask = jnp.concatenate((batch['valid_mask'], jnp.zeros((1, 2, 2), dtype=bool)), axis=1)
    actual = model.encode(parameters, samples[:, ::-1], batch['density'], mask[:, ::-1])
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6)


def test_one_latent_and_density_for_every_query_temperature(trajectories):
    normalization = TrajectoryNormalization.fit(trajectories[:2])
    batch = prepare_batch(trajectories[:2], normalization)
    model = TrajectoryVAE()
    parameters = model.initialize(jax.random.key(2))
    temperature = jnp.stack((batch['bounds'][:, 0], batch['bounds'].mean(axis=1), batch['bounds'][:, 1]), axis=1)
    key = jax.random.key(3)
    result = model.forward(parameters, batch, temperature, key)
    single = model.forward(parameters, batch, temperature[:, 1:2], key)
    np.testing.assert_array_equal(result['latent'], single['latent'])
    np.testing.assert_array_equal(result['density'], single['density'])
    np.testing.assert_allclose(result['properties'][:, 1:2], single['properties'], atol=1e-6)
    other = model.forward(parameters, batch, temperature, jax.random.key(4))
    assert not np.allclose(result['latent'], other['latent'])
    # rho's derivative with respect to every query temperature is exactly zero.
    derivative = jax.jacrev(lambda t: model.decode(parameters, result['latent'], t, batch['bounds'])[1])(temperature)
    np.testing.assert_array_equal(derivative, 0.)


def test_reparameterization_and_differentiable_forward(trajectories):
    mean = jnp.ones((2, 3))
    log_variance = jnp.full((2, 3), jnp.log(4.))
    key = jax.random.key(5)
    expected = mean + 2. * jax.random.normal(key, mean.shape, dtype=mean.dtype)
    np.testing.assert_allclose(reparameterize(key, mean, log_variance), expected)
    normalization = TrajectoryNormalization.fit(trajectories[:2])
    batch = prepare_batch(trajectories[:2], normalization)
    model = TrajectoryVAE(hidden_sizes=(8, 8))
    parameters = model.initialize(jax.random.key(6))
    temperature = batch['bounds'].mean(axis=1, keepdims=True)

    def scalar_output(parameters, temperature):
        result = model.forward(parameters, batch, temperature, key)
        return result['properties'].sum() + result['density'].sum()

    gradients = jax.grad(scalar_output, argnums=(0, 1))(parameters, temperature)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradients))
    assert np.any(np.asarray(gradients[1]) != 0)


def test_decoder_and_adapters_forbid_extrapolation(trajectories):
    normalization = TrajectoryNormalization.fit(trajectories[:2])
    batch = prepare_batch(trajectories[:2], normalization)
    model = TrajectoryVAE(hidden_sizes=(8, 8))
    parameters = model.initialize(jax.random.key(7))
    lo, hi = batch['bounds'][:, 0], batch['bounds'][:, 1]
    temperature = jnp.stack((lo - .01, lo, hi, hi + .01, jnp.full_like(lo, jnp.nan)), axis=1)
    result = jax.jit(model.forward)(parameters, batch, temperature)
    np.testing.assert_array_equal(result['valid_mask'], [[False, True, True, False, False]] * 2)
    assert np.isnan(np.asarray(result['properties'])[:, [0, 3, 4]]).all()
    assert np.isfinite(np.asarray(result['properties'])[:, [1, 2]]).all()
    material = next(iter(load_catalog().values()))
    with pytest.raises(ValueError, match='no extrapolation'):
        sample_catalog_material('outside', material, [material.bounds[0] - 1])


def test_existing_augmentation_curves_feed_forward_pass():
    library = json.loads((ROOT / 'artifacts/materials/donor_library.json').read_text(encoding='utf-8'))
    donor = library['donors'][0]
    lower, upper = donor['temperature_range_K']
    midpoint = (lower + upper) / 2
    properties = donor['properties']
    # Exercise the production augmentation interface without fitting new curves.
    conductivity = make_family_trajectory([properties['k']], [1.], (lower, upper), midpoint, .5)
    trajectory = sample_property_curves('augmented', conductivity, properties['cp'],
                                        properties['rho']['value'], np.linspace(lower, upper, 7))
    normalization = TrajectoryNormalization.fit([trajectory])
    batch = prepare_batch([trajectory], normalization)
    model = TrajectoryVAE(hidden_sizes=(8, 8))
    result = model.forward(model.initialize(jax.random.key(8)), batch, batch['samples'][..., 0])
    assert np.isfinite(result['properties']).all()
    with pytest.raises(ValueError, match='No extrapolation'):
        sample_property_curves('outside', conductivity, properties['cp'], trajectory.density, [lower - 1])


def test_invalid_trajectory_and_dimensions_are_rejected():
    with pytest.raises(ValueError, match='at least one valid'):
        MaterialTrajectory('empty', [300.], [[np.nan, np.nan]], 1., (300., 500.), [[False, False]])
    with pytest.raises(ValueError, match='positive and finite'):
        MaterialTrajectory('negative', [300.], [[-1., 800.]], 1., (300., 500.), [[True, True]])
    with pytest.raises(ValueError, match='supported interval'):
        MaterialTrajectory('outside', [600.], [[1., 800.]], 1., (300., 500.), [[True, True]])
    with pytest.raises(ValueError, match='positive integers'):
        TrajectoryVAE(latent_dim=0)
