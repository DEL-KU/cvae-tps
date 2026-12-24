"""Grouped folds and reusable CVAE training/evaluation functions."""

import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
import numpy as np

from .training import loss_terms


def material_folds(catalog, fold_count=5, seed=42):
    """Shuffle identities once; all records of an identity share a fold."""
    identity = {key: material.provenance['definition']['material_state_id']
                for key, material in catalog.items()}
    groups = sorted(set(identity.values()))
    if not 2 <= fold_count <= len(groups):
        raise ValueError('Need between two and the number of identities folds')
    shuffled = np.random.default_rng(seed).permutation(groups)
    folds = []
    for held_out in np.array_split(shuffled, fold_count):
        validation_groups = set(held_out)
        folds.append(dict(training=sorted(key for key in catalog if identity[key] not in validation_groups),
                          validation=sorted(key for key in catalog if identity[key] in validation_groups)))
    return folds


def make_training_functions(model, learning_rate=.001, block_size=250):
    """Reuse compiled Adam updates across folds, seeds, and beta values.

    A block performs the same sequential updates and fold-in random draws as
    training.train. Only Python dispatch is removed; the optimization is unchanged.
    """
    initialize_optimizer, update_optimizer, get_parameters = optimizers.adam(learning_rate)

    def objective(parameters, batch, beta, key):
        prediction = model.forward(parameters, batch, batch['samples'][..., 0], key)
        return loss_terms(batch, prediction, beta)['total']

    @jax.jit
    def advance(start, state, batch, beta, sampling_key):
        def step(index, state):
            key = jax.random.fold_in(sampling_key, index)
            gradient = jax.grad(objective)(get_parameters(state), batch, beta, key)
            return update_optimizer(index, gradient, state)
        return jax.lax.fori_loop(start, start + block_size, step, state)

    @jax.jit
    def measure(parameters, batch, log_scale, beta):
        prediction = model.forward(parameters, batch, batch['samples'][..., 0])
        losses = loss_terms(batch, prediction, beta)
        mask = batch['valid_mask']
        # xhat/x = 10**(s*(yhat-y)); the fitted log mean cancels exactly.
        difference = jnp.where(mask, prediction['properties'], 0.) - jnp.where(mask, batch['samples'][..., 1:], 0.)
        relative_error = 10. ** (log_scale[:2] * difference) - 1.
        thermal_errors = 100. * jnp.sqrt(jnp.sum(relative_error ** 2, axis=1) / jnp.sum(mask, axis=1))
        density_error = 100. * jnp.abs(10. ** (log_scale[2] * (prediction['density'] - batch['density'])) - 1.)
        material_errors = jnp.concatenate((thermal_errors, density_error[:, None]), axis=1)
        mean, log_variance = prediction['mean'], prediction['log_variance']
        posterior_variance = jnp.exp(log_variance)
        coordinate_kl = .5 * jnp.mean(mean ** 2 + posterior_variance - log_variance - 1., axis=0)
        return dict(losses=losses, material_errors=material_errors,
                    mean_material_error=jnp.mean(material_errors, axis=0),
                    max_material_error=jnp.max(material_errors, axis=0),
                    coordinate_kl=coordinate_kl,
                    posterior_mean_variance=jnp.var(mean, axis=0),
                    posterior_variance=jnp.mean(posterior_variance, axis=0))

    return initialize_optimizer, get_parameters, advance, measure


def host_metrics(metrics):
    """Synchronize device results and reject incomplete/nonfinite measurements."""
    arrays = jax.tree.map(np.asarray, metrics)
    if not all(np.isfinite(value).all() for value in jax.tree.leaves(arrays)):
        raise FloatingPointError('Nonfinite study metric; no failed run may be silently omitted')
    return jax.tree.map(lambda value: value.tolist(), arrays)


def choose_checkpoint(history):
    """Lowest validation reconstruction among trained checkpoints; earliest tie."""
    trained = [entry for entry in history if entry['step'] > 0]
    if not trained:
        raise ValueError('No trained checkpoint was recorded')
    return min(trained, key=lambda entry: (entry['validation']['losses']['reconstruction'], entry['step']))
