"""Explicit trajectory VAE losses and a small full-batch Adam training loop."""

import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
import numpy as np


def mean_valid_squared_error(target, prediction, valid_mask):
    """Average over samples separately for k and cp; return (materials, 2).

    Each material must have at least one valid observation of each property.
    Mask before subtraction so missing NaNs cannot contaminate gradients.
    """
    residual = jnp.where(valid_mask, prediction, 0.) - jnp.where(valid_mask, target, 0.)
    count = jnp.sum(valid_mask, axis=1)
    return jnp.sum(residual ** 2, axis=1) / count


def loss_terms(batch, prediction, beta):
    """Losses in standardized log10 space, with equal material/property weight.

    L_rec = mean_m[(mean_valid(e_k^2) + mean_valid(e_cp^2) + e_rho^2) / 3].
    On a shared valid grid this is mean_valid(e_k^2 + e_cp^2), as specified.
    Separate masks extend the same weighting to differing k/cp observation grids.
    L_KL = 0.5 * mean_m[sum_z(mu^2 + exp(logvar) - logvar - 1)].
    """
    thermal_error = mean_valid_squared_error(
        batch['samples'][..., 1:], prediction['properties'], batch['valid_mask'])
    density_error = (batch['density'] - prediction['density']) ** 2
    reconstruction = jnp.mean((jnp.sum(thermal_error, axis=1) + density_error) / 3.)
    mean, log_variance = prediction['mean'], prediction['log_variance']
    kl = 0.5 * jnp.mean(jnp.sum(mean ** 2 + jnp.exp(log_variance) - log_variance - 1., axis=1))
    return dict(reconstruction=reconstruction, kl=kl, total=reconstruction + beta * kl)


def validate_training_batch(batch):
    """Reject missing properties or invalid observed temperatures before JIT."""
    mask = np.asarray(batch['valid_mask'])
    if mask.shape[0] == 0 or np.any(mask.sum(axis=1) == 0):
        raise ValueError('Every material needs valid k and cp observations for the loss')
    samples, bounds = np.asarray(batch['samples']), np.asarray(batch['bounds'])
    observed = mask.any(axis=-1)
    temperature = samples[..., 0]
    if (not np.isfinite(samples[..., 1:][mask]).all()
            or not np.isfinite(np.asarray(batch['density'])).all()
            or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1])
            or not np.isfinite(temperature[observed]).all()
            or np.any(observed & ((temperature < bounds[:, :1]) | (temperature > bounds[:, 1:])))):
        raise ValueError('Observed samples must be finite and inside supported intervals')


def evaluate(model, parameters, batch, normalization, beta):
    """Use posterior means; report losses and material-balanced physical RRMS.

    RRMS_j = 100 * sqrt(mean_m(mean_valid(((xhat_j - x_j)/x_j)^2))).
    Density contributes once per material. Per-material errors are also returned.
    This measures trajectory autoencoding, not prediction from absent properties.
    """
    prediction = model.forward(parameters, batch, batch['samples'][..., 0])
    losses = {name: float(value) for name, value in loss_terms(batch, prediction, beta).items()}
    target, target_density = normalization.inverse_properties(batch['samples'][..., 1:], batch['density'])
    reconstructed, density = normalization.inverse_properties(prediction['properties'], prediction['density'])
    mask = batch['valid_mask']
    relative = (jnp.where(mask, reconstructed, 1.) - jnp.where(mask, target, 1.)) / jnp.where(mask, target, 1.)
    thermal_mse = jnp.sum(relative ** 2, axis=1) / jnp.sum(mask, axis=1)
    density_mse = ((density - target_density) / target_density) ** 2
    per_material_mse = jnp.concatenate((thermal_mse, density_mse[:, None]), axis=1)
    rms = np.asarray(100. * jnp.sqrt(jnp.mean(per_material_mse, axis=0)))
    return dict(losses=losses, relative_rms_percent=dict(zip(('k', 'cp', 'rho'), rms.tolist())),
                per_material_relative_rms_percent=np.asarray(100. * jnp.sqrt(per_material_mse)).tolist())


def train(model, training_batch, *, beta, steps=10000, learning_rate=1e-3,
          seed=42, log_every=500, validation_batch=None):
    """Fixed-budget full-batch Adam; validation never selects or updates weights.

    Each step draws one independent latent per material. Logged train/validation
    losses use posterior means; sampled training losses are recorded separately.
    Returns final parameters and scalar history, not a validation-selected model.
    """
    if steps < 1 or log_every < 1 or not np.isfinite([beta, learning_rate]).all() or beta < 0 or learning_rate <= 0:
        raise ValueError('Use positive steps/rate/log interval and nonnegative finite beta')
    validate_training_batch(training_batch)
    if validation_batch is not None:
        validate_training_batch(validation_batch)
    initialization_key, sampling_key = jax.random.split(jax.random.key(seed))
    initialize_optimizer, update_optimizer, get_parameters = optimizers.adam(learning_rate)
    state = initialize_optimizer(model.initialize(initialization_key))

    def objective(parameters, batch, key=None):
        prediction = model.forward(parameters, batch, batch['samples'][..., 0], key)
        terms = loss_terms(batch, prediction, beta)
        return terms['total'], terms

    @jax.jit
    def step(index, state):
        parameters = get_parameters(state)
        key = jax.random.fold_in(sampling_key, index)
        (_, terms), gradient = jax.value_and_grad(objective, has_aux=True)(parameters, training_batch, key)
        return update_optimizer(index, gradient, state), terms

    deterministic_loss = jax.jit(lambda parameters, batch: objective(parameters, batch)[1])
    history = []

    def record(index, sampled_terms=None):
        parameters = get_parameters(state)
        entry = dict(step=index)
        for name, batch in (('training', training_batch), ('validation', validation_batch)):
            if batch is not None:
                entry[name] = {key: float(value) for key, value in deterministic_loss(parameters, batch).items()}
        if sampled_terms is not None:
            entry['sampled_training'] = {key: float(value) for key, value in sampled_terms.items()}
        scalars = [value for name, terms in entry.items() if name != 'step' for value in terms.values()]
        if not np.isfinite(scalars).all():
            raise FloatingPointError(f'Nonfinite loss at step {index}')
        history.append(entry)
        message = f"step {index}: train={entry['training']['total']:.6g}"
        if validation_batch is not None:
            message += f" validation={entry['validation']['total']:.6g}"
        print(message, flush=True)

    record(0)
    for index in range(steps):
        state, sampled_terms = step(index, state)
        if (index + 1) % log_every == 0 or index + 1 == steps:
            record(index + 1, sampled_terms)
    return get_parameters(state), history
