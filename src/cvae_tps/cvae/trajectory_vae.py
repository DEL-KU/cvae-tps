"""A trajectory-level JAX VAE with one latent vector per material."""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp


def _initialize_layers(key, widths):
    keys = jax.random.split(key, len(widths) - 1)
    return tuple(dict(weight=jax.random.normal(layer_key, (inputs, outputs))
                      * jnp.sqrt(2. / (inputs + outputs)), bias=jnp.zeros(outputs))
                 for layer_key, inputs, outputs in zip(keys, widths[:-1], widths[1:]))


def _apply_layers(layers, values, activation, *, activate_last=False):
    for index, layer in enumerate(layers):
        values = values @ layer['weight'] + layer['bias']
        if activate_last or index < len(layers) - 1:
            values = activation(values)
    return values


def reparameterize(key, mean, log_variance):
    """One independent draw per material and latent coordinate."""
    standard_deviation = jnp.exp(0.5 * log_variance)
    epsilon = jax.random.normal(key, mean.shape, dtype=mean.dtype)
    return mean + standard_deviation * epsilon


@dataclass(frozen=True)
class TrajectoryVAE:
    """Masked set encoder with one latent vector per material.

    All inputs/outputs are normalized (see trajectory_data). Each sample passes
    through the shared hidden layers, then masked mean pooling summarizes the
    trajectory. Density joins that summary before the posterior's linear head.
    The two decoders each use the configured hidden layers and linear outputs.
    """

    latent_dim: int = 3
    hidden_sizes: tuple[int, ...] = (32,)
    activation: Callable = jax.nn.silu

    def __post_init__(self):
        widths = (self.latent_dim, *self.hidden_sizes)
        if not self.hidden_sizes or any(not isinstance(width, int) or width <= 0 for width in widths):
            raise ValueError('Latent and hidden dimensions must be positive integers')
        if not callable(self.activation):
            raise ValueError('Activation must be callable')

    def initialize(self, key):
        sample_key, posterior_key, thermal_key, density_key = jax.random.split(key, 4)
        return dict(
            samples=_initialize_layers(sample_key, (5, *self.hidden_sizes)),
            posterior=_initialize_layers(posterior_key, (self.hidden_sizes[-1] + 1, 2 * self.latent_dim)),
            thermal=_initialize_layers(thermal_key, (self.latent_dim + 1, *self.hidden_sizes, 2)),
            density=_initialize_layers(density_key, (self.latent_dim, *self.hidden_sizes, 1)),
        )

    def encode(self, parameters, samples, density, valid_mask):
        """(B,N,3), (B,), (B,N,2) -> posterior mean/log variance (B,d_z).

        The mask is per property, so k and cp may have different sample grids.
        Each material must contain at least one valid observation.
        """
        row_mask = jnp.any(valid_mask, axis=-1)
        temperature = jnp.where(row_mask, samples[..., 0], 0.)
        properties = jnp.where(valid_mask, samples[..., 1:], 0.)
        features = jnp.concatenate((temperature[..., None], properties, valid_mask), axis=-1)
        hidden = _apply_layers(parameters['samples'], features, self.activation, activate_last=True)
        hidden = jnp.where(row_mask[..., None], hidden, 0.)
        count = jnp.sum(row_mask, axis=1, keepdims=True)
        summary = jnp.sum(hidden, axis=1) / jnp.maximum(count, 1)
        summary = jnp.concatenate((summary, density[:, None]), axis=-1)
        posterior = _apply_layers(parameters['posterior'], summary, self.activation)
        return jnp.split(posterior, 2, axis=-1)

    def decode(self, parameters, latent, temperature, bounds):
        """(B,d_z), normalized query T (B,Q), bounds (B,2) -> k/cp, rho, mask.

        Unsupported queries return NaN, including under JIT; no extrapolation.
        Density has shape (B,) and never receives temperature as an input.
        """
        properties, valid = self.decode_thermal(parameters, latent, temperature, bounds)
        return properties, self.decode_density(parameters, latent), valid

    def decode_thermal(self, parameters, latent, temperature, bounds):
        """Decode normalized conductivity and heat capacity on the supplied support."""
        valid = (jnp.isfinite(temperature) & (temperature >= bounds[:, :1])
                 & (temperature <= bounds[:, 1:]))
        safe_temperature = jnp.where(valid, temperature, bounds[:, :1])
        repeated_latent = jnp.broadcast_to(latent[:, None, :], (*temperature.shape, self.latent_dim))
        features = jnp.concatenate((repeated_latent, safe_temperature[..., None]), axis=-1)
        properties = _apply_layers(parameters['thermal'], features, self.activation)
        return jnp.where(valid[..., None], properties, jnp.nan), valid

    def decode_density(self, parameters, latent):
        """Decode normalized density from latent coordinates alone."""
        return _apply_layers(parameters['density'], latent, self.activation)[..., 0]

    def forward(self, parameters, batch, temperature, key=None):
        """Encode once; reuse the same latent at every query temperature.

        Omitting key uses the deterministic posterior mean. Supplying a key
        samples one latent per material, never one latent per temperature.
        """
        mean, log_variance = self.encode(parameters, batch['samples'], batch['density'], batch['valid_mask'])
        latent = mean if key is None else reparameterize(key, mean, log_variance)
        properties, density, valid = self.decode(parameters, latent, temperature, batch['bounds'])
        return dict(mean=mean, log_variance=log_variance, latent=latent,
                    properties=properties, density=density, valid_mask=valid)
