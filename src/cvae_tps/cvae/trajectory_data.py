"""Bounded trajectory samples and training-only log-property normalization."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..material_models.table_curves import evaluate_curve
from ..material_models.catalog import evaluate_material


@dataclass
class MaterialTrajectory:
    """One material/state: Kelvin, W/(m K), J/(kg K), and kg/m3.

    Properties and validity mask have shape (samples, 2), ordered k, cp.
    Missing values may be NaN. Bounds describe the supported common interval,
    not a service-temperature limit or permission to extend sparse observations.
    """

    material_id: str
    temperature: np.ndarray
    properties: np.ndarray
    density: float
    bounds: tuple[float, float]
    valid_mask: np.ndarray

    def __post_init__(self):
        self.temperature = np.asarray(self.temperature, dtype=float)
        self.properties = np.asarray(self.properties, dtype=float)
        self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
        if (self.temperature.ndim != 1
                or self.properties.shape != (self.temperature.size, 2)
                or self.valid_mask.shape != self.properties.shape):
            raise ValueError('Expected temperature (N,) and properties/mask (N, 2)')
        if not self.valid_mask.any():
            raise ValueError('A trajectory needs at least one valid property sample')
        if (np.shape(self.bounds) != (2,) or not np.isfinite(self.bounds).all()
                or not 0 < self.bounds[0] < self.bounds[1]):
            raise ValueError('Expected a positive finite supported temperature interval')
        temperature = self.temperature[self.valid_mask.any(axis=1)]
        if (not np.isfinite(temperature).all() or np.any(temperature < self.bounds[0])
                or np.any(temperature > self.bounds[1])):
            raise ValueError('Valid samples must lie inside the supported interval')
        values = self.properties[self.valid_mask]
        if (not np.isfinite(values).all() or np.any(values <= 0)
                or not np.isfinite(self.density) or self.density <= 0):
            raise ValueError('Valid properties and density must be positive and finite')


def sample_catalog_material(material_id, material, temperature):
    """Sample an existing database catalog model without extrapolation."""
    values = evaluate_material(material, temperature)
    properties = np.column_stack((values['k_W_mK'], values['cp_J_kgK']))
    return MaterialTrajectory(material_id, temperature, properties, material.density,
                              material.bounds, np.ones_like(properties, dtype=bool))


def sample_property_curves(material_id, conductivity, heat_capacity, density, temperature):
    """Sample donor or make_family_trajectory curves only on their overlap.

    The caller retains responsibility for material-state compatibility, density
    assignment, and separating augmented relatives from held-out identities.
    """
    bounds = (max(conductivity['temperature_range_K'][0], heat_capacity['temperature_range_K'][0]),
              min(conductivity['temperature_range_K'][1], heat_capacity['temperature_range_K'][1]))
    temperature = np.asarray(temperature, dtype=float)
    if (not np.isfinite(temperature).all() or np.any(temperature < bounds[0])
            or np.any(temperature > bounds[1])):
        raise ValueError('No extrapolation outside the supported curve overlap')
    properties = np.column_stack((evaluate_curve(conductivity, temperature),
                                  evaluate_curve(heat_capacity, temperature)))
    return MaterialTrajectory(material_id, temperature, properties, density, bounds,
                              np.ones_like(properties, dtype=bool))


@dataclass(frozen=True)
class TrajectoryNormalization:
    """Global temperature bounds and log10 statistics ordered k, cp, rho."""

    temperature_bounds: tuple[float, float]
    log_mean: np.ndarray
    log_scale: np.ndarray

    @classmethod
    def fit(cls, training_trajectories):
        """Call only after splitting identities; no held-out samples belong here.

        k/cp use valid observations; density contributes once per trajectory.
        A constant property uses unit scale to avoid division by zero.
        """
        if not len(training_trajectories):
            raise ValueError('Supply at least one training trajectory')
        values = [np.concatenate([trajectory.properties[:, column][trajectory.valid_mask[:, column]]
                                  for trajectory in training_trajectories])
                  for column in range(2)]
        values.append(np.array([trajectory.density for trajectory in training_trajectories]))
        if any(value.size == 0 for value in values):
            raise ValueError('Training trajectories need observations of every property')
        log_values = [np.log10(value) for value in values]
        mean = np.array([value.mean() for value in log_values])
        scale = np.array([value.std() if np.ptp(value) > 0 else 1. for value in log_values])
        bounds = (min(trajectory.bounds[0] for trajectory in training_trajectories),
                  max(trajectory.bounds[1] for trajectory in training_trajectories))
        return cls(bounds, mean, scale)

    def normalize_temperature(self, temperature):
        lower, upper = self.temperature_bounds
        return (jnp.asarray(temperature) - lower) / (upper - lower)

    def inverse_properties(self, properties, density):
        """Recover SI k/cp (..., 2) and temperature-independent rho (...,)."""
        return self.inverse_thermal(properties), self.inverse_density(density)

    def inverse_thermal(self, properties):
        mean, scale = jnp.asarray(self.log_mean), jnp.asarray(self.log_scale)
        return 10. ** (mean[:2] + scale[:2] * properties)

    def inverse_density(self, density):
        mean, scale = jnp.asarray(self.log_mean), jnp.asarray(self.log_scale)
        return 10. ** (mean[2] + scale[2] * density)


def prepare_batch(trajectories, normalization):
    """Pad complete trajectories; return normalized arrays for TrajectoryVAE.

    Samples are (materials, samples, 3): normalized T, standardized k, cp.
    Bounds use the same global temperature normalization, without clipping.
    """
    if not len(trajectories):
        raise ValueError('Supply at least one trajectory')
    sample_count = max(trajectory.temperature.size for trajectory in trajectories)
    samples = np.zeros((len(trajectories), sample_count, 3))
    valid_mask = np.zeros((len(trajectories), sample_count, 2), dtype=bool)
    for index, trajectory in enumerate(trajectories):
        count = trajectory.temperature.size
        mask = trajectory.valid_mask
        # Replace missing entries before logarithms or network operations.
        safe_properties = np.where(mask, trajectory.properties, 1.)
        properties = (np.log10(safe_properties) - normalization.log_mean[:2]) / normalization.log_scale[:2]
        temperature = np.where(mask.any(axis=1), trajectory.temperature, normalization.temperature_bounds[0])
        samples[index, :count, 0] = normalization.normalize_temperature(temperature)
        samples[index, :count, 1:] = np.where(mask, properties, 0.)
        valid_mask[index, :count] = mask
    density = (np.log10([trajectory.density for trajectory in trajectories])
               - normalization.log_mean[2]) / normalization.log_scale[2]
    bounds = normalization.normalize_temperature([trajectory.bounds for trajectory in trajectories])
    return dict(samples=jnp.asarray(samples), density=jnp.asarray(density),
                valid_mask=jnp.asarray(valid_mask), bounds=bounds)
