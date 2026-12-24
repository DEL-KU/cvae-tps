"""Positive polynomial property curves on an explicit temperature interval.

For degree two, the Bernstein basis is: b0*(1-x)^2 + 2*b1*x*(1-x) + b2*x^2,
where x=(T-Tmin)/(Tmax-Tmin). Positive coefficients guarantee a positive
curve inside the interval. This is the same equation family as a0+a1*T+a2*T^2.
"""

from math import comb

import jax.numpy as jnp
import numpy as np
from numpy.polynomial import Polynomial


def quadratic_basis(temperature, temperature_range):
    """Degree-two fitting matrix, with explicit temperature bounds."""
    return bernstein_basis(temperature, temperature_range, degree=2)


def bernstein_basis(temperature, temperature_range, degree):
    """Return the fitting matrix, rejecting temperatures outside the interval."""
    if not isinstance(degree, int) or degree < 1:
        raise ValueError('Degree must be a positive integer')
    lower, upper = temperature_range
    if not np.isfinite([lower, upper]).all() or not 0 < lower < upper:
        raise ValueError("Temperature bounds must be finite, positive and increasing")
    t = np.asarray(temperature, float)
    if not np.isfinite(t).all() or np.any((t < lower) | (t > upper)):
        raise ValueError(f"Temperature must be finite and within [{lower}, {upper}] K")
    x = (t - lower) / (upper - lower)
    return np.stack([comb(degree, i)*x**i*(1-x)**(degree-i)
                     for i in range(degree+1)], axis=-1)


def bernstein(temperature, coefficients, temperature_range):
    """Bounded polynomial, differentiable in temperature and coefficients."""
    lower, upper = temperature_range
    t = jnp.asarray(temperature)
    x = (t-lower)/(upper-lower)
    degree = len(coefficients)-1
    value = sum(b*comb(degree, i)*x**i*(1-x)**(degree-i)
                for i, b in enumerate(coefficients))
    return jnp.where(jnp.isfinite(t) & (t >= lower) & (t <= upper), value, jnp.nan)


def quadratic(temperature, coefficients, temperature_range):
    """Evaluate a curve; differentiable in T and coefficients, NaN out of range.

    temperature_range must be a finite, positive, increasing pair in Kelvin.
    Coefficients have the same units as the property.
    """
    lower, upper = temperature_range
    t = jnp.asarray(temperature)
    x = (t - lower) / (upper - lower)
    b0, b1, b2 = coefficients
    value = b0*(1-x)**2 + 2*b1*x*(1-x) + b2*x**2
    return jnp.where(jnp.isfinite(t) & (t >= lower) & (t <= upper), value, jnp.nan)


def kelvin_coefficients(coefficients, temperature_range):
    """Convert Bernstein coefficients to ascending powers of Kelvin."""
    lower, upper = temperature_range
    coefficients = np.asarray(coefficients, float)
    degree = len(coefficients)-1
    x = Polynomial([-lower, 1]) / (upper-lower)
    return sum((b*comb(degree, i)*x**i*(1-x)**(degree-i)
                for i, b in enumerate(coefficients)), Polynomial([0])).coef
