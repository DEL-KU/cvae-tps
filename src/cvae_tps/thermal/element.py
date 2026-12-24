"""Two-node line element, adapted from the reference element templates."""

import jax.numpy as jnp


class Line2:
    @staticmethod
    def mass(length, capacity):
        """Exact consistent heat capacity matrix per unit cross-sectional area."""
        return capacity * length / 6 * jnp.array([[2., 1.], [1., 2.]])

    @staticmethod
    def stiffness(length, conductivity):
        return conductivity / length * jnp.array([[1., -1.], [-1., 1.]])
