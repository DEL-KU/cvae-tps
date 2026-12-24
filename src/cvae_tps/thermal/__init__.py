"""Double precision JAX finite element solvers."""

import jax

# Set before constructing any arrays, including in the shared solver module.
jax.config.update("jax_enable_x64", True)
