"""Smoke-test the selected backend before reporting setup success."""
from pathlib import Path
import sys

import cvae_tps
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import pypdf
import pytest
import scipy.linalg

root = Path(__file__).resolve().parents[1]
platform = "windows" if sys.platform == "win32" else "linux"
pin = (root / ".python-version").read_text().strip()
if sys.version.split()[0] != pin:
    sys.exit(f"Expected Python {pin}, got {sys.version.split()[0]}")
if not Path(sys.base_prefix).resolve().is_relative_to(root / ".tools" / platform):
    sys.exit(f"Unexpected base Python: {sys.base_prefix}")
if not Path(cvae_tps.__file__).resolve().is_relative_to(root / "src"):
    sys.exit("The project import did not come from this checkout.")

jax.config.update("jax_enable_x64", True)
backend = "gpu" if "--gpu" in sys.argv else "cpu"
device = jax.devices(backend)[0]
with jax.default_device(device):
    matrix = jnp.array([[4., 1.], [1., 2.]])
    solution = jax.jit(jnp.linalg.solve)(matrix, jnp.array([1., 3.]))
    if solution.device != device or solution.dtype != jnp.float64:
        sys.exit(f"Unexpected solve device or precision: {solution.device}, {solution.dtype}")
    np.testing.assert_allclose(solution, scipy.linalg.solve(np.asarray(matrix), [1., 3.]),
                               rtol=1e-12, atol=1e-12)
if "--petsc" in sys.argv:
    from petsc4py import PETSc
    print("PETSc", PETSc.Sys.getVersion())
print(f"Ready: {sys.executable}\nPython {sys.version.split()[0]}, JAX {jax.__version__}, "
      f"{device.device_kind} ({device.platform}), float64 solve passed.")
