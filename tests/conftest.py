import importlib.util
import pytest

from cvae_tps.thermal.solver import LinearSolvers


def pytest_addoption(parser):
    parser.addoption("--backend", choices=("petsc", "scipy"), default="scipy",
                     help="Verification backend (default: SciPy)")


@pytest.fixture(scope="session")
def settings(request):
    backend = request.config.getoption("--backend")
    if backend == "petsc" and importlib.util.find_spec("petsc4py") is None:
        pytest.fail("The requested PETSc backend requires petsc4py. Install .[test,petsc] or use --backend=scipy.")
    return {"linear": {"solver": LinearSolvers.PETSC if backend == "petsc" else LinearSolvers.SCIPY_SPARSE},
            "nonlinear": {"max_iter": 1}}
