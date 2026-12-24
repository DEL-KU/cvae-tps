import jax
import jax.numpy as jnp
import numpy as np
import pytest

from workflows.verification.verify_nonlinear import analytic_material
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.thermal.materials import PropertyCurve, ThermalMaterial
from cvae_tps.thermal.solver import LinearSolvers


SETTINGS = {"linear": {"solver": LinearSolvers.JAX_DENSE}}


def test_packed_radiation_source_history_and_implicit_derivatives():
    knots = jnp.array([270., 300., 310., 360.])
    k = PropertyCurve.interpolate(knots, [.2, .25, .3, .6])
    cp = PropertyCurve.interpolate(knots, [750., 780., 810., 850.])
    materials = [ThermalMaterial("PCHIP", 100., k, cp.integral(), {}),
                 analytic_material("constant", rho=123., k=.4, cp=900., k_slope=0., cp_slope=0.)]
    times = jnp.array([0., .4, 1.3, 2.7, 5.6])
    boundaries = jnp.empty((len(times), 0))
    initial = jnp.linspace(301., 302., 6)

    def source(x, t):
        return 2e5*x*(1.+t)

    def response(backend):
        stack = Enthalpy1D(materials, [.014, .006], [3, 2], backend=backend,
                           source=source, solver_settings=SETTINGS)
        assert stack.backend == ("packed" if backend == "auto" else backend)

        def evaluate(p):
            design = stack.design._replace(thickness=stack.design.thickness*p[:2],
                                           conductivity_scale=p[2:4], enthalpy_scale=p[4:6])
            flux = p[6]*jnp.array([0., 300., 1300., 750., 0.])
            history = stack.integrate(initial+p[7], times, boundaries, flux, jnp.full(5, 300.), .82, design)
            f = history.temperature[-1, -1] + 1e-4*history.stored_energy[-1] + .01*history.heat_in[2]
            return f, history
        return evaluate

    point = jnp.r_[jnp.ones(7), 0.]
    direction = jnp.linspace(-.2, .3, len(point))
    packed, reference = response("auto"), response("reference")
    a, ah = packed(point)
    b, bh = reference(point)
    np.testing.assert_allclose(a, b, rtol=0., atol=2e-10)
    for lhs, rhs in zip(ah, bh):
        np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=2e-9)
    assert np.max(np.abs(ah.energy_balance_error)) < 2e-9
    grad = jax.grad(lambda p: packed(p)[0])(point)
    ref_grad = jax.grad(lambda p: reference(p)[0])(point)
    _, tangent = jax.jvp(lambda p: packed(p)[0], (point,), (direction,))
    fd = (packed(point+2e-5*direction)[0] - packed(point-2e-5*direction)[0])/4e-5
    np.testing.assert_allclose(grad, ref_grad, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(tangent, grad @ direction, atol=2e-10, rtol=0.)
    np.testing.assert_allclose(tangent, fd, atol=2e-8, rtol=0.)


def test_backend_capability_selection_and_failure():
    material = analytic_material(bounds=(290., 350.))
    args = [material], [.1], [3]
    auto = Enthalpy1D(*args, hot_face="prescribed", solver_settings=SETTINGS)
    assert auto.backend == "reference" and "prescribed" in auto.backend_reason
    assert auto.run(300., [0., 1.], hot_temperature=315.).backend == "reference"
    with pytest.raises(ValueError, match="prescribed"):
        Enthalpy1D(*args, backend="packed", hot_face="prescribed", solver_settings=SETTINGS)
    with pytest.raises(ValueError, match="backend must be"):
        Enthalpy1D(*args, backend="unknown")
    packed = Enthalpy1D(*args, backend="packed", solver_settings={
        **SETTINGS, "nonlinear": {"max_iter": 0}})
    with pytest.raises(jax.errors.JaxRuntimeError, match="Packed Newton did not converge"):
        packed.run(300., [0., 1.], incident_flux=100.)
    assert packed.backend == "packed"
