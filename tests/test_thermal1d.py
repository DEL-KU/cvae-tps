import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.thermal.mesher import Layer
from cvae_tps.thermal.thermal1d import Thermal1D
from cvae_tps.thermal.solver import newton_raphson_solve, newton_raphson_solve_with_info, LinearSolvers, solve
from workflows.verification.verify_linear import (semi_infinite, slab_series, optical_coordinate,
                                    multilayer_fv_reference, convergence_studies, l2_error)
from jax.experimental.sparse import BCOO


def test_double_precision_and_default():
    model = Thermal1D([Layer(1, 1, 1, 1, 10)])
    assert jax.config.x64_enabled
    assert model.mesh.coords.dtype == jnp.float64
    assert model.solver_settings["linear"]["solver"] == LinearSolvers.PETSC


def test_semi_infinite_step(settings):
    # L/(2 sqrt(alpha*t))=5, so the artificial back boundary is negligible.
    model = Thermal1D([Layer(5, 1, 1, 1, 400)], solver_settings=settings)
    result = model.run(0, np.linspace(0, .25, 1001), 1)
    exact = semi_infinite(model.mesh.coords, .25)
    assert np.max(np.abs(result.temperature[-1] - exact)) < 2e-4


@pytest.mark.parametrize("back", ["adiabatic", "prescribed"])
def test_slab_surface_step(settings, back):
    model = Thermal1D([Layer(1, 1, 1, 1, 160)], back_face=back, solver_settings=settings)
    times = np.linspace(0, .2, 801)
    result = model.run(0, times, 1, 0 if back == "prescribed" else None)
    for index in (200, 400, 800):
        exact = slab_series(model.mesh.coords, times[index], back_face=back)
        assert np.max(np.abs(result.temperature[index] - exact)) < 9e-4


@pytest.mark.parametrize("back", ["adiabatic", "prescribed"])
@pytest.mark.parametrize("layer_count", [2, 3])
def test_multilayer_exact_series(settings, back, layer_count):
    layers = [Layer(.3, 1, 1, 1, 60), Layer(.1, .25, 4, 1, 80), Layer(.6, 4, .25, 1, 60)][:layer_count]
    model = Thermal1D(layers, back_face=back, solver_settings=settings)
    s = optical_coordinate(model.mesh)
    result = model.run(0, np.linspace(0, .1, 801), 1, 0 if back == "prescribed" else None)
    exact = slab_series(s, .1, length=s[-1], back_face=back)
    assert np.max(np.abs(result.temperature[-1] - exact)) < 4e-4


def test_arbitrary_multilayer_independent_reference(settings):
    layers = [Layer(.3, .4, 2, 3, 60), Layer(.1, 1.5, 1, 2, 40), Layer(.6, 3, 2, 1, 120)]
    model = Thermal1D(layers, solver_settings=settings)
    result = model.run(0, np.linspace(0, .2, 1601), 1)
    coarse_x, coarse = multilayer_fv_reference(layers, .2, 200)
    fine_x, fine = multilayer_fv_reference(layers, .2, 400)
    # Establish that the independent reference is finer than the tested error.
    assert np.max(np.abs(coarse - np.interp(coarse_x, fine_x, fine))) < 2e-5
    numerical = np.interp(fine_x, model.mesh.coords, result.temperature[-1])
    assert np.max(np.abs(numerical - fine)) < 3e-4


def test_refinement_orders(settings):
    studies = convergence_studies(settings)
    assert np.all(np.abs(np.array(studies["space"]["slopes"]) - 2) < .15), studies
    assert np.all(np.abs(np.array(studies["backward_euler"]["slopes"]) - 1) < .15), studies
    assert np.all(np.abs(np.array(studies["crank_nicolson"]["slopes"]) - 2) < .25), studies


@pytest.mark.parametrize("theta", [1., .5])
@pytest.mark.parametrize("back", ["adiabatic", "prescribed"])
def test_energy_conservation(settings, theta, back):
    model = Thermal1D([Layer(.3, .4, 2, 3, 40), Layer(.1, 1.5, 1, 2, 20), Layer(.6, 3, 2, 1, 60)],
                      theta=theta, back_face=back, solver_settings=settings)
    times = np.r_[0, np.geomspace(.0001, 1, 180)]
    result = model.run(300, times, lambda t: 500 + 20*t, 300 if back == "prescribed" else None)
    dt = np.diff(times)
    net_heat = dt * (np.asarray(result.heat_in) - result.heat_out)
    scale = np.maximum(np.abs(dt*result.heat_in) + np.abs(dt*result.heat_out), np.abs(np.diff(result.stored_energy)))
    assert np.max(np.abs(result.energy_balance_error) / scale) < 5e-12
    # Independently compare cumulative boundary heat with absolute stored energy.
    np.testing.assert_allclose(np.cumsum(net_heat), result.stored_energy[1:] - result.stored_energy[0], rtol=5e-12, atol=2e-12)
    if back == "adiabatic":
        np.testing.assert_array_equal(result.heat_out, 0)


def test_newton_one_update_and_equilibrium(settings):
    model = Thermal1D([Layer(1, 1, 1, 1, 20)], solver_settings=settings)
    initial = jnp.zeros(21)
    result, norm, count = jax.jit(lambda: newton_raphson_solve_with_info(model, initial[model.free], initial, .01, jnp.array([1.])))()
    assert int(count) == 1
    assert float(norm) < 1e-13
    equilibrium = jnp.full(21, 3.)
    _, norm, count = newton_raphson_solve_with_info(model, equilibrium[model.free], equilibrium, .01, jnp.array([3.]))
    assert int(count) == 0
    assert float(norm) < 1e-14


def test_steady_interface_flux(settings):
    layers = [Layer(.3, .4, 2, 3, 12), Layer(.1, 1.5, 1, 2, 8), Layer(.6, 3, 2, 1, 16)]
    model = Thermal1D(layers, back_face="prescribed", solver_settings=settings)
    resistance = np.r_[0, np.cumsum(np.asarray(model.mesh.lengths / model.mesh.conductivity))]
    exact = 2 - resistance / resistance[-1]
    result = model.run(exact, [0, .01, .1, 1], 2, 1)
    np.testing.assert_allclose(result.temperature[-1], exact, atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.heat_in, 1/resistance[-1], atol=3e-13, rtol=0)
    np.testing.assert_allclose(result.heat_out, result.heat_in, atol=3e-13, rtol=0)


def test_jax_implicit_derivative(settings):
    model = Thermal1D([Layer(1, 1, 1, 1, 10)], solver_settings=settings)
    previous = jnp.zeros(11)
    def response(boundary):
        return jnp.sum(newton_raphson_solve(model, previous[model.free], previous, .01, jnp.asarray(boundary)[None]))
    np.testing.assert_allclose(jax.jit(jax.grad(response))(1.), response(1.), rtol=1e-12)


def test_transpose_linear_solve(settings):
    # Non-symmetric matrix catches accidental use of A instead of A.T in AD.
    matrix = BCOO.fromdense(jnp.array([[3., 2.], [0., 4.]]))
    gradient = jax.jit(jax.grad(lambda b: jnp.sum(solve(matrix, b, settings["linear"]))))(jnp.ones(2))
    np.testing.assert_allclose(gradient, np.linalg.solve(np.asarray(matrix.todense()).T, np.ones(2)), atol=1e-14)


@pytest.mark.parametrize("kwargs", [{"thickness": 0}, {"conductivity": -1}, {"density": np.nan}, {"elements": 1.5}])
def test_invalid_material(kwargs):
    values = dict(thickness=1, conductivity=1, density=1, heat_capacity=1, elements=10)
    values.update(kwargs)
    with pytest.raises(ValueError):
        Layer(**values)


def test_invalid_time_and_boundary(settings):
    model = Thermal1D([Layer(1, 1, 1, 1, 10)], back_face="prescribed", solver_settings=settings)
    with pytest.raises(ValueError):
        model.run(0, [0, 0], 1, 0)
    with pytest.raises(ValueError):
        model.run(0, [0, 1], 1)


def test_newton_failure_is_not_silent(settings):
    bad = {**settings, "nonlinear": {"max_iter": 0}}
    model = Thermal1D([Layer(1, 1, 1, 1, 10)], solver_settings=bad)
    with pytest.raises(Exception, match="Newton did not converge"):
        model.run(0, [0, .1], 1).temperature.block_until_ready()
