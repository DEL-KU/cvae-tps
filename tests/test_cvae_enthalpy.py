import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.cvae.trajectory_data import TrajectoryNormalization
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE
from cvae_tps.thermal.catalog_decoder import CatalogDecoder
from cvae_tps.thermal.cvae_enthalpy import CVAEDesign, CVAEEnthalpy1D
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.thermal.materials import analytic_material
from cvae_tps.thermal.solver import LinearSolvers
from cvae_tps.optimization.tps_optimization import LayerVariables, RejectedDesign, ThermalEvaluator, check_centered_gradients


@pytest.fixture(scope="module")
def model():
    # The first, second, and third latent coordinates affect only k, cp, and rho.
    # Affine decoder outputs give exponential SI laws after inverse normalization.
    decoder = TrajectoryVAE(3, (4,), activation=lambda x: x)
    parameters = {
        "thermal": (
            dict(weight=jnp.eye(4), bias=jnp.zeros(4)),
            dict(weight=jnp.array([[1., 0.], [0., 1.], [0., 0.], [.16, .2]]), bias=jnp.zeros(2)),
        ),
        "density": (
            dict(weight=jnp.eye(3, 4), bias=jnp.zeros(4)),
            dict(weight=jnp.array([[0.], [0.], [1.], [0.]]), bias=jnp.zeros(1)),
        ),
    }
    normalization = TrajectoryNormalization((250., 500.), np.array([0., 3., 2.]), np.ones(3))
    return CVAEEnthalpy1D(decoder, parameters, normalization,
                         [[-.1, .1, -.05], [.16, -.06, .1]], [(285., 500.), (290., 460.)],
                         [.03, .04], [3, 2], checkpoint_steps=2, enthalpy_order=16,
                         solver_settings={"linear": {"solver": LinearSolvers.SCIPY_SPARSE}})


def test_decoded_enthalpy_and_reference(model):
    reference = model.reference_temperature
    latent = np.asarray(model.design.latent)
    heat_capacity_slope = .2 * np.log(10.) / 250.
    cp_ref = 10. ** (3. + latent[:, 1] + .2 * (reference - 250.) / 250.)
    density = 10. ** (2. + latent[:, 2])
    for temperature in (291., reference, 380.):
        nodal_temperature = jnp.full(model.mesh.num_nodes, temperature)
        energy = model.stored_energy(nodal_temperature, model.design)
        specific_enthalpy = cp_ref * np.expm1(heat_capacity_slope * (temperature - reference)) / heat_capacity_slope
        expected = np.dot(density * specific_enthalpy, model.design.thickness)
        np.testing.assert_allclose(energy, expected, rtol=1e-13, atol=1e-9)


def test_cvae_transient_jvp_and_adjoint_for_all_properties(model):
    times = jnp.array([0., 1., 3., 6., 10.])
    initial = jnp.full(model.mesh.num_nodes, 310.)
    boundary = jnp.zeros((times.size, 0))
    flux = jnp.full_like(times, 1400.)
    ambient = jnp.full_like(times, 310.)
    parameters = jnp.r_[model.design.latent.ravel(), model.design.thickness]

    @jax.jit
    def objective(parameters):
        design = CVAEDesign(parameters[:6].reshape(2, 3), parameters[6:])
        history = model.integrate(initial, times, boundary, flux, ambient, .8, design)
        return (history.temperature[-1, 0] + .7 * history.temperature[-1, 3]
                + .1 * jnp.mean(history.temperature[:, -1]))

    forward = model.run(initial, times, incident_flux=flux, ambient=ambient)
    assert all(row["within_range"] for row in forward.range_audit)
    heat = jnp.diff(times) * forward.history.heat_in
    energy_change = forward.history.stored_energy[1:] - forward.history.stored_energy[0]
    np.testing.assert_allclose(energy_change, jnp.cumsum(heat), atol=1e-8, rtol=0)

    gradient = jax.jit(jax.grad(objective))(parameters)
    assert np.min(np.abs(gradient[:6])) > 1e-4
    # These independent decoder channels both scale volumetric thermal storage.
    np.testing.assert_allclose(gradient[1:6:3], gradient[2:6:3], rtol=1e-12)
    steps = jnp.diag(jnp.array([1e-4] * 6 + [1e-6] * 2))
    finite_difference = jnp.stack([(objective(parameters + step) - objective(parameters - step))
                                   / (2 * step[i]) for i, step in enumerate(steps)])
    np.testing.assert_allclose(gradient, finite_difference, rtol=3e-6, atol=1e-7)
    direction = jnp.array([.3, -.5, .2, -.7, .9, -1.1, .006, -.001])
    _, tangent = jax.jvp(objective, (parameters,), (direction,))
    np.testing.assert_allclose(tangent, gradient @ direction, rtol=1e-11, atol=1e-11)


def test_cvae_uses_layer_support_and_design_validation(model):
    with pytest.raises(ValueError, match="Initial temperatures"):
        model.run(289., [0., 1.])
    with pytest.raises(ValueError, match="finite CVAE latent vector"):
        model.run(310., [0., 1.], design=CVAEDesign(jnp.zeros((2, 4)), model.design.thickness))


def test_catalog_decoder_reproduces_bounded_sources_and_enthalpy(model):
    points = model.design.latent
    source = [analytic_material(k=2., cp=900., rho=150., bounds=(285., 410.)),
              analytic_material(k=12., cp=450., rho=500., bounds=(290., 460.))]
    decoder = CatalogDecoder(model.model, model.parameters, model.normalization, points, source,
                             bandwidth=.25)
    stack = CVAEEnthalpy1D(model.model, model.parameters, model.normalization, points,
                          [decoder.bounds] * 2, model.design.thickness, [3, 2],
                          database_decoder=(decoder, decoder), enthalpy_order=16)
    for i, material in enumerate(source):
        t = jnp.linspace(*decoder.bounds, 13)
        values = jax.jit(decoder.thermal)(points[i], t)
        expected = jnp.stack((material.conductivity(t), material.heat_capacity(t)), axis=-1)
        np.testing.assert_allclose(values, expected, rtol=1e-13)
        np.testing.assert_allclose(decoder.density(points[i]), material.density, rtol=1e-13)
        assert np.isnan(decoder.thermal(points[i], decoder.bounds[1] + 1.)).all()
        decoded, _, _ = stack._layer_properties(i, stack.design)
        expected_h = material.enthalpy(t) - material.enthalpy(stack.reference_temperature)
        np.testing.assert_allclose(decoded.enthalpy(t), expected_h, rtol=1e-12, atol=1e-9)

    def log_fields(z):
        return jnp.log(jnp.r_[decoder.thermal(z, 380.), decoder.density(z)])

    mid = points.mean(axis=0)
    direction = points[1] - points[0]
    t = jnp.array([380.])
    log_reference = np.log(np.asarray([[m.conductivity(t)[0], m.heat_capacity(t)[0]] for m in source]))
    log_catalog = decoder.original_log_thermal(points, jnp.broadcast_to(t, (len(points), 1)))[:, 0]
    kernel = np.exp(-np.sum((points[:, None] - points)**2, axis=-1) / (2. * .25**2))
    radial = np.exp(-np.sum((mid - points)**2, axis=-1) / (2. * .25**2))
    expected_log = decoder.original_log_thermal(mid[None], t[None])[0, 0] + radial @ np.linalg.solve(
        kernel, log_reference - log_catalog)
    np.testing.assert_allclose(np.log(decoder.thermal(mid, t)[0]), expected_log, atol=1e-13, rtol=0.)
    derivative = jax.jvp(log_fields, (mid,), (direction,))[1]
    step = 1e-5
    centered = (log_fields(mid + step * direction) - log_fields(mid - step * direction)) / (2. * step)
    np.testing.assert_allclose(derivative, centered, rtol=1e-8, atol=1e-9)


def test_corrected_transient_matches_source_at_vertex_and_differentiates_weights(model):
    points = model.design.latent
    source = [analytic_material(k=.3, cp=850., rho=150., bounds=(285., 410.)),
              analytic_material(k=.6, cp=450., rho=300., bounds=(290., 460.))]
    decoder = CatalogDecoder(model.model, model.parameters, model.normalization, points, source,
                             bandwidth=.25)
    initial, thickness = 300., .015
    stack = CVAEEnthalpy1D(model.model, model.parameters, model.normalization, points[:1],
                          [decoder.bounds], [thickness], [2], reference_temperature=initial,
                          database_decoder=[decoder], enthalpy_order=12,
                          solver_settings={"linear": {"solver": LinearSolvers.JAX_DENSE}})
    variables = LayerVariables([points], [thickness], [[.01, .02]])
    times, flux = [0., 1., 3.], [0., 400., 800.]
    evaluator = ThermalEvaluator(stack, variables, [decoder.bounds], [None], times, flux,
                                 initial_K=initial, emissivity=.85, allowable_K=340., kappa=200.,
                                 reserve_K=2., mass_scale=source[0].density * thickness)
    vertex = evaluator.evaluate([1., 1.])
    reference = Enthalpy1D(source[:1], [thickness], [2], temperature_bounds=[decoder.bounds],
                           solver_settings={"linear": {"solver": LinearSolvers.SCIPY_SPARSE}})
    independent = reference.run(initial, times, incident_flux=flux, ambient=initial, emissivity=.85)
    np.testing.assert_allclose(vertex.history.temperature, independent.temperature, rtol=0., atol=1e-10)
    np.testing.assert_allclose(vertex.values[0], 1., rtol=1e-13)
    adjoint, centered, passed = check_centered_gradients(evaluator, [1., .4])
    assert passed.all(), (adjoint, centered)
    assert abs(adjoint[0, 1]) > .1
    with pytest.raises(RejectedDesign, match="simplex"):
        evaluator.evaluate([1., 1.01])
