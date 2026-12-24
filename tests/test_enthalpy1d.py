import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.thermal.materials import PropertyCurve, material_from_records
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from workflows.verification.verify_nonlinear import (analytic_material, nonlinear_settings, kirchhoff_case,
    manufactured_case, radiation_case, gradient_case, convergence_studies)


def test_bounded_material_curve():
    curve = PropertyCurve.interpolate([280., 300., 400., 600.], [1., 1.1, 1.5, 2.])
    np.testing.assert_allclose(curve(jnp.array([280., 300., 400., 600.])), [1., 1.1, 1.5, 2.], atol=1e-15)
    assert np.isnan(curve(279.)) and np.isnan(curve(601.))
    assert np.all(np.asarray(curve.derivative()(np.linspace(280, 600, 500))) >= 0)
    with pytest.raises(ValueError, match="nonmonotone"):
        PropertyCurve.interpolate([280, 300, 400], [1, 2, 1])
    with pytest.raises(ValueError, match="unique"):
        PropertyCurve.interpolate([280, 300, 300], [1, 2, 2])
    integrated = curve.integral()
    np.testing.assert_allclose(integrated.derivative()(np.linspace(280, 600, 100)), curve(np.linspace(280, 600, 100)), atol=1e-14)
    np.testing.assert_allclose(jax.jit(lambda t: curve.derivative()(t))(320.), jax.grad(curve)(320.), atol=1e-14)


def test_exact_kirchhoff(settings):
    _, numerical, exact = kirchhoff_case(settings)
    np.testing.assert_allclose(numerical, exact, rtol=0, atol=2e-11)


def test_manufactured_transient(settings):
    _, result, error = manufactured_case(settings, 60, 400)
    assert error < .003
    assert all(row["within_range"] for row in result.range_audit)


def test_nonlinear_refinement_orders(settings):
    report = convergence_studies(settings)
    assert np.all(np.abs(np.array(report["space"]["slopes"])-2) < .2), report
    assert np.all(np.abs(np.array(report["time"]["slopes"])-1) < .15), report
    assert np.all(np.abs(np.array(report["radiation"]["slopes"])-1) < .12), report


@pytest.mark.parametrize("back_face", ["adiabatic", "prescribed"])
def test_nonlinear_radiation_energy(settings, back_face):
    materials = [analytic_material("A"), analytic_material("B", rho=1.5, k=.8, k_slope=.005)]
    model = Enthalpy1D(materials, [.3, .2], [12, 8], back_face=back_face,
                       solver_settings=nonlinear_settings(settings))
    result = model.run(300., np.linspace(0, 1, 101), incident_flux=lambda t: 30*np.exp(-((t-.2)/.1)**2),
                       ambient=300., back_temperature=300. if back_face == "prescribed" else None)
    h = result.history
    heat = np.diff(result.times)*(h.heat_in-h.heat_out)
    scale = np.sum(np.abs(heat))
    assert np.max(np.abs(h.energy_balance_error))/scale < 2e-12
    np.testing.assert_allclose(np.cumsum(heat), h.stored_energy[1:]-h.stored_energy[0], rtol=0, atol=scale*5e-12)


def test_radiation_lumped_ode(settings):
    _, numerical, reference, error = radiation_case(settings, 800)
    assert error < .5
    assert abs(numerical[-1]-reference[-1]) < .1


def test_fe_radiation_lumped_limit(settings):
    # Biot number tends to zero: a thin, highly conductive slab is isothermal.
    material = analytic_material(rho=1000, k=1e5, k_slope=0., cp=800., cp_slope=.4)
    from workflows.verification.verify_nonlinear import LumpedBody
    times = jnp.linspace(0, 20, 81)
    incident = jnp.full(len(times), 12000.)
    lumped = LumpedBody(material, 2., settings).run(times, incident)
    model = Enthalpy1D([material], [.002], [2], solver_settings=nonlinear_settings(settings))
    result = model.run(300., times, incident_flux=incident, ambient=300.)
    np.testing.assert_allclose(result.temperature[:, 0], lumped, atol=.0002, rtol=0)
    np.testing.assert_allclose(result.temperature[:, -1], lumped, atol=.0002, rtol=0)


def test_checkpointed_adjoint_against_finite_differences(settings):
    grad, fd = gradient_case(settings)
    np.testing.assert_allclose(grad, fd, rtol=2e-5, atol=2e-6)
    other, _ = gradient_case(settings, checkpoint_steps=7)
    np.testing.assert_allclose(grad, other, rtol=1e-11, atol=1e-10)


def test_temperature_range_guards(settings):
    model = Enthalpy1D([analytic_material(bounds=(290., 350.))], [.1], [4],
                       hot_face="prescribed", solver_settings=nonlinear_settings(settings))
    with pytest.raises(ValueError, match="Initial temperatures"):
        model.run(280., [0, 1], hot_temperature=320.)
    with pytest.raises(ValueError, match="Prescribed temperatures"):
        model.run(300., [0, 1], hot_temperature=360.)


def test_constant_enthalpy_model_matches_phase2(settings):
    from cvae_tps.thermal.thermal1d import Thermal1D
    from cvae_tps.thermal.mesher import Layer
    materials = [analytic_material("A", k_slope=0, cp_slope=0),
                 analytic_material("B", rho=1.5, k=.8, k_slope=0, cp_slope=0)]
    linear = Thermal1D([Layer(.3, 1, 1, 1, 12), Layer(.2, .8, 1.5, 1, 8)], solver_settings=settings)
    nonlinear = Enthalpy1D(materials, [.3, .2], [12, 8], hot_face="prescribed",
                           solver_settings=nonlinear_settings(settings))
    times = np.linspace(0, .2, 41)
    expected = linear.run(300., times, 350.)
    actual = nonlinear.run(300., times, hot_temperature=350.)
    np.testing.assert_allclose(actual.temperature, expected.temperature, rtol=0, atol=2e-10)


def test_record_adapter_preserves_policy_and_reference():
    common = dict(material="synthetic loader fixture", origin="measured", source_id="fixture", page=1,
                  temperature_C=[0., 25., 25., 100.])
    k = dict(common, property="k", unit="W/(m K)", values=[1., 1.2, 1.4, 2.], series_id="k-fixture")
    cp = dict(common, property="cp", unit="J/(kg K)", values=[800., 900., 900., 1100.], series_id="cp-fixture")
    with pytest.raises(ValueError, match="duplicate"):
        material_from_records(k, cp, 1000., density_source="test fixture")
    material = material_from_records(k, cp, 1000., density_source="test fixture", average_repeats=True)
    assert float(material.conductivity(298.15)) == pytest.approx(1.3)
    assert float(material.enthalpy.derivative()(298.15)) == pytest.approx(900.)
    assert material.provenance["records"][0]["raw_record"] == k
    assert material.provenance["records"][0]["averaged_repeats"]
    with pytest.raises(ValueError, match="measured"):
        material_from_records(dict(k, origin="calculated"), cp, 1000., density_source="test fixture")


def test_thin_conductive_backing_cooldown_energy(settings):
    # Synthetic regression fixture: preserve the thin backing and long cooling
    # steps that exposed energy drift, independently of demonstration inputs.
    materials = [
        analytic_material("insulation", rho=144, k=.045, k_slope=.00018,
                          cp=800, cp_slope=.45, reference=298.15),
        analytic_material("adhesive", rho=1100, k=.2, k_slope=.0001,
                          cp=1100, cp_slope=.4, reference=298.15),
        analytic_material("backing", rho=2700, k=120, k_slope=-.02,
                          cp=900, cp_slope=.2, reference=298.15),
    ]
    model = Enthalpy1D(materials, [.01082666015625, .0005, .0015], [80, 12, 16],
                       solver_settings=nonlinear_settings(settings))
    times = np.r_[np.linspace(0, 360, 361), np.linspace(360, 3600, 325)[1:],
                  np.linspace(3600, 20000, 329)[1:]]
    flux = np.where(times <= 180, 60000*np.sin(np.pi*times/180)**2, 0.)
    result = model.run(298.15, times, incident_flux=flux, ambient=298.15, emissivity=.8)
    history = result.history
    heat = np.diff(result.times)*np.asarray(history.heat_in)
    # Regression: norm(J*T) alone is over-permissive for a thin metal backing
    # and long cool-down steps, allowing a biased global energy drift.
    relative = np.max(np.abs(np.cumsum(heat)-(history.stored_energy[1:]-history.stored_energy[0])))/np.sum(np.abs(heat))
    assert relative < 2e-12
