"""Verify the radiating six-layer TPS stack with properties fixed at 25 C.

Run: python -m workflows.verification.verify_nonlinear [--backend scipy]
Only T^4 surface radiation is nonlinear in this runnable example.
Analytical temperature-dependent helpers are retained for the separate
exact/manufactured/adjoint test harness, not the stack demonstration.
"""
import argparse
import json
from cvae_tps.paths import ROOT

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from jax.experimental.sparse import BCOO

from cvae_tps.thermal.materials import analytic_material
from cvae_tps.thermal.enthalpy1d import Enthalpy1D, Load, net_surface_flux, STEFAN_BOLTZMANN
from cvae_tps.thermal.solver import newton_raphson_solve, LinearSolvers


def nonlinear_settings(settings):
    return {**settings, "nonlinear": {"max_iter": 30, "threshold": 1e-13, "atol": 1e-13,
                                      "roundoff_factor": 1., "line_search": True}}


def kirchhoff_case(settings, elements=30):
    material = analytic_material()
    model = Enthalpy1D([material], [1.], [elements], hot_face="prescribed", back_face="prescribed",
                       solver_settings=nonlinear_settings(settings))
    x = model.coordinates(model.design)
    # K(T) = u + .005 uÂ², u=T-300. Steady K is linear in x.
    transform = (50 + .005*50**2)*(1-x)
    exact = 300 + 2*transform/(1+jnp.sqrt(1+.02*transform))
    design = model.design._replace(enthalpy_scale=jnp.zeros(1))
    boundary = jnp.array([350., 300.])
    initial = 350.-50*x
    load = Load(jnp.zeros(len(x)), 0., 300., 0.)
    free = jax.jit(lambda: newton_raphson_solve(model, initial[model.free], initial, 1., boundary, load, design))()
    solved = model.expand(free, boundary)
    return model, solved, exact


def manufactured_case(settings, elements, steps, final_time=.2):
    material = analytic_material()
    def exact(x, t):
        return 310+5*t+10*jnp.exp(-t)*jnp.sin(jnp.pi*x)
    def source(x, t):
        u = exact(x, t)
        tt = 5-10*jnp.exp(-t)*jnp.sin(jnp.pi*x)
        tx = 10*jnp.exp(-t)*jnp.pi*jnp.cos(jnp.pi*x)
        txx = -10*jnp.exp(-t)*jnp.pi**2*jnp.sin(jnp.pi*x)
        # Independently derived rho cp(T) T_t - k'(T) T_xÂ² - k(T) T_xx.
        return (1+.002*(u-300))*tt - .01*tx**2 - (1+.01*(u-300))*txx
    model = Enthalpy1D([material], [1.], [elements], hot_face="prescribed", back_face="prescribed",
                       source=source, solver_settings=nonlinear_settings(settings))
    x = model.coordinates(model.design)
    result = model.run(exact(x, 0.), np.linspace(0, final_time, steps+1),
                       hot_temperature=lambda t: 310+5*t, back_temperature=lambda t: 310+5*t)
    # Compare the actual piecewise linear FE function, not just its nodes.
    dense = np.linspace(0, 1, 4001)
    numerical = np.interp(dense, x, result.temperature[-1])
    error = np.sqrt(np.trapezoid((numerical-np.asarray(exact(dense, final_time)))**2, dense))
    return model, result, float(error)


class LumpedBody:
    """One unknown, unit-area lumped calorimeter using the shared Newton loop."""
    def __init__(self, material, areal_mass, settings):
        self.material, self.mass = material, areal_mass
        self.solver_settings = nonlinear_settings(settings)

    def get_residual_and_tangent_stiffness(self, x, previous, dt, flux, ambient, emissivity):
        def residual(t):
            return self.mass*(self.material.enthalpy(t)-self.material.enthalpy(previous)) - dt*net_surface_flux(t, flux, ambient, emissivity)
        r = residual(x)
        jac = jax.jacfwd(residual)(x)
        return r, BCOO((jac.ravel(), jnp.array([[0, 0]])), shape=(1, 1))

    def is_admissible(self, x, *args):
        lo, hi = self.material.bounds
        return jnp.all((x >= lo) & (x <= hi))

    def run(self, times, incident, ambient=300., emissivity=.8, initial=300.):
        @jax.jit
        def integrate():
            def step(previous, values):
                dt, flux = values
                t = newton_raphson_solve(self, previous, previous, dt, flux, ambient, emissivity)
                return t, t[0]
            _, temperatures = jax.lax.scan(step, jnp.array([initial]), (jnp.diff(times), incident[1:]))
            return jnp.r_[initial, temperatures]
        return integrate()


def radiation_case(settings, steps):
    material = analytic_material(rho=1000, k=10., k_slope=.001, cp=800., cp_slope=.4)
    mass, end = 2., 100.
    times = np.linspace(0, end, steps+1)
    flux = lambda t: 12000*np.exp(-((t-25)/12)**2)
    body = LumpedBody(material, mass, settings)
    numerical = body.run(jnp.asarray(times), jnp.asarray(flux(times)))
    def rhs(t, y):
        # Independent scalar ODE, no FE or solver material evaluation used.
        return (flux(t) - .8*STEFAN_BOLTZMANN*(y**4-300.**4))/(mass*(800+.4*(y-300)))
    reference = solve_ivp(rhs, (0, end), [300.], method="DOP853", rtol=2e-13,
                          atol=2e-12, t_eval=times, max_step=.25)
    assert reference.success
    return times, np.asarray(numerical), reference.y[0], float(np.max(np.abs(numerical-reference.y[0])))


def gradient_case(settings, checkpoint_steps=4):
    materials = [analytic_material("A"), analytic_material("B", rho=1.5, k=.8, k_slope=.005)]
    model = Enthalpy1D(materials, [.3, .2], [5, 4], checkpoint_steps=checkpoint_steps,
                       solver_settings=nonlinear_settings(settings))
    times = jnp.linspace(0, .1, 21)
    def objective(parameters):
        design = model.design._replace(thickness=parameters[:2], conductivity_scale=parameters[2:4],
                                        enthalpy_scale=parameters[4:6])
        history = model.integrate(jnp.full(10, 300.), times, jnp.zeros((21, 0)),
                                  jnp.full(21, 30.), jnp.full(21, 300.), .8, design)
        # Smooth bondline temperature functional; max objectives are nonsmooth at ties.
        return history.temperature[-1, 5] + .1*jnp.mean(history.temperature[:, 5])
    objective = jax.jit(objective)
    parameters = jnp.array([.3, .2, 1., 1., 1., 1.])
    gradient = np.asarray(jax.jit(jax.grad(objective))(parameters))
    fd = []
    for i, p in enumerate(parameters):
        step = 2e-4*float(p)
        direction = jnp.zeros(6).at[i].set(step)
        fd.append(float((objective(parameters+direction)-objective(parameters-direction))/(2*step)))
    return gradient, np.array(fd)


def convergence_studies(settings):
    space_sizes = [10, 20, 40]
    space = [manufactured_case(settings, n, 2000)[2] for n in space_sizes]
    time_steps = [10, 20, 40]
    temporal = [manufactured_case(settings, 320, n)[2] for n in time_steps]
    radiation = [radiation_case(settings, n)[3] for n in [100, 200, 400]]
    def study(sizes, errors):
        return dict(resolution=sizes, error=errors, slopes=list(np.log2(np.array(errors[:-1])/errors[1:])))
    return {"space": study(space_sizes, space), "time": study(time_steps, temporal),
            "radiation": study([100, 200, 400], radiation)}


def stack_fv_reference(times, refinement):
    """Independent constant-property FV + adaptive BDF radiation reference.

    Cell capacities and harmonic face conductances are assembled in NumPy.
    The massless exposed-face temperature solves its own conduction/radiation
    balance; it is not approximated by the first cell-centre temperature.
    No JAX assembly, Newton loop, or BE time stepper is used here.
    """
    from scipy.sparse import diags
    from workflows.verification.verify_linear import fixed_stack
    from workflows.thermal.thermal_response import ELEMENTS, INITIAL_K, AMBIENT_K, EMISSIVITY, absorbed_flux
    _, layers = fixed_stack(ELEMENTS*refinement)
    widths = np.concatenate([np.full(l.elements, l.thickness/l.elements) for l in layers])
    k = np.concatenate([np.full(l.elements, l.conductivity) for l in layers])
    capacity = np.concatenate([np.full(l.elements, l.density*l.heat_capacity) for l in layers])*widths
    x = np.cumsum(widths)-widths/2
    conductance = 1/(widths[:-1]/(2*k[:-1])+widths[1:]/(2*k[1:]))
    diagonal = -(np.r_[conductance, 0.]+np.r_[0., conductance])/capacity
    matrix = diags((conductance/capacity[1:], diagonal, conductance/capacity[:-1]),
                   (-1, 0, 1), format="csc")
    face_conductance = 2*k[0]/widths[0]
    def surface(time, cell_temperature):
        incident = float(absorbed_flux(np.asarray(time)))
        temperature = cell_temperature
        for _ in range(12):
            radiation = EMISSIVITY*STEFAN_BOLTZMANN*(temperature**4-AMBIENT_K**4)
            derivative = 4*EMISSIVITY*STEFAN_BOLTZMANN*temperature**3
            residual = face_conductance*(temperature-cell_temperature)-incident+radiation
            correction = residual/(face_conductance+derivative)
            temperature -= correction
            if abs(correction) < 1e-11:
                break
        else:
            raise RuntimeError("Independent FV surface balance did not converge")
        return temperature, 4*EMISSIVITY*STEFAN_BOLTZMANN*temperature**3
    def rhs(time, temperature):
        exposed, _ = surface(time, temperature[0])
        rate = matrix @ (temperature-INITIAL_K)
        rate[0] += face_conductance*(exposed-temperature[0])/capacity[0]
        return rate
    def jacobian(time, temperature):
        _, derivative = surface(time, temperature[0])
        extra = np.zeros(len(x))
        extra[0] = -face_conductance*derivative/(face_conductance+derivative)/capacity[0]
        return matrix+diags(extra, format="csc")
    solution = solve_ivp(rhs, (times[0], times[-1]), np.full(len(x), INITIAL_K),
                         method="BDF", jac=jacobian, rtol=1e-10, atol=1e-10,
                         max_step=2., t_eval=times)
    if not solution.success:
        raise RuntimeError(solution.message)
    return x, widths, solution.y.T


def stack_studies(settings):
    from scipy.optimize import brentq
    from workflows.verification.verify_linear import fixed_stack, study
    from workflows.thermal.thermal_response import (THICKNESSES, ELEMENTS, INITIAL_K, AMBIENT_K,
                                    EMISSIVITY, PULSE_DURATION, FINAL_TIME, absorbed_flux)
    materials, layers = fixed_stack()
    times = np.r_[np.linspace(0, PULSE_DURATION, 181), np.linspace(PULSE_DURATION, FINAL_TIME, 205)[1:]]
    print("Computing independent nonlinear FV/BDF references...", flush=True)
    coarse_x, _, coarse = stack_fv_reference(times, 4)
    ref_x, widths, reference = stack_fv_reference(times, 8)
    reference_change = float(np.max(np.abs(coarse[-1]-np.interp(coarse_x, ref_x, reference[-1]))))
    errors, spacings = [], []
    for factor in (1, 2, 4):
        # 4/2/1 s heating and 20/10/5 s cooling; identical fixed spatial mesh.
        sample = np.r_[np.linspace(0, PULSE_DURATION, 45*factor+1),
                       np.linspace(PULSE_DURATION, FINAL_TIME, 51*factor+1)[1:]]
        model = Enthalpy1D(materials, THICKNESSES, ELEMENTS, solver_settings=nonlinear_settings(settings))
        result = model.run(INITIAL_K, sample, incident_flux=absorbed_flux(sample),
                           ambient=AMBIENT_K, emissivity=EMISSIVITY)
        difference = np.interp(ref_x, model.mesh.coords, result.temperature[-1])-reference[-1]
        errors.append(float(np.sqrt(np.sum(widths*difference**2)/THICKNESSES.sum())))
        spacings.append(4./factor)
    temporal = study(spacings, errors, 1)
    if not np.all(np.abs(np.array(temporal["slopes"])-1) < .3):
        raise AssertionError(f"Unexpected time convergence: {temporal}")
    if reference_change > .02 or reference_change > min(errors)/5:
        raise AssertionError(f"Independent FV reference not resolved: {reference_change:g} K")
    # Exact radiative steady solution: q = (Ts-Tback)/R + eps*sigma*(Ts^4-Tamb^4).
    resistance = np.r_[0., np.cumsum(np.asarray(model.mesh.lengths/model.mesh.conductivity))]
    incident = 2000.
    hot = brentq(lambda t: (t-INITIAL_K)/resistance[-1] +
                 EMISSIVITY*STEFAN_BOLTZMANN*(t**4-AMBIENT_K**4)-incident, INITIAL_K, 1000., xtol=1e-12)
    exact = hot-(hot-INITIAL_K)*resistance/resistance[-1]
    steady = Enthalpy1D(materials, THICKNESSES, ELEMENTS, back_face="prescribed",
                        solver_settings=nonlinear_settings(settings))
    equilibrium = steady.run(exact, [0, 1, 10], incident_flux=incident, ambient=AMBIENT_K,
                             emissivity=EMISSIVITY, back_temperature=INITIAL_K)
    steady_error = float(np.max(np.abs(equilibrium.temperature[-1]-exact)))
    if steady_error > 1e-9:
        raise AssertionError(f"Exact radiative steady-state check failed: {steady_error:g}")
    report = {"case": "nonlinear radiation, fixed-property TPS", "initial_K": INITIAL_K,
              "back_face": "adiabatic", "ambient_K": AMBIENT_K, "emissivity": EMISSIVITY,
              "pulse": "60000 W/m2 absorbed sin^2 pulse, duration 180 s", "final_time_s": FINAL_TIME,
              "studies": {"time": temporal}, "reference": "Independent FV with adaptive BDF, 8x base mesh",
              "reference_refinement_max_change_K": reference_change, "steady_max_error_K": steady_error,
              "range_audit": result.range_audit}
    return report, model, result, ref_x, reference[-1]


def main():
    from workflows.verification.verify_linear import render_saved, write_outputs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("petsc", "scipy"), default="petsc")
    parser.add_argument("--output", type=Path)
    from cvae_tps.paths import output_directory

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-plots", action="store_true")
    modes.add_argument("--from-results", type=Path, help="Regenerate figures from a verification run")
    args = parser.parse_args()
    args.output = output_directory(args.output, "verification/nonlinear")
    if args.from_results:
        render_saved(args.from_results, args.output)
        return
    settings = {"linear": {"solver": LinearSolvers.PETSC if args.backend == "petsc" else LinearSolvers.SCIPY_SPARSE}}
    report, model, result, x, reference = stack_studies(settings)
    report["backend"] = args.backend
    write_outputs(report, model, result, x, reference, args.output, plots=not args.no_plots)


if __name__ == "__main__":
    main()
