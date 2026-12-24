"""Verify linear conduction in the six-layer TPS stack, fixed at 25 C.

Run: python -m workflows.verification.verify_linear [--backend scipy]
PETSc is the default. The analytical helpers also serve the exact-solution
test harness; those canonical tests retain their deliberately simple geometry.
"""

import argparse
import json
from cvae_tps.paths import ROOT

from pathlib import Path
import numpy as np
from scipy.special import erfc
from scipy.linalg import eigh_tridiagonal

from cvae_tps.thermal.mesher import Layer
from cvae_tps.thermal.thermal1d import Thermal1D
from cvae_tps.thermal.solver import LinearSolvers
from workflows.thermal.thermal_response import make_materials, THICKNESSES, ELEMENTS, INITIAL_K


def semi_infinite(x, t, alpha=1., initial=0., surface=1.):
    return initial + (surface - initial) * erfc(np.asarray(x) / (2 * np.sqrt(alpha * t)))


def slab_series(x, t, length=1., alpha=1., back_face="adiabatic", terms=500):
    """Unit surface step from zero; insulated or zero-temperature back face."""
    x = np.asarray(x)
    if back_face == "adiabatic":
        mu = (np.arange(terms) + .5) * np.pi
        steady = np.ones_like(x)
    elif back_face == "prescribed":
        mu = np.arange(1, terms + 1) * np.pi
        steady = 1 - x / length
    else:
        raise ValueError(back_face)
    return steady - np.sin(np.outer(x / length, mu)) @ (2 / mu * np.exp(-alpha * (mu / length)**2 * t))


def optical_coordinate(mesh):
    """Exact multilayer transform when sqrt(k*rho*cp) is equal in every layer.

    s=integral dx/sqrt(alpha) makes T_t=T_ss and preserves both interface
    temperature and heat flux. Thus the ordinary slab series is exact in s.
    """
    effusivity = np.array([np.sqrt(l.conductivity * l.density * l.heat_capacity) for l in mesh.layers])
    if not np.allclose(effusivity, effusivity[0], rtol=1e-13, atol=0):
        raise ValueError("Optical transform requires equal layer effusivities")
    return np.r_[0, np.cumsum(np.asarray(mesh.lengths * np.sqrt(mesh.capacity / mesh.conductivity)))]


def multilayer_fv_reference(layers, time, cells_per_layer=400):
    """Independent cell-centred finite-volume reference, exact in time.

    Harmonic interface conductance, diagonal cell heat capacities, and a
    symmetric tridiagonal eigensolve. Unit hot-face step, adiabatic back face.
    This does not call the JAX FE assembly or its time integrator.
    """
    widths = np.concatenate([np.full(cells_per_layer, l.thickness / cells_per_layer) for l in layers])
    k = np.concatenate([np.full(cells_per_layer, l.conductivity) for l in layers])
    capacity = np.concatenate([np.full(cells_per_layer, l.density * l.heat_capacity) for l in layers]) * widths
    centers = np.cumsum(widths) - widths / 2
    conductance = 1 / (widths[:-1] / (2*k[:-1]) + widths[1:] / (2*k[1:]))
    diagonal = np.r_[conductance, 0.] + np.r_[0., conductance]
    diagonal[0] += 2*k[0] / widths[0]
    root_capacity = np.sqrt(capacity)
    values, vectors = eigh_tridiagonal(diagonal / capacity,
                                      -conductance / (root_capacity[:-1] * root_capacity[1:]),
                                      select="v", select_range=(0., 50./time),
                                      lapack_driver="stebz", tol=1e-14)
    # Only decaying modes larger than exp(-50) matter. Explicit bisection
    # tolerance resolves the slow modes despite the thin metal's fast modes.
    deficit = (vectors @ (np.exp(-values * time) * (vectors.T @ root_capacity))) / root_capacity
    return centers, 1 - deficit


def l2_error(mesh, numerical, exact):
    """Integrated piecewise-linear error, normalized by stack thickness."""
    error = np.asarray(numerical) - np.asarray(exact)
    integral = np.sum(np.asarray(mesh.lengths) / 3 * (error[:-1]**2 + error[:-1]*error[1:] + error[1:]**2))
    return float(np.sqrt(integral / float(mesh.coords[-1])))


def convergence_studies(settings):
    studies = {}
    # Smooth exact initial data from the surface-step solution avoids CN's
    # startup oscillations and isolates spatial error from the t=0 singularity.
    hs, errors = [], []
    for n in (10, 20, 40, 80):
        model = Thermal1D([Layer(1, 1, 1, 1, n)], theta=.5, solver_settings=settings)
        x = np.asarray(model.mesh.coords)
        result = model.run(slab_series(x, .05), np.linspace(.05, .2, 301), 1)
        hs.append(1/n)
        errors.append(l2_error(model.mesh, result.temperature[-1], slab_series(x, .2)))
    studies["space"] = {"spacing": hs, "error": errors, "expected_order": 2}
    for theta, name, start in ((1., "backward_euler", 0.), (.5, "crank_nicolson", .05)):
        steps, errors = [], []
        for count in (20, 40, 80, 160):
            model = Thermal1D([Layer(1, 1, 1, 1, 800)], theta=theta, solver_settings=settings)
            x = np.asarray(model.mesh.coords)
            initial = 0. if start == 0 else slab_series(x, start)
            result = model.run(initial, np.linspace(start, .2, count + 1), 1)
            steps.append((.2-start)/count)
            errors.append(l2_error(model.mesh, result.temperature[-1], slab_series(x, .2)))
        studies[name] = {"spacing": steps, "error": errors, "expected_order": 1 if theta == 1 else 2}
    for study in studies.values():
        study["slopes"] = (np.log(np.array(study["error"][:-1]) / study["error"][1:]) /
                           np.log(np.array(study["spacing"][:-1]) / study["spacing"][1:])).tolist()
    return studies


def fixed_stack(elements=ELEMENTS):
    """The coated six-layer geometry; every property is frozen at 298.15 K."""
    materials = [m.frozen_at(INITIAL_K) for m in make_materials()]
    layers = [Layer(length, float(m.conductivity(INITIAL_K)), m.density,
                    float(m.enthalpy.derivative()(INITIAL_K)), int(n), m.name)
              for m, length, n in zip(materials, THICKNESSES, elements)]
    return materials, layers


def study(spacing, errors, order):
    return {"spacing": list(spacing), "error_K": list(errors), "expected_order": order,
            "slopes": (np.log(np.array(errors[:-1]) / errors[1:]) /
                       np.log(np.array(spacing[:-1]) / spacing[1:])).tolist()}


def energy_audit(result):
    """Cumulative balance normalized by total absolute boundary energy transfer."""
    history = getattr(result, "history", result)
    net = np.diff(result.times) * (np.asarray(history.heat_in) - history.heat_out)
    scale = float(np.sum(np.abs(net)))
    error = np.abs(np.cumsum(net) - np.asarray(history.stored_energy[1:] - history.stored_energy[0])) / scale
    if error.max() > 1e-10:
        raise AssertionError(f"Energy balance failed: {error.max():g}")
    return error


def write_outputs(report, model, result, reference_x, reference_temperature, output, *, plots=True):
    """Shared plots for the two fixed-property verification examples."""
    from dataclasses import asdict
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    materials, layers = fixed_stack([layer.elements for layer in model.mesh.layers])
    report.update(properties="fixed at 25 C", layers=[asdict(layer) for layer in layers])
    offsets = np.r_[0, np.cumsum([l.elements for l in layers])]
    audit = []
    for i, material in enumerate(materials):
        values = np.asarray(result.temperature)[:, offsets[i]:offsets[i+1]+1]
        lo, hi = material.bounds
        if values.min() < lo or values.max() > hi or not np.all(np.isfinite(values)):
            raise AssertionError(f"Property range exceeded: {material.name}")
        audit.append(dict(material=material.name, min_K=float(values.min()), max_K=float(values.max()),
                          supported_min_K=lo, supported_max_K=hi, within_range=True))
    report["range_audit"] = audit
    errors = energy_audit(result)
    report["max_relative_cumulative_energy_error"] = float(errors.max())
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(output / "history.npz", times_s=result.times, x_m=model.mesh.coords,
                        temperature_K=result.temperature, reference_x_m=reference_x,
                        reference_final_K=reference_temperature, relative_energy_imbalance=errors)
    print(json.dumps(report, indent=2), flush=True)
    if not plots:
        return
    output = output / "figures"
    output.mkdir(exist_ok=True)
    render(report, np.asarray(result.times), np.asarray(model.mesh.coords), np.asarray(result.temperature),
           reference_x, reference_temperature, errors, output)


def render(report, times, coordinates, temperature, reference_x, reference_temperature, errors, output):
    from cvae_tps.plotting import plt, save_figure
    from cvae_tps.thermal.visualization import plot_temperature_strip

    fig, axes = plt.subplots(1, len(report["studies"]), figsize=(6*len(report["studies"]), 4.2), squeeze=False)
    for ax, (name, data) in zip(axes[0], report["studies"].items()):
        spacing, error = np.array(data["spacing"]), np.array(data["error_K"])
        ax.loglog(spacing, error, "o-", label="Error against reference")
        ax.loglog(spacing, error[0]*(spacing/spacing[0])**data["expected_order"], "--",
                  label=f"Order {data['expected_order']}")
        ax.set(xlabel="Insulation element size [m]" if name == "space" else "Time step [s]",
               ylabel=r"Spatial RMS error [K]")
        ax.grid(which="both", alpha=.2)
        ax.legend()
    save_figure(fig, output / "convergence")
    fig.savefig(output / "convergence.png", dpi=300)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    axes[0].plot(coordinates*1000, temperature[-1]-273.15,
                 label="JAX finite elements")
    axes[0].plot(reference_x*1000, reference_temperature-273.15, "--", label="Independent reference")
    axes[0].set(xlabel="Through-thickness coordinate [mm]", ylabel=r"Temperature [$^\circ$C]")
    axes[0].legend()
    axes[1].semilogy(times[1:], np.maximum(errors, np.finfo(float).eps))
    axes[1].set(xlabel="Time [s]", ylabel="Relative cumulative\nenergy imbalance")
    save_figure(fig, output / "reference_and_energy")
    fig.savefig(output / "reference_and_energy.png", dpi=300)
    plt.close(fig)
    from types import SimpleNamespace
    from workflows.thermal.thermal_response import LAYER_LABELS
    mesh = SimpleNamespace(coords=coordinates, layers=[SimpleNamespace(thickness=l["thickness"],
                           name=f"{label}\n{l['thickness']*1000:g} mm") for l, label in zip(report["layers"], LAYER_LABELS)])
    fig = plot_temperature_strip(mesh, temperature[-1], time=float(times[-1]))
    fig.set_size_inches(11, 4.5)
    fig.axes[0].set_title(f"Temperature at t = {float(times[-1]):g} s", pad=80)
    save_figure(fig, output / "temperature_strip")
    fig.savefig(output / "temperature_strip.png", dpi=300)
    plt.close(fig)


def render_saved(results, output):
    report = json.loads((results / "verification.json").read_text(encoding="utf-8"))
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(results / "history.npz", allow_pickle=False) as saved:
        arguments = [saved[key] for key in ("times_s", "x_m", "temperature_K", "reference_x_m", "reference_final_K")]
        if "relative_energy_imbalance" not in saved:
            raise ValueError("This saved history lacks the energy curve. Generate a new verification history.")
        render(report, *arguments, saved["relative_energy_imbalance"], figures)


def stack_studies(settings):
    """Dimensional stack versus an independent FV eigensolution (exact in time).

    Start at 25 C, step the exposed face to 200 C, and insulate the rear.
    CN starts from the smooth reference at 100 s to isolate space error from
    the surface step's startup singularity; BE starts at 0 to test time error.
    """
    _, layers = fixed_stack()
    end, surface = 1200., 473.15
    print("Computing independent linear references...", flush=True)
    coarse_x, coarse = multilayer_fv_reference(layers, end, 300)
    ref_x, ref = multilayer_fv_reference(layers, end, 600)
    reference = INITIAL_K + (surface-INITIAL_K)*ref
    reference_change = float(np.max(np.abs(coarse-np.interp(coarse_x, ref_x, ref))) * (surface-INITIAL_K))
    start = 100.
    initial_x, initial_reference = multilayer_fv_reference(layers, start, 600)
    initial_reference = INITIAL_K + (surface-INITIAL_K)*initial_reference
    def error(model, result):
        difference = np.interp(ref_x, model.mesh.coords, result.temperature[-1]) - reference
        # Every layer's physical width weights its contribution, not node count.
        widths = np.repeat(THICKNESSES/600, 600)
        return float(np.sqrt(np.sum(widths*difference**2)/THICKNESSES.sum()))
    space_errors, spacings = [], []
    for factor in (1, 2, 4):
        _, refined = fixed_stack(np.array([2, 15, 2, 3, 2, 2])*factor)
        model = Thermal1D(refined, theta=.5, solver_settings=settings)
        initial = np.interp(model.mesh.coords, np.r_[0., initial_x, THICKNESSES.sum()],
                            np.r_[surface, initial_reference, initial_reference[-1]])
        result = model.run(initial, np.linspace(start, end, 2201), surface)
        space_errors.append(error(model, result))
        spacings.append(THICKNESSES[1]/refined[1].elements)
    time_errors, steps = [], []
    for count in (20, 40, 80):
        _, refined = fixed_stack(ELEMENTS*2)
        model = Thermal1D(refined, solver_settings=settings)
        result = model.run(INITIAL_K, np.linspace(0, end, count+1), surface)
        time_errors.append(error(model, result))
        steps.append(end/count)
    studies = {"space": study(spacings, space_errors, 2), "time": study(steps, time_errors, 1)}
    for data in studies.values():
        if not np.all(np.abs(np.array(data["slopes"])-data["expected_order"]) < .3):
            raise AssertionError(f"Unexpected convergence: {data}")
    model = Thermal1D(layers, solver_settings=settings)
    result = model.run(INITIAL_K, np.linspace(0, end, 1201), surface)
    # Exact steady solution for this same stack with prescribed end temperatures.
    steady = Thermal1D(layers, back_face="prescribed", solver_settings=settings)
    resistance = np.r_[0, np.cumsum(np.asarray(steady.mesh.lengths/steady.mesh.conductivity))]
    exact = surface-(surface-INITIAL_K)*resistance/resistance[-1]
    equilibrium = steady.run(exact, [0, 1, 10], surface, INITIAL_K)
    steady_error = float(np.max(np.abs(equilibrium.temperature[-1]-exact)))
    if steady_error > 1e-9 or reference_change > .002:
        raise AssertionError("Steady solution or independent reference refinement failed")
    report = {"case": "linear fixed-property TPS", "initial_K": INITIAL_K, "surface_K": surface,
              "back_face": "adiabatic", "final_time_s": end, "studies": studies,
              "space_study_initial_time_s": start,
              "reference": "Cell-centred FV eigensolution, exact in time; 600 cells per layer",
              "reference_refinement_max_change_K": reference_change, "steady_max_error_K": steady_error}
    return report, model, result, ref_x, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("petsc", "scipy"), default="petsc")
    parser.add_argument("--output", type=Path)
    from cvae_tps.paths import output_directory

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-plots", action="store_true")
    modes.add_argument("--from-results", type=Path, help="Regenerate figures from a verification run")
    args = parser.parse_args()
    args.output = output_directory(args.output, "verification/linear")
    if args.from_results:
        render_saved(args.from_results, args.output)
        return
    settings = {"linear": {"solver": LinearSolvers.PETSC if args.backend == "petsc" else LinearSolvers.SCIPY_SPARSE},
                "nonlinear": {"max_iter": 1}}
    report, model, result, x, reference = stack_studies(settings)
    report["backend"] = args.backend
    write_outputs(report, model, result, x, reference, args.output, plots=not args.no_plots)


if __name__ == "__main__":
    main()
