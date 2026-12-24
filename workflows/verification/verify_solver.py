"""Reproduce the solver verification figures and supporting CSV data.

Run from the repository root with ``python -m workflows.verification.verify_solver``.
Requires the project plot dependencies and LaTeX/dvipng, as for the other figures.
Detailed diagnostics are stored with the convergence results.
"""

import argparse
import csv
from cvae_tps.paths import ROOT

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


from workflows.verification.verify_linear import energy_audit
from workflows.verification.verify_nonlinear import manufactured_case, nonlinear_settings, radiation_case
from cvae_tps.cvae.persistence import load_model, sha256
from cvae_tps.thermal.cvae_enthalpy import CVAEDesign, CVAEEnthalpy1D
from cvae_tps.thermal.enthalpy1d import EnthalpyResult
from cvae_tps.thermal.solver import LinearSolvers


MATERIAL_IDS = ("myers2000_li900", "myers2000_ti64")
THICKNESS = np.array([.015, .0015])
ELEMENTS = (16, 6)
INITIAL_K = 298.15
EMISSIVITY = .85
PEAK_FLUX = 30_000.
PULSE_END = 120.
FINAL_TIME = 360.
CVAE_DT = 2.
QUADRATURE_ORDERS = (32, 64, 128)
HEAT_CONDUCTION = "Exact-solution heat conduction benchmark"
RADIATION = "Uniform-temperature radiation benchmark"


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, refinement, quadrature, audits):
    rows = [dict(study=row["study"], metric=f"Estimated {row['refined_variable']} error fraction",
                 value=row["estimated_error_fraction"], units="dimensionless")
            for row in refinement]
    rows.append(dict(study="CVAE energy balance", metric="Maximum normalized cumulative energy imbalance",
                     value=max(row["normalized_cumulative_energy_imbalance"] for row in audits),
                     units="dimensionless"))
    for layer, material in sorted({(row["layer"], row["material"]) for row in audits}):
        cases = [row for row in audits if row["layer"] == layer]
        rows.extend([dict(study=material, metric="Minimum temperature across verified cases",
                          value=min(row["min_K"] for row in cases), units="K"),
                     dict(study=material, metric="Maximum temperature across verified cases",
                          value=max(row["max_K"] for row in cases), units="K")])

    metrics = [("Time-averaged rear temperature", "time_averaged_rear_temperature_K", "K"),
               ("Latent-only directional derivative", "latent_only_derivative_K", "K"),
               ("Thickness-only directional derivative", "thickness_only_derivative_K", "K"),
               ("Combined directional derivative", "combined_derivative_K", "K"),
               ("Absolute response difference vs. 128 points", "absolute_response_change_vs_128_K", "K"),
               ("Relative gradient difference vs. 128 points", "relative_gradient_change_vs_128", "dimensionless")]
    rows.extend(dict(study="Enthalpy quadrature", metric=metric, value=row[key], units=units,
                     quadrature_points=row["quadrature_points"])
                for row in quadrature for metric, key, units in metrics)
    write_csv(path, rows)


def check(name, measured, limit, *, lower_bound=False):
    passed = np.isfinite(measured) and (measured >= limit if lower_bound else measured <= limit)
    return dict(check=name, measured=measured, limit=limit,
                comparison=">=" if lower_bound else "<=", status="pass" if passed else "fail")


def convergence_rows(case, sizes, errors, resolutions, expected_order, **fixed):
    order = np.polyfit(np.log(sizes), np.log(errors), 1)[0]
    paired_orders = np.log(errors[:-1] / errors[1:]) / np.log(sizes[:-1] / sizes[1:])
    return [dict(case=case, size=size, error=error, resolution=resolution, fit_order=order,
                 order_from_previous=paired_orders[i - 1] if i else "",
                 reference_order=expected_order, **fixed)
            for i, (size, error, resolution) in enumerate(zip(sizes, errors, resolutions))]


def convergence_studies(settings):
    final_time = .2
    grid = np.linspace(0., 1., 4001)

    def manufacture(elements, steps):
        model, result, error = manufactured_case(settings, elements, steps, final_time)
        profile = np.interp(grid, model.coordinates(model.design), result.temperature[-1])
        return error, profile

    def field_difference(first, second):
        return np.sqrt(np.trapezoid((first - second)**2, grid))

    print(f"Computing spatial refinement for the {HEAT_CONDUCTION.lower()}...", flush=True)
    elements = np.array([10, 20, 40, 80])
    fixed_steps = 8000
    space = [manufacture(n, fixed_steps) for n in elements]
    space_errors = np.array([item[0] for item in space])
    spatial_rows = convergence_rows(HEAT_CONDUCTION, 1. / elements, space_errors, elements, 2,
                                    fixed_time_step_s=final_time / fixed_steps)
    for row in spatial_rows:
        row["reference_error"] = .6 * space_errors[0] * (row["size"] * elements[0])**2
    spatial_refined = manufacture(elements[-1], fixed_steps * 2)
    time_change = field_difference(space[-1][1], spatial_refined[1])

    print("Computing time refinement for both benchmarks...", flush=True)
    steps = np.array([10, 20, 40, 80, 160])
    fixed_elements = 1000
    temporal = [manufacture(fixed_elements, n) for n in steps]
    # Spatial RMS on the unit-length slab equals the numerical L2 value in kelvin.
    temporal_errors = np.array([item[0] for item in temporal])
    temporal_rows = convergence_rows(HEAT_CONDUCTION, final_time / steps, temporal_errors, steps, 1,
                                      fixed_elements=fixed_elements, error_norm="final spatial RMS")
    temporal_refined = manufacture(fixed_elements * 2, steps[-1])
    space_change = field_difference(temporal[-1][1], temporal_refined[1])

    radiation_steps = np.array([100, 200, 400, 800, 1600])
    radiation = [radiation_case(settings, n) for n in radiation_steps]
    radiation_dt = np.array([case[0][1] - case[0][0] for case in radiation])
    radiation_errors = np.array([case[3] for case in radiation])
    radiation_rows = convergence_rows(RADIATION, radiation_dt, radiation_errors,
                                       radiation_steps, 1, error_norm="maximum over sampled times")
    for row in temporal_rows + radiation_rows:
        row["reference_error"] = .8 * row["size"]

    refinement = [
        dict(study="spatial convergence", refined_variable="time step", fixed_resolution=elements[-1],
             base_resolution=fixed_steps, refined_resolution=2 * fixed_steps,
             base_error=space_errors[-1], refined_error=spatial_refined[0],
             final_profile_difference=time_change, estimated_error_fraction=2 * time_change / space_errors[-1]),
        dict(study="temporal convergence", refined_variable="element size", fixed_resolution=steps[-1],
             base_resolution=fixed_elements, refined_resolution=2 * fixed_elements,
             base_error=temporal_errors[-1], refined_error=temporal_refined[0],
             final_profile_difference=space_change, estimated_error_fraction=(4 / 3) * space_change / temporal_errors[-1]),
    ]
    checks = [check(f"{row['study']} nuisance-error fraction", row["estimated_error_fraction"], .03)
              for row in refinement]
    checks.extend(check(f"{rows[0]['case']} fit order error (expected {order})",
                        abs(rows[0]["fit_order"] - order), .1)
                  for rows, order in [(spatial_rows, 2), (temporal_rows, 1), (radiation_rows, 1)])
    return spatial_rows, temporal_rows + radiation_rows, refinement, checks


def sensitivity_directions():
    latent = np.array([.3, -.6, .4, -.4, .2, -.35, 0., 0.])
    thickness = np.array([0., 0., 0., 0., 0., 0., .9, -.4])
    latent /= np.linalg.norm(latent)
    thickness /= np.linalg.norm(thickness)
    return {"Latent only": latent, "Thickness only": thickness,
            "Combined": (latent + thickness) / np.sqrt(2.)}


def load_stack_data(checkpoint_directory):
    checkpoint = checkpoint_directory / "model.pt"
    decoder, weights, normalization, metadata = load_model(checkpoint)
    with (checkpoint_directory / "latent_coordinates.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["material_id"]: row for row in csv.DictReader(stream)}
    materials = [rows[material_id] for material_id in MATERIAL_IDS]
    latent = np.array([[float(row[f"xi_{j + 1}"]) for j in range(decoder.latent_dim)] for row in materials])
    bounds = np.array([[float(row["minimum_temperature_K"]), float(row["maximum_temperature_K"])]
                       for row in materials])
    provenance = dict(checkpoint=checkpoint.name, sha256=sha256(checkpoint),
                      seed=materials[0]["seed"], latent_dim=metadata["architecture"]["latent_dim"],
                      jax_version=jax.__version__)
    return (decoder, weights, normalization, latent, bounds), materials, provenance


def stack_response(model, times):
    flux = jnp.where(times < PULSE_END, PEAK_FLUX * jnp.sin(jnp.pi * times / PULSE_END)**2, 0.)
    ambient = jnp.full_like(times, INITIAL_K)
    initial = jnp.full(model.mesh.num_nodes, INITIAL_K)
    boundary = jnp.empty((times.size, 0))
    latent_shape = model.design.latent.shape
    latent_size = model.design.latent.size

    def design(p):
        return CVAEDesign(p[:latent_size].reshape(latent_shape), model.design.thickness * p[latent_size:])

    @jax.jit
    def response(p):
        history = model.integrate(initial, times, boundary, flux, ambient, EMISSIVITY, design(p))
        average = jnp.trapezoid(history.temperature[:, -1], times) / (times[-1] - times[0])
        return average, history

    return response, design, flux


def audited_case(model, design, times, history):
    ranges = model.audit_ranges(history.temperature)
    if not all(row["within_range"] for row in ranges):
        raise ValueError(f"Temperature outside the supported material intervals: {ranges}")
    energy = energy_audit(EnthalpyResult(times, history, ranges))
    return ranges, np.max(energy)


def cvae_studies(settings):
    data, materials, provenance = load_stack_data(ROOT / "artifacts" / "cvae")
    names = [material["material"] for material in materials]
    times = jnp.linspace(0., FINAL_TIME, round(FINAL_TIME / CVAE_DT) + 1)
    directions = sensitivity_directions()
    magnitudes = np.logspace(-1., -8., 15)
    components = [f"layer_{i + 1}_xi_{j + 1}" for i in range(2) for j in range(3)]
    components += ["layer_1_thickness_ratio", "layer_2_thickness_ratio"]
    scales = np.r_[np.ones(6), THICKNESS]
    p0 = jnp.r_[data[3].ravel(), jnp.ones(2)]
    direction_rows = [dict(direction=name, component=component, baseline=p0[i].item(),
                           scale_to_solver_units=scales[i], unit_vector_component=vector[i])
                      for name, vector in directions.items() for i, component in enumerate(components)]
    sensitivity, quadrature, case_audits, histories, checks = [], [], [], [], []
    gradients = {}

    def audit(model, candidate, history, order, *, direction="baseline", magnitude=0., side="baseline"):
        ranges, energy = audited_case(model, candidate, times, history)
        for row in ranges:
            case_audits.append(dict(quadrature_points=order, direction=direction, magnitude=magnitude,
                                    side=side, **row, thickness_m=float(candidate.thickness[row["layer"]]),
                                    normalized_cumulative_energy_imbalance=energy))
        return energy

    for order in QUADRATURE_ORDERS:
        print(f"Computing checkpointed CVAE response and gradient with {order} quadrature points...", flush=True)
        model = CVAEEnthalpy1D(*data, THICKNESS, ELEMENTS,
                               enthalpy_order=order, layer_names=names, solver_settings=settings)
        evaluate, to_design, flux = stack_response(model, times)
        (response, history), gradient = jax.jit(jax.value_and_grad(evaluate, has_aux=True))(p0)
        energy = audit(model, model.design, history, order)
        gradients[order] = np.asarray(gradient)
        quad_row = dict(quadrature_points=order, time_averaged_rear_temperature_K=float(response),
                        normalized_cumulative_energy_imbalance=energy)
        quad_row.update({f"d_response_d_{component}_K": float(value)
                         for component, value in zip(components, gradient)})
        quad_row.update({f"{name.lower().replace(' ', '_')}_derivative_K": float(gradient @ direction)
                         for name, direction in directions.items()})
        quadrature.append(quad_row)
        net_heat = np.asarray(history.heat_in - history.heat_out)
        cumulative = np.r_[0., np.cumsum(np.diff(times) * net_heat)]
        stored = np.asarray(history.stored_energy)
        step_net_flux = np.r_[np.nan, net_heat]
        temperature = np.asarray(history.temperature)
        for i, time in enumerate(np.asarray(times)):
            histories.append(dict(quadrature_points=order, time_s=time, incident_flux_W_m2=float(flux[i]),
                                  net_flux_W_m2=step_net_flux[i], surface_temperature_K=temperature[i, 0],
                                  interface_temperature_K=temperature[i, ELEMENTS[0]],
                                  rear_temperature_K=temperature[i, -1],
                                  cumulative_net_heat_J_m2=cumulative[i], stored_energy_J_m2=stored[i],
                                  cumulative_imbalance_J_m2=cumulative[i] - (stored[i] - stored[0])))
        if order != 64:
            continue
        for name, direction in directions.items():
            print(f"  Centered differences for {name.lower()}...", flush=True)
            derivative = float(gradient @ direction)
            checks.append(check(f"{name} adjoint magnitude (K)", abs(derivative), 1., lower_bound=True))
            for magnitude in magnitudes:
                row = dict(direction=name, magnitude=magnitude, adjoint_K=derivative,
                           baseline_response_K=float(response), status="pass", detail="")
                for sign, side in [(1., "plus"), (-1., "minus")]:
                    p = p0 + sign * magnitude * direction
                    candidate = to_design(p)
                    try:
                        if np.any(np.asarray(candidate.thickness) <= 0.):
                            raise ValueError("Nonpositive perturbed layer thickness")
                        value, trial = evaluate(p)
                        audit(model, candidate, trial, order, direction=name, magnitude=magnitude, side=side)
                        row[f"{side}_response_K"] = float(value)
                    except (ValueError, AssertionError, RuntimeError) as exc:
                        row["status"] = "fail"
                        row["detail"] += f"{side}: {exc}\n"
                if row["status"] == "pass":
                    fd = (row["plus_response_K"] - row["minus_response_K"]) / (2. * magnitude)
                    row.update(centered_FD_K=fd, relative_difference=abs(fd - derivative) / abs(derivative))
                sensitivity.append(row)

    reference_gradient = gradients[QUADRATURE_ORDERS[-1]]
    reference_response = quadrature[-1]["time_averaged_rear_temperature_K"]
    for row, order in zip(quadrature, QUADRATURE_ORDERS):
        delta = gradients[order] - reference_gradient
        row["absolute_response_change_vs_128_K"] = abs(row["time_averaged_rear_temperature_K"] - reference_response)
        row["relative_gradient_change_vs_128"] = np.linalg.norm(delta) / np.linalg.norm(reference_gradient)
        row["max_relative_direction_change_vs_128"] = max(
            abs(delta @ direction) / abs(reference_gradient @ direction) for direction in directions.values())
    for name in directions:
        rows = [row for row in sensitivity if row["direction"] == name and row["status"] == "pass"]
        checks.append(check(f"{name} feasible centered perturbation pairs", len(rows), len(magnitudes), lower_bound=True))
        checks.append(check(f"{name} best adjoint relative difference",
                            min((row["relative_difference"] for row in rows), default=np.inf), 1e-5))
    checks.append(check("maximum CVAE normalized cumulative energy imbalance",
                        max(row["normalized_cumulative_energy_imbalance"] for row in case_audits), 1e-10))
    checks.extend([check("maximum quadrature response change (K)",
                         max(row["absolute_response_change_vs_128_K"] for row in quadrature), 1e-6),
                   check("maximum quadrature relative gradient change",
                         max(row["relative_gradient_change_vs_128"] for row in quadrature), 1e-6)])
    provenance.update(initial_and_ambient_K=INITIAL_K, emissivity=EMISSIVITY,
                      peak_absorbed_flux_W_m2=PEAK_FLUX, pulse_duration_s=PULSE_END, final_time_s=FINAL_TIME,
                      time_step_s=CVAE_DT, layer_1_id=MATERIAL_IDS[0], layer_2_id=MATERIAL_IDS[1],
                      layer_1_elements=ELEMENTS[0], layer_2_elements=ELEMENTS[1], linear_backend="scipy_sparse")
    return sensitivity, quadrature, case_audits, histories, direction_rows, provenance, checks


def render_figures(output, spatial, temporal, sensitivity):
    import matplotlib as mpl
    from matplotlib.ticker import LogLocator, NullFormatter
    from matplotlib.transforms import Bbox
    from cvae_tps.plotting import plt

    style = {"font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
             "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#3F464C",
             "axes.linewidth": .65, "figure.constrained_layout.use": False,
             "grid.color": "#D7DDE2", "grid.linewidth": .45, "lines.linewidth": 1.15,
             "lines.markersize": 2.9, "savefig.bbox": None}
    series = [dict(color="#0072B2", marker="o", linestyle="-"),
              dict(color="#B94E00", marker="s", linestyle="--"),
              dict(color="#008361", marker="D", linestyle="-.")]
    reference = dict(color="#525B63", linestyle=(0, (1.6, 1.8)), linewidth=1.05)
    panels = []

    def axes(xlabel, ylabel):
        figure, ax = plt.subplots(figsize=(3.55, 2.50), layout="none")
        figure.subplots_adjust(left=.222, right=.975, bottom=.185, top=.965)
        ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(True, which="major")
        ax.tick_params(which="major", direction="out", length=3, width=.6, pad=2.8)
        ax.tick_params(which="minor", direction="out", length=1.6, width=.4)
        ax.yaxis.set_major_locator(LogLocator(numticks=8))
        ax.xaxis.set_minor_formatter(NullFormatter())
        return figure, ax

    def add_panel(figure, ax, stem, *, legend_frame=True):
        ax.legend(loc="upper left", handlelength=2., borderaxespad=.46, borderpad=.3,
                  handletextpad=.58, labelspacing=.33, frameon=legend_frame, facecolor="white",
                  framealpha=1., edgecolor="none")
        panels.append((figure, stem))

    with mpl.rc_context(style):
        figure, ax = axes(r"Element size, $h$ (m)", r"Temperature $L^2$ error ($\mathrm{K}\,\mathrm{m}^{1/2}$)")
        h = [row["size"] for row in spatial]
        error = [row["error"] for row in spatial]
        ax.plot(h, error, **series[0], label="Heat conduction")
        ax.plot(h, [row["reference_error"] for row in spatial], **reference, label="Second order")
        point = spatial[len(spatial) // 2]
        ax.annotate(rf"$p={point['fit_order']:.3f}$", (point["size"], point["error"]),
                    xytext=(-4, 5), textcoords="offset points", ha="right", va="bottom",
                    fontsize=7.5, color=series[0]["color"])
        ax.set_xticks(h[::-1], [f"{size:g}" for size in h[::-1]])
        ax.set_xlim(min(h) / 1.22, max(h) * 1.22)
        add_panel(figure, ax, "spatial_convergence")

        figure, ax = axes(r"Time step, $\Delta t$ (s)", r"Temperature error (K)")
        annotations = [((5, -6), "left", "top"), ((0, 4.5), "right", "bottom")]
        for i, (case, label) in enumerate([(HEAT_CONDUCTION, "Heat conduction"),
                                           (RADIATION, "Uniform-temperature radiation")]):
            rows = [row for row in temporal if row["case"] == case]
            ax.plot([row["size"] for row in rows], [row["error"] for row in rows], **series[i], label=label)
            point = rows[1]
            offset, horizontal, vertical = annotations[i]
            ax.annotate(rf"$p={point['fit_order']:.3f}$", (point["size"], point["error"]),
                        xytext=offset, textcoords="offset points", ha=horizontal, va=vertical, fontsize=7.5,
                        color=series[i]["color"])
        ordered = sorted(temporal, key=lambda row: row["size"])
        ax.plot([row["size"] for row in ordered], [row["reference_error"] for row in ordered],
                **reference, label="First order")
        ax.set_xlim(.0009, 1.45)
        add_panel(figure, ax, "temporal_convergence", legend_frame=False)

        figure, ax = axes(r"Perturbation magnitude, $\eta$", "Relative sensitivity error")
        labels = ["Latent coordinates", "Layer thicknesses", "Combined"]
        for i, (name, label) in enumerate(zip(sensitivity_directions(), labels)):
            rows = [row for row in sensitivity if row["direction"] == name]
            error = [row.get("relative_difference", np.nan) for row in rows]
            ax.plot([row["magnitude"] for row in rows], np.where(np.array(error) > 0, error, np.nan),
                    **series[i], label=label)
        guide = np.array([1e-4, 1e-2])
        ax.plot(guide, .75 * guide**2, **reference, label=r"$O(\eta^2)$")
        ax.set_xticks([1e-8, 1e-6, 1e-4, 1e-2, 1e-1])
        ax.set_xlim(6.5e-9, .155)
        add_panel(figure, ax, "cvae_sensitivity")

        # Use one tight crop in physical units so corresponding axes stay aligned.
        extents = []
        for figure, _ in panels:
            figure.canvas.draw()
            extents.append(figure.get_tightbbox(figure.canvas.get_renderer()))
        crop = Bbox.union(extents).padded(.025)
        for figure, stem in panels:
            figure.savefig(output / f"{stem}.pdf", bbox_inches=crop)
            figure.savefig(output / f"{stem}.png", bbox_inches=crop, dpi=600)
            plt.close(figure)


def scientific(value, digits=2):
    coefficient, exponent = f"{value:.{digits}e}".split("e")
    return rf"{coefficient}\times10^{{{int(exponent)}}}"


def write_verification_tex(output, spatial, temporal, refinement, sensitivity, quadrature, audits):
    spatial_order = spatial[0]["fit_order"]
    heat_conduction_order = temporal[0]["fit_order"]
    radiation_order = temporal[-1]["fit_order"]
    time_percent, space_percent = [100 * row["estimated_error_fraction"] for row in refinement]
    best = [min((row["relative_difference"] for row in sensitivity
                 if row["direction"] == name and row["status"] == "pass"), default=np.nan)
            for name in sensitivity_directions()]
    baseline = quadrature[1]
    max_energy = max(row["normalized_cumulative_energy_imbalance"] for row in audits)
    response_change = max(row["absolute_response_change_vs_128_K"] for row in quadrature)
    gradient_change = max(row["relative_gradient_change_vs_128"] for row in quadrature)
    ranges = [(min(row["min_K"] for row in audits if row["layer"] == i),
               max(row["max_K"] for row in audits if row["layer"] == i)) for i in range(2)]
    passage = rf"""\subsection{{Solver Verification}}

The exact-solution heat conduction benchmark uses a prescribed temperature
field to derive the heat source and boundary temperatures for a
\(1\,\mathrm{{m}}\) slab with temperature-dependent conductivity and specific
heat. The final-time spatial \(L^2\) temperature error converged at
order {spatial_order:.3f} using a fixed time step of \(2.5\times10^{{-5}}\,\mathrm{{s}}\).
With 1000 elements, the final-time spatial RMS error converged at order
{heat_conduction_order:.3f} in time. At the finest plotted points, separate
refinements estimated the temporal contribution to the spatial study at
{time_percent:.2f}\% and the spatial contribution to the temporal study at {space_percent:.2f}\%.
The uniform-temperature radiation benchmark converged at order
{radiation_order:.3f} in the maximum absolute temperature error. The reference
temperature came from a DOP853 integration of the body's energy balance.

The saved CVAE supplied the properties of a \(15\,\mathrm{{mm}}\) LI-900 layer and a
\(1.5\,\mathrm{{mm}}\) Ti-6Al-4V backing, discretized with 16 and 6 elements,
respectively. We applied a \(120\,\mathrm{{s}}\) absorbed sine-squared pulse peaking at
\(30\,\mathrm{{kW\,m^{{-2}}}}\) with front-face radiation (emissivity 0.85) and an
adiabatic rear face. The initial and ambient temperatures were \(298.15\,\mathrm{{K}}\).
The time-averaged rear temperature over \(360\,\mathrm{{s}}\)
was \({baseline['time_averaged_rear_temperature_K']:.3f}\,\mathrm{{K}}\) at a
\(2\,\mathrm{{s}}\) time step. Thicknesses were divided by their baseline values before
forming unit perturbation directions. For a unit direction \(\mathbf{{d}}\) and a
dimensionless perturbation magnitude \(\eta\), the relative sensitivity error is
\begin{{equation}}
e_{{\mathrm{{rel}}}}(\eta,\mathbf{{d}}) =
\frac{{\left|D_{{\mathrm{{FD}}}}(\eta,\mathbf{{d}})-D_{{\mathrm{{adj}}}}(\mathbf{{d}})\right|}}
     {{\left|D_{{\mathrm{{adj}}}}(\mathbf{{d}})\right|}},
\label{{eq:relative_sensitivity_error}}
\end{{equation}}
where \(D_{{\mathrm{{adj}}}}\) is the adjoint directional derivative of the
time-averaged rear temperature and \(D_{{\mathrm{{FD}}}}\) is its centered
finite-difference approximation. The minimum relative errors were \({scientific(best[0])}\),
\({scientific(best[1])}\), and \({scientific(best[2])}\) for the latent-only,
thickness-only, and combined directions, respectively. Subtractive cancellation
increased the differences at the smallest perturbations. Across the computed
cases, LI-900 and Ti-6Al-4V remained at {ranges[0][0]:.2f}--{ranges[0][1]:.2f} K and
{ranges[1][0]:.2f}--{ranges[1][1]:.2f} K, within their supported intervals. The maximum
cumulative energy imbalance, normalized by the total absolute net boundary
energy transfer, was \({scientific(max_energy)}\). Across 32, 64, and 128
Gauss--Legendre points for enthalpy, the largest changes relative to 128 points
were \({scientific(response_change)}\,\mathrm{{K}}\) in response and
\({scientific(gradient_change)}\) in the design-gradient difference normalized
by the 128-point gradient norm.

\begin{{figure*}}[t]
\centering
\begin{{minipage}}{{0.47\textwidth}}
\centering
\includegraphics[width=\linewidth]{{figures/spatial_convergence.pdf}}\par (a)
\end{{minipage}}\hfill
\begin{{minipage}}{{0.47\textwidth}}
\centering
\includegraphics[width=\linewidth]{{figures/temporal_convergence.pdf}}\par (b)
\end{{minipage}}\par\medskip
\begin{{minipage}}{{0.47\textwidth}}
\centering
\includegraphics[width=\linewidth]{{figures/cvae_sensitivity.pdf}}\par (c)
\end{{minipage}}
\caption{{Verification of the differentiable transient thermal solver.
(a) Final-time spatial \(L^2\) error for the exact-solution heat conduction
benchmark. (b) Temporal convergence of the final-time spatial RMS error for
the exact-solution heat conduction benchmark and the maximum temperature
error for the uniform-temperature radiation benchmark. (c) Relative sensitivity
error in Eq.~\eqref{{eq:relative_sensitivity_error}} for the time-averaged rear
temperature of the decoded two-layer stack. The \(O(\eta^2)\) line indicates
the expected second-order truncation error.}}
\label{{fig:solver_verification}}
\end{{figure*}}
"""
    (output / "solver_verification.tex").write_text(passage, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--details-output", type=Path,
                        help="Optional directory for detailed diagnostics and the LaTeX snippet")
    from cvae_tps.paths import output_directory

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-plots", action="store_true")
    modes.add_argument("--from-results", type=Path, help="Render from saved convergence and sensitivity CSVs")
    args = parser.parse_args()
    args.output = output_directory(args.output, "verification/solver")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    figure_dir = output / "figures"
    if args.from_results:
        def rows(name):
            with (args.from_results / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
                numeric = {"size", "error", "reference_error", "fit_order", "magnitude", "relative_difference"}
                return [{key: float(value) if key in numeric else value for key, value in row.items()}
                        for row in csv.DictReader(stream)]

        figure_dir.mkdir(exist_ok=True)
        render_figures(figure_dir, rows("spatial_convergence"), rows("temporal_convergence"), rows("cvae_sensitivity"))
        return
    details = output if args.details_output is None else output_directory(args.details_output, "verification/solver")
    settings = nonlinear_settings({"linear": {"solver": LinearSolvers.SCIPY_SPARSE}})
    spatial, temporal, refinement, convergence_checks = convergence_studies(settings)
    write_csv(output / "spatial_convergence.csv", spatial)
    write_csv(output / "temporal_convergence.csv", temporal)
    sensitivity, quadrature, audits, history, directions, provenance, cvae_checks = cvae_studies(settings)
    write_csv(output / "cvae_sensitivity.csv", sensitivity)
    write_summary(output / "verification_summary.csv", refinement, quadrature, audits)
    details.mkdir(parents=True, exist_ok=True)
    for filename, rows in [("refinement_checks", refinement), ("cvae_quadrature", quadrature),
                               ("cvae_case_audit", audits), ("cvae_history", history),
                               ("cvae_directions", directions), ("cvae_configuration", [provenance]),
                               ("checks", convergence_checks + cvae_checks)]:
        write_csv(details / f"{filename}.csv", rows)
    failures = [row["check"] for row in convergence_checks + cvae_checks if row["status"] == "fail"]
    if failures:
        raise SystemExit("Verification checks failed. " + ", ".join(failures))
    if not args.no_plots:
        figure_dir.mkdir(exist_ok=True)
        render_figures(figure_dir, spatial, temporal, sensitivity)
        write_verification_tex(output, spatial, temporal, refinement, sensitivity, quadrature, audits)
    print(f"Verification passed. Files written to {output}", flush=True)


if __name__ == "__main__":
    main()
