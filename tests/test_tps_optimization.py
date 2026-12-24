import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cvae_tps.optimization.multistart import (
    ScreenedStart, design_distance, latent_diameters, optimize_start, sample_starts, select_starts,
)
from cvae_tps.optimization.tps_design import (
    MATERIAL_ONLY, ROOT, SIMULTANEOUS, THICKNESS_ONLY, enumerate_catalog, evaluator_factory, optimize,
)
from cvae_tps.material_models.catalog import load_catalog
from cvae_tps.thermal.enthalpy1d import Enthalpy1D
from cvae_tps.thermal.materials import analytic_material
from cvae_tps.optimization.mma import EVALUATION_LIMIT, MMAResult, _subproblem, minimize_mma
from cvae_tps.thermal.solver import LinearSolvers
from cvae_tps.optimization.tps_optimization import (
    Evaluation, LayerVariables, RejectedDesign, ThermalEvaluator, check_centered_gradients,
    intersect_support,
)


def test_convex_weights_with_singleton_and_collinear_points():
    coordinates = [[[0., 1., 2.]], [[1., 0., 0.], [2., 1., 0.], [3., 2., 0.]]]
    variables = LayerVariables(coordinates, [.02, .002], [[.01, .03], [.001, .003]], .025)
    x = variables.pack([1., .75], [[1.], [.2, .3, .5]])
    np.testing.assert_allclose(x, [1., .75, .2, .3])
    np.testing.assert_allclose(variables.design(x).latent, [[0., 1., 2.], [2.3, 1.3, 0.]])
    np.testing.assert_allclose(variables.design(x).thickness, [.02, .0015])
    np.testing.assert_allclose(variables.linear_constraints(x), [-.5, -.14])
    with pytest.raises(ValueError, match="convex weights"):
        variables.pack([1., .75], [[1.], [-.2, .3, .9]])


def test_eliminated_weight_and_material_thickness_floor():
    variables = LayerVariables([[[0.], [1.], [3.]]], [.02], [[.01, .03]],
                               material_minimum_m=[[.01, .01, .02]])
    x = variables.pack([.6], [[.2, .3, .5]])
    np.testing.assert_allclose(variables.weights(x)[0], [.2, .3, .5])
    np.testing.assert_allclose(jax.jacfwd(lambda v: variables.design(v).latent)(x)[0, 0],
                               [0., -3., -2.])
    np.testing.assert_allclose(variables.linear_constraints(x), [-.5, .15])


def test_support_intersection_reports_invalid_roles():
    assert intersect_support([[250., 600.], [280., 400.]], role="Tile") == (280., 400.)
    with pytest.raises(ValueError, match="Backing.*empty"):
        intersect_support([[250., 275.], [280., 400.]], role="Backing")
    with pytest.raises(ValueError, match="Tile.*narrower"):
        intersect_support([[250., 310.], [290., 400.]], role="Tile", minimum_width=25.)
    with pytest.raises(ValueError, match="Tile.*initial"):
        intersect_support([[260., 400.]], role="Tile", initial_temperature=250.)


def test_retained_checkpoint_and_role_catalog_agree():
    config = json.loads((ROOT / "configs/tps_optimization.json").read_text(encoding="utf-8"))
    build, groups, sites, support = evaluator_factory(config)
    catalog = load_catalog()
    decoded = build()
    baseline = tuple(layer["baseline_material"] for layer in config["layers"])
    source = build(baseline, source=True)
    verified = build(spatial_refinement=2, time_refinement=2, verification=True)
    assert decoded.reserve_K == 5. and verified.reserve_K == 4.
    assert verified.allowable_K == decoded.allowable_K == 373.
    assert verified.mass_scale == decoded.mass_scale
    np.testing.assert_array_equal(verified.times[::2], decoded.times)
    assert all(tuple(group) == tuple(config["roles"][layer["role"]])
               for layer, group in zip(config["layers"], groups))
    np.testing.assert_array_equal(source.stack.temperature_bounds, support)
    np.testing.assert_array_equal(decoded.stack.mesh.elem_nodes, source.stack.mesh.elem_nodes)
    for group, decoder in zip(groups, decoded.stack.catalog_decoders):
        temperature = np.linspace(*decoder.bounds, 7)
        for key in group:
            material = catalog[key]
            np.testing.assert_allclose(decoder.density(sites[key]), material.density, rtol=1e-10)
            expected = np.column_stack((material.conductivity(temperature), material.heat_capacity(temperature)))
            np.testing.assert_allclose(decoder.thermal(sites[key], temperature), expected, rtol=1e-10)


def test_batched_implicit_gradients_and_cached_thermal_response():
    material = analytic_material(rho=120., k=.4, k_slope=0., cp=850., bounds=(250., 800.))
    variables = LayerVariables([[[0., 0., 0.]]], [.015], [[.01, .02]], total_max_m=.014)
    times = np.arange(5.)
    flux = np.array([0., 300., 600., 300., 0.])
    stack = Enthalpy1D([material], [.015], [3],
                        solver_settings={"linear": {"solver": LinearSolvers.JAX_DENSE}})
    thermal = ThermalEvaluator(stack, variables, [(250., 800.)], [299.9], times, flux, initial_K=300.,
                               emissivity=.85, allowable_K=304., kappa=200., reserve_K=4., mass_scale=1.8)
    x = jnp.ones(1)
    primal = thermal.evaluate(x, prepare_adjoint=True)
    differentiated = thermal.evaluate(x, sensitivities=True)
    assert primal is differentiated
    assert thermal.solves == thermal.adjoints == 1
    assert thermal.evaluate(x) is primal
    assert thermal.areal_mass(x) == pytest.approx(primal.values[0] * thermal.mass_scale)
    assert primal.values[1] > 0. and primal.values[-2] > 0. and primal.values[-1] > 0.
    assert np.isfinite(thermal.evaluate([.6]).values).all()  # Positive thickness below its design bound.
    with pytest.raises(RejectedDesign, match="Thickness must be positive"):
        thermal.evaluate([0.])
    a, fd, passed = check_centered_gradients(thermal, x)
    assert passed.all(), (a, fd)
    scipy_stack = Enthalpy1D([material], [.015], [3],
                              solver_settings={"linear": {"solver": LinearSolvers.SCIPY_SPARSE}})
    independent = scipy_stack.run(300., times, incident_flux=flux, ambient=300., emissivity=.85)
    np.testing.assert_allclose(primal.history.temperature, independent.temperature, atol=1e-11, rtol=0)
    thermal.reset_evaluations()
    assert thermal.solves == thermal.adjoints == 0
    fresh = thermal.evaluate(x)
    assert fresh is not primal and fresh.jacobian is None
    assert thermal.solves == 1 and thermal.adjoints == 0


def test_mma_subproblem_resolves_small_descent_along_active_constraint():
    x = np.array([.5, .5])
    result, predicted = _subproblem(x, np.array([.5, 0.]),
                                    np.array([[.2, .1996], [-.1, -.1]]),
                                    affine_count=0, simplex_count=0,
                                    low=x - .5, high=x + .5, bounds=[(.25, .75)] * 2)

    assert result.success, result.message
    assert result.x[0] < x[0] - 1e-5
    assert result.x[1] > x[1] + 1e-5
    assert predicted[1] <= 1e-12
    assert result.fun < .5 / 1000.


def test_mma_records_rejections_without_objective_or_gradient():
    variables = LayerVariables([[[0., 0., 0.]]], [1.], [[.2, 1.]])

    def evaluate(x, **kwargs):
        if x[0] < .4:
            raise RejectedDesign("No supported thermal solution")
        return Evaluation(np.array([x[0], -.1]), np.array([[1.], [0.]]), None, None)

    result = minimize_mma(SimpleNamespace(variables=variables, evaluate=evaluate), [.7],
                          move_fraction=.5, max_iterations=5)
    assert not result.success
    assert .4 <= result.x[0] < .7
    assert any(values is None and reason == "No supported thermal solution"
               for _, _, _, values, reason in result.trials)


@pytest.mark.parametrize(("budget", "reject", "iterations"), [(1, False, 0), (2, False, 1), (2, True, 1)])
def test_mma_stops_at_evaluation_budget(budget, reject, iterations):
    variables = LayerVariables([[[0.]]], [1.], [[.2, 1.]])
    calls = []

    def evaluate(x, **kwargs):
        calls.append(x.copy())
        if reject and len(calls) > 1:
            raise RejectedDesign("Unsupported trial")
        return Evaluation(np.array([x[0]]), np.ones((1, 1)), None, None)

    evaluator = SimpleNamespace(variables=variables, evaluate=evaluate)
    result = minimize_mma(evaluator, [.7], evaluation_limit_reached=lambda: len(calls) >= budget)
    assert (result.success, result.message, result.nit) == (False, EVALUATION_LIMIT, iterations)
    assert len(calls) == budget
    assert len(result.iterates) == budget - int(reject)


def test_multistart_samples_fixed_thickness_and_distinct_catalog_vertices():
    variables = LayerVariables([[[0.], [1.], [2.]], [[0.], [2.]]], [.015, .0015], [[.01, .02], [.001, .003]])
    groups = (("A", "B", "C"), ("D", "E"))
    starts = list(sample_starts(variables, groups, ("A", "E"), [1., 1.], 42))
    assert [kind for kind, _ in starts] == ["baseline_catalog", "alternative_catalog", "alternative_catalog",
                                            "fractional", "fractional"]
    for (_, x), (_, same) in zip(starts, sample_starts(variables, groups, ("A", "E"), [1., 1.], 42)):
        np.testing.assert_array_equal(x, same)
        np.testing.assert_array_equal(x[:2], [1., 1.])
    vertices = [tuple(int(np.argmax(w)) for w in variables.weights(x)) for _, x in starts[:3]]
    assert vertices[0] == (0, 1)
    assert len(set(vertices)) == 3
    for _, x in starts[3:]:
        for weights in variables.weights(x):
            assert np.all(np.asarray(weights) > 0.)
            assert sum(weights) == pytest.approx(1.)


def test_multistart_thickness_sampling_preserves_material_draws_and_geometry():
    variables = LayerVariables([[[0.], [1.], [2.]], [[0.], [2.]]],
                               [.015, .0015], [[.008, .024], [.0004, .0025]],
                               total_max_m=.020, material_minimum_m=[[0.] * 3, [0., .001]])
    args = (variables, (("A", "B", "C"), ("D", "E")), ("A", "E"), [1., 1.], 42)
    fixed = list(sample_starts(*args))
    varied = list(sample_starts(*args, vary_thickness=True))
    repeated = list(sample_starts(*args, vary_thickness=True))
    only_baseline, = sample_starts(*args, baseline_only=True)
    assert len(varied) == 5
    np.testing.assert_array_equal(only_baseline[1], varied[0][1])
    for i, ((kind, x), (fixed_kind, material_start), (_, same)) in enumerate(zip(varied, fixed, repeated)):
        assert kind == fixed_kind
        np.testing.assert_array_equal(x, same)
        np.testing.assert_array_equal(x[2:], material_start[2:])
        assert np.all(variables.lower <= x) and np.all(x <= variables.upper)
        assert np.all(variables.linear_constraints(x) <= 0.)
        if i:
            assert not np.array_equal(x[:2], material_start[:2])


def test_multistart_selection_uses_maximin_and_omits_fixed_latent_layers():
    def start(position, mass, kind="alternative_catalog", feasible=True, fixed_coordinate=10.,
              thickness=10.):
        return ScreenedStart(np.array([position, thickness]), None, dict(
            sampling=kind, thermal_feasible=feasible, geometric_feasible=True,
            initial_mass_kg_m2=mass, latent_coordinates=[[position], [fixed_coordinate]],
            thickness_mm=[thickness, fixed_coordinate]))

    original = start(0., 8., "baseline_catalog")
    lightest = start(4., 3.)
    close = start(3.9, 4., fixed_coordinate=100., thickness=20.)
    diverse = start(2., 5.)
    rejected = start(5., 2., feasible=False)
    duplicate = start(0., 6.)
    diameters = latent_diameters([np.array([[0.], [5.]]), np.array([[10.], [10.]])])
    selected = select_starts([original, lightest, close, diverse, rejected, duplicate], diameters)
    assert [item.row["initial_mass_kg_m2"] for item, _ in selected] == [8., 3., 5.]
    assert [reason for _, reason in selected] == ["baseline", "lightest", "maximin"]
    thickness_spans = np.array([10., 0.])
    assert design_distance(lightest.row, close.row, diameters, thickness_spans) == pytest.approx(
        np.hypot(.1 / 5., 1.))
    selected = select_starts([original, lightest, close, diverse, rejected, duplicate], diameters,
                             thickness_spans)
    assert [item.row["initial_mass_kg_m2"] for item, _ in selected] == [8., 3., 4.]
    selected = select_starts([rejected, lightest], diameters)
    assert len(selected) == 1 and selected[0][0] is lightest


def test_multistart_retains_best_feasible_iterate(monkeypatch):
    start = ScreenedStart(np.array([.8]), None, {})
    result = MMAResult(np.array([.3]), False, EVALUATION_LIMIT,
                       [(start.x, np.array([.8, -.2])),
                        (np.array([.5]), np.array([.5, -.1])),
                        (np.array([.3]), np.array([.3, .1]))], [], 2)
    monkeypatch.setattr("cvae_tps.optimization.multistart.optimize", lambda *args, **kwargs: result)
    response = Evaluation(result.iterates[1][1], None, None, None)

    def evaluate(x):
        np.testing.assert_array_equal(x, [.5])
        return response

    evaluator = SimpleNamespace(reset_evaluations=lambda: None, evaluate=evaluate)
    x, evaluation, stationary, message, _, iterations = optimize_start(evaluator, start, MATERIAL_ONLY, 50, {})
    np.testing.assert_array_equal(x, [.5])
    assert evaluation is response
    assert (stationary, message, iterations) == (False, EVALUATION_LIMIT, 2)


@pytest.mark.parametrize("start", [.5, .95])
def test_mma_handles_infeasible_start(start):
    variables = LayerVariables([[[0.]]], [1.], [[.1, 1.]])

    def evaluate(x, **kwargs):
        w, = x
        return Evaluation(np.array([w, w - .9, .8 - w]), np.array([[1.], [1.], [-1.]]), None, None)

    evaluator = SimpleNamespace(variables=variables, evaluate=evaluate)
    result = minimize_mma(evaluator, [start])
    assert result.success, result.message
    assert .8 - 1e-9 <= result.x[0] <= .8 + 1e-4
    assert np.max(result.iterates[0][1][1:]) > 0.
    assert np.max(result.iterates[-1][1][1:]) <= 1e-9


@pytest.mark.parametrize(("mode", "expected"), [
    (THICKNESS_ONLY, [.5, .5]), (MATERIAL_ONLY, [1., 0.]), (SIMULTANEOUS, [.5, 0.]),
])
def test_modes_optimize_common_response(mode, expected):
    variables = LayerVariables([[[0.], [1.]]], [1.], [[.5, 1.5]], total_max_m=1.4)

    def evaluate(x, **kwargs):
        thickness, weight = x
        values = np.r_[(1. + weight) * thickness, variables.linear_constraints(x)]
        jacobian = np.vstack(([1. + weight, thickness], variables.linear_matrix))
        return Evaluation(values, jacobian, None, None)

    evaluator = SimpleNamespace(variables=variables, evaluate=evaluate)
    result = optimize(evaluator, [1., .5], mode)
    assert result.success, result.message
    np.testing.assert_allclose(result.x, expected, atol=1e-7)


def test_catalog_enumeration_uses_independent_source_evaluators():
    seen = []

    def build(ids, *, source):
        assert source
        seen.append(ids)
        variables = LayerVariables([[[0.]], [[0.]]], [1., 1.], [[.5, 1.5]] * 2)

        def evaluate(x, **kwargs):
            density = np.array([2., 3. if ids[1] == "B" else 4.])
            return Evaluation(np.array([density @ x]), density[None, :], None, None)

        return SimpleNamespace(variables=variables, evaluate=evaluate)

    results = dict(enumerate_catalog(build, [("A",), ("B", "C")]))
    assert seen == [("A", "B"), ("A", "C")]
    for ids, result in results.items():
        assert result.success, result.message
        np.testing.assert_allclose(result.x, [.5, .5], atol=1e-7)
        assert result.iterates[-1][1][0] == pytest.approx(2.5 if ids[1] == "B" else 3.)


def test_out_of_support_transient_has_a_cached_failure():
    material = analytic_material(rho=100., k=.4, k_slope=0., cp=800., bounds=(299.9, 300.1))
    variables = LayerVariables([[[0., 0., 0.]]], [.015], [[.01, .02]])
    stack = Enthalpy1D([material], [.015], [2],
                        solver_settings={"linear": {"solver": LinearSolvers.JAX_DENSE}})
    thermal = ThermalEvaluator(stack, variables, [material.bounds], [None], [0., 10.], [0., 20000.],
                               initial_K=300., emissivity=.85, allowable_K=340., kappa=200.,
                               reserve_K=0., mass_scale=1.5)
    for _ in range(2):
        with pytest.raises(RejectedDesign, match="Newton did not converge"):
            thermal.evaluate([1.], sensitivities=True)
    assert thermal.solves == 1
    assert thermal.adjoints == 0
