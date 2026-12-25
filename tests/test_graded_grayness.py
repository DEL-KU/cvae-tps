from types import SimpleNamespace

import numpy as np
import pytest

from cvae_tps.optimization.tps_optimization import Evaluation
from studies.example_04_graded_insulation.grayness import BETA, GraynessStage, grayness, select_iterate
from studies.example_04_graded_insulation.run import ProjectedGradedVariables


@pytest.fixture
def variables():
    return ProjectedGradedVariables(np.eye(4), .025, np.r_[np.zeros(4), .3, np.ones(4)], 14, BETA)


@pytest.mark.parametrize("weights, expected", [
    ([1., 0., 0., 0.], 0.),
    ([.5, .5, 0., 0.], .5),
    ([.25, .25, .25, .25], .75),
    ([.6, .4, 0., 0.], 2*(2/3)**BETA/(1+(2/3)**BETA)**2),
])
def test_constant_projected_grayness(variables, weights, expected):
    x = variables.pack([.8], np.tile(weights, (5, 1)))
    assert float(grayness(variables, x)) == pytest.approx(expected, abs=1e-14)


def test_grayness_gradient_and_constraint_order(variables):
    rng = np.random.default_rng(17)
    x = variables.pack([.8], rng.dirichlet(np.full(4, 3.), size=5))

    def evaluate(x, *, sensitivities):
        values = np.r_[1., -.01, variables.linear_constraints(x)]
        jac = np.vstack((np.zeros((2, x.size)), variables.linear_matrix)) if sensitivities else None
        return Evaluation(values, jac, None, None)

    stage = GraynessStage(SimpleNamespace(variables=variables, evaluate=evaluate), .1)
    result = stage.evaluate(x, sensitivities=True)
    np.testing.assert_allclose(result.values[:2], [1., -.01])
    np.testing.assert_allclose(result.values[3:], variables.linear_constraints(x))
    np.testing.assert_allclose(result.jacobian[3:], variables.linear_matrix)
    assert result.jacobian[2, 0] == 0.
    step = 1e-6
    fd = [(stage.evaluate(x+d).values[2]-stage.evaluate(x-d).values[2])/(2*step)
          for d in np.eye(x.size)*step]
    np.testing.assert_allclose(result.jacobian[2], fd, atol=1e-8, rtol=1e-6)
    stage.limit = .05
    assert stage.evaluate(x).values[2] == pytest.approx(result.values[2]+.05)


def test_select_iterate_respects_both_nonlinear_constraints():
    steps = [(i, np.array(row)) for i, row in enumerate([[.7, -.01, .02], [.6, .01, -.02],
                                                         [.9, 0., 0.], [.8, -.01, 0.]])]
    checked = []

    def verify(i):
        checked.append(i)
        return {"feasible": i == 2}

    assert select_iterate(steps, np.zeros(2), verify) == (2, {"feasible": True})
    assert checked == [3, 2]
    with pytest.raises(RuntimeError, match="both grids"):
        select_iterate(steps[:2], np.zeros(2), verify)


def test_fixed_grids_need_no_optimized_interfaces(monkeypatch):
    from studies.example_04_graded_insulation import grayness as driver, run

    grids = []

    def make_grid(case, knots, edges, segments, time_factor, *, beta):
        grids.append((time_factor, beta))
        return ProjectedGradedVariables(np.eye(4), .025, knots, edges, beta)

    monkeypatch.setattr(run, "make_evaluator", make_grid)
    coarse, fine = driver.fixed_grids(None)
    assert grids == [(2, 32), (4, 32)]
    np.testing.assert_allclose(coarse.edges, fine.edges[::2])
    np.testing.assert_allclose(np.unique(coarse.spline.t), np.linspace(0, 1, 13)**1.8)


def test_animation_history_uses_physical_units():
    from studies.example_04_graded_insulation import grayness as driver, run

    x = np.array([1., .25, .25, .25])
    values = np.array([.95, (346.-run.CAP)/run.CAP, .02, -.25])
    step, = driver.iteration_history([(x, values)], SimpleNamespace(mass_scale=3.6), .05, np.zeros(3))
    assert step["variables"] == x.tolist()
    assert step["mass_kg_m2"] == pytest.approx(3.42)
    assert step["rear_peak_K"] == pytest.approx(346.)
    assert step["grayness"] == pytest.approx(.07)
    assert not step["feasible"]


def test_grayness_exports_two_animated_paper_panels(tmp_path):
    from PIL import Image
    from studies.example_04_graded_insulation import plot, run

    knots = np.r_[np.zeros(4), np.ones(4)]
    report = dict(stages=[], material_order=list(run.NAMES), beta=BETA, knots=knots,
                  rear_cap_K=run.CAP, baseline_mm=25.)
    for i, limit in enumerate((.2, .1)):
        controls = np.tile([.26, .24, .25, .25], (4, 1))
        values = dict(mass_kg_m2=3.4+i*.001, rear_peak_K=346.25-i*.001, grayness=limit, feasible=True)
        history = [dict(values, variables=np.r_[1., controls[:, :-1].ravel()])]
        report["stages"].append(dict(limit=limit, history=history, selected_iteration=0, iterations=0,
                                     optimization=dict(thickness_mm=25., control_weights=controls),
                                     refined=values, materials=["LI-900"], widths_10_90_mm=[],
                                     discreteness_percent=0.))
    discrete = dict(sequence=["AETB-8", "LI-900"], thickness_mm=[8., 17.],
                    insulation_mass=3.402, peak_K=346.26)
    distribution = plot.grayness_distribution(report, discrete)
    assert [bar.get_width() for bar in distribution.axes[-1].patches] == discrete["thickness_mm"]
    chart = plot.grayness_mass_temperature(report, discrete)
    initial = report["stages"][0]["history"][0]
    assert chart.axes[0].lines[1].get_ydata()[0] == discrete["insulation_mass"]
    assert chart.axes[1].lines[1].get_ydata()[0] == discrete["peak_K"]
    assert chart.axes[2].get_yticklabels()[0].get_text() == f"{initial['mass_kg_m2']:.4f}"
    plot.export_grayness(report, tmp_path)
    for stem, count in [("grayness-distribution", 4), ("grayness-mass-temperature", 2)]:
        assert (tmp_path / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
        with Image.open(tmp_path / f"{stem}.gif") as image:
            assert image.n_frames == count and image.info["loop"] == 0
            image.seek(count-1)
            assert image.info["duration"] >= 3000
