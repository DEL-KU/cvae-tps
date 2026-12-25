"""Exercise numeric dispatch, isolation, and reference comparison status."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cvae_tps import paths
from studies import __main__ as dispatcher
from studies.comparison import Metric


@pytest.mark.parametrize("number", dispatcher.EXAMPLES)
def test_default_runs_are_isolated(number, tmp_path, monkeypatch):
    task = dispatcher.EXAMPLES[number][0]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(dispatcher, "ROOT", tmp_path)
    destinations = []

    def run(args):
        output = Path(args[args.index("--output") + 1])
        output.mkdir(parents=True)
        (output / "result.txt").write_text("done", encoding="utf-8")
        destinations.append(output)

    monkeypatch.setattr(dispatcher, "import_module", lambda name: SimpleNamespace(main=run))
    for _ in range(2):
        assert dispatcher.main([str(number)]) == 0
    assert list(tmp_path.iterdir()) == [tmp_path / "runs"]
    assert len(set(destinations)) == 2
    for folder in destinations:
        assert folder.parent == tmp_path / "runs" / task
        assert {p.name for p in folder.iterdir()} == {"run.json", "result.txt"}


@pytest.mark.parametrize(("number", "spelling"), [(1, "1"), (2, "02"), (3, "3"), (4, "04")])
def test_dispatch(number, spelling, tmp_path, monkeypatch, capsys):
    calls = []
    task, title, _, flags, _ = dispatcher.EXAMPLES[number]
    monkeypatch.setattr(dispatcher, "import_module", lambda name: SimpleNamespace(
        main=lambda args: calls.append((name, args))))
    output = tmp_path / task
    assert dispatcher.main([spelling, "--output", str(output)]) == 0
    assert calls == [(f"studies.{task}.run", ["--output", str(output), *flags])]
    assert f"Example {number} | {title}" in capsys.readouterr().out


@pytest.mark.parametrize(("case", "exit_code"), [("matching", 0), ("different", 1), ("missing", 2), ("reduced", 2)])
def test_compare_fresh_run(case, exit_code, tmp_path, monkeypatch):
    task, _, name, _, _ = dispatcher.EXAMPLES[3]
    artifacts = tmp_path / "artifacts"
    reference = artifacts / task / name
    reference.parent.mkdir(parents=True)
    if case != "missing":
        reference.write_text("3.4", encoding="utf-8")
    original = dispatcher.digest(reference)
    output = tmp_path / "fresh"
    runs = []

    def run(args):
        runs.append(args)
        output.mkdir()
        (output / name).write_text("3.5" if case == "different" else "3.4", encoding="utf-8")

    def results(directory):
        return {"N=3": {"mass": Metric(float((directory / name).read_text()), "kg/m²", 1e-5)}}

    monkeypatch.setattr(dispatcher, "ARTIFACTS", artifacts)
    monkeypatch.setattr(dispatcher, "import_module",
                        lambda module: SimpleNamespace(main=run, measurements=results))
    flags = ["--quick"] if case == "reduced" else []
    assert dispatcher.main(["03", "--output", str(output), "--compare", *flags]) == exit_code
    assert dispatcher.digest(reference) == original
    with (output / "comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(runs) == 1
    assert {0: "match", 1: "mismatch", 2: "incomplete"}[exit_code] in {row["status"] for row in rows}


def test_refuses_reference_as_output(monkeypatch):
    monkeypatch.setattr(dispatcher, "import_module", lambda name: pytest.fail("Driver should not be invoked"))
    with pytest.raises(ValueError, match="outside the retained inputs"):
        dispatcher.main(["1", "--output", str(dispatcher.ARTIFACTS / "example_01_material_and_thickness")])


def test_graded_refinement_and_grayness_are_independent(tmp_path, monkeypatch):
    from studies.example_04_graded_insulation import grayness, run

    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"discrete": {}}), encoding="utf-8")
    output = tmp_path / "graded"
    calls = []
    monkeypatch.setattr(run, "load_case", lambda: "case")
    monkeypatch.setattr(run, "parameterization_refinement", lambda case, data: [data["discrete"]])
    monkeypatch.setattr(grayness, "run", lambda path, case: calls.append((path, case)))
    run.main(["--refinement-seed", str(seed), "--output", str(output)])
    assert json.loads((output / "results.json").read_bytes())["parameterization_refinement"] == [{}]
    assert calls == [(output / "grayness" / "results.json", "case")]


def test_graded_comparison_checks_grayness(tmp_path):
    from studies.example_04_graded_insulation import comparison

    (tmp_path / "results.json").write_text("{}", encoding="utf-8")
    row = dict(limit=.2, materials=["A", "B"], interfaces_mm=[3.], widths_10_90_mm=[1.],
               discreteness_percent=60., refined=dict(mass_kg_m2=3., rear_peak_K=345., feasible=True))
    reference = tmp_path / "grayness.json"
    reference.write_text(json.dumps({"stages": [row]}), encoding="utf-8")
    expected = comparison.measurements(tmp_path)
    (tmp_path / "grayness").mkdir()
    reference.rename(tmp_path / "grayness" / "results.json")
    assert comparison.measurements(tmp_path) == expected
    assert expected["grayness/0.2"]["widths"].value == [1.]
