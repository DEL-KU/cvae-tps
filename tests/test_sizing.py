from types import SimpleNamespace
import numpy as np
import pytest
from cvae_tps.optimization.sizing import bisect_thickness, enumerate_combinations


def test_known_thickness_and_enumerated_optimum():
    bracket = bisect_thickness(lambda x: 300+1/x, (.001, .1), 400, tolerance=1e-7)
    assert bracket.lower_m < .01 <= bracket.upper_m
    assert bracket.upper_m-bracket.lower_m <= 1e-7
    assert bracket.peak_lower_K > 400 >= bracket.peak_upper_K
    a = [SimpleNamespace(name="A", mass=2), SimpleNamespace(name="B", mass=1)]
    b = [SimpleNamespace(name="C", mass=4), SimpleNamespace(name="D", mass=3)]
    rows = enumerate_combinations([a, b], lambda combo: dict(areal_mass_kg_m2=sum(c.mass for c in combo)))
    assert len(rows) == 4 and rows[0]["materials"] == ["B", "D"]
    assert [row["rank"] for row in rows] == [1, 2, 3, 4]


def test_invalid_sizing_is_not_a_feasible_optimum():
    with pytest.raises(ValueError, match="monotonically"):
        bisect_thickness(lambda x: x, (.001, .1), .05, monotonicity_tolerance=0)
    with pytest.raises(ValueError, match="Nonfinite"):
        bisect_thickness(lambda x: np.nan, (.001, .1), 400)
    with pytest.raises(ValueError, match="No feasible"):
        bisect_thickness(lambda x: 500., (.001, .1), 400)
    bracket = bisect_thickness(lambda x: 300., (.001, .1), 400)
    assert bracket.at_lower_bound and bracket.upper_m == .001
