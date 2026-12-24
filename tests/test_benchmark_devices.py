"""Small checks on the Example 3 benchmark, without running thermal searches."""

from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pytest

from studies.example_03_layer_sequencing.benchmark_devices import compare, validate

History = namedtuple('History', 'temperature stored_energy heat_in')


def response(batch=1):
    temperature = np.broadcast_to([[300., 300.], [330., 310.], [315., 305.]], (batch, 3, 2))
    history = History(temperature.copy(), np.tile([5., 7., 11.], (batch, 1)),
                      np.tile([2., 2.], (batch, 1)))
    return np.ones((batch, 2)), (history, np.zeros((batch, 2))), np.ones((batch, 2, 3))


def test_benchmark_compares_every_start_and_derivative():
    reference, result = response(5), response(5)
    assert compare(reference, result) == dict(max_temperature_delta_K=0., max_jacobian_delta=0.)
    result[2][2, 0, 1] += .01
    with pytest.raises(AssertionError):
        compare(reference, result)
    with pytest.raises(ValueError, match='Jacobian'):
        compare(reference, result[:2])
    result[1][0].temperature[1, 1, 0] += .01
    with pytest.raises(AssertionError):
        compare(reference[:2], result[:2])


def test_benchmark_checks_energy_per_design():
    study = SimpleNamespace(times=np.array([0., 1., 3.]), flux=np.array([0., 4., 4.]), mass_scale=3.)
    result = response(2)
    assert validate(result, study)['peak_K'] == [310., 310.]
    result[1][0].stored_energy[1, 1] += .1
    with pytest.raises(ValueError, match='Energy balance'):
        validate(result, study)
