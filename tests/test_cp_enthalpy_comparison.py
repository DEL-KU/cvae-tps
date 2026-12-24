"""Reference handling, signed integration, and interval selection."""

import numpy as np
import pytest

from cvae_tps.cvae.final import REFERENCE, enthalpy_increment, relative_rms_error, temperature_grids


def test_relative_error_excludes_only_zero_at_reference_and_keeps_negative_increments():
    t = np.array([REFERENCE-1,REFERENCE,REFERENCE+1,REFERENCE+2])
    source = np.array([-10.,0.,10.,20.])
    predicted = np.array([-12.,0.,11.,20.])
    assert relative_rms_error(source,predicted,t)==pytest.approx(100*np.sqrt((.2**2+.1**2)/3))
    with pytest.raises(ValueError,match='nonzero'):
        relative_rms_error(source,predicted)


def test_signed_quadrature_matches_analytic_linear_cp_increment():
    t = np.array([100.,REFERENCE,REFERENCE+1e-4,700.])
    expected = 500*(t-REFERENCE)+.1*(t-REFERENCE)**2
    actual = enthalpy_increment(lambda q:500+.2*(q-REFERENCE),t,(100.,700.))
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-9)
    assert actual[1]==0


def test_no_enthalpy_extrapolation_for_material_starting_above_reference():
    with pytest.raises(ValueError,match='reference'):
        enthalpy_increment(lambda t:np.ones_like(t),np.array([300.,400.]),(300.,500.))
    with pytest.raises(ValueError,match='outside'):
        enthalpy_increment(lambda t:np.ones_like(t),np.array([100.]),(200.,500.))


def test_grids_preserve_full_support_and_clip_only_warm_evaluation():
    grids = temperature_grids((33.,1100.))
    assert len(grids['full'])==len(grids['above_reference'])==64
    assert grids['full'][0]==33. and grids['above_reference'][0]==REFERENCE
    assert grids['full'][-1]==grids['above_reference'][-1]==1100.
    above = temperature_grids((300.,500.))
    np.testing.assert_array_equal(above['full'],above['above_reference'])
