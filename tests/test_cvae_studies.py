"""Architecture accounting, provenance, aggregation, and study selection."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest

from cvae_tps.cvae.experiments import validate_record
from cvae_tps.cvae.persistence import parameter_count
from cvae_tps.cvae.reporting import aggregate_losses, select_smallest
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE

ROOT = Path(__file__).resolve().parents[1]




@pytest.mark.parametrize('dimension', [2, 3, 4, 5, 6, 8])
def test_selected_architecture_counts_and_posterior_dimensions(dimension):
    model = TrajectoryVAE(dimension, (32,))
    parameters = model.initialize(jax.random.key(42))
    # 387 fixed parameters; each coordinate adds 68 posterior and 64 decoder weights/biases.
    assert parameter_count(parameters) == 387 + 132 * dimension
    assert [layer['bias'].size for layer in parameters['samples']] == [32]
    assert [layer['bias'].size for layer in parameters['thermal']] == [32, 2]
    assert [layer['bias'].size for layer in parameters['density']] == [32, 1]
    assert parameters['posterior'][0]['weight'].shape == (33, 2 * dimension)






def test_equal_run_and_material_weighted_losses_are_distinct():
    result = aggregate_losses([[1., 2., 1.2], [3., 4., 3.4]], [5, 4])
    assert result['losses'] == pytest.approx(dict(reconstruction=2., kl=3., total=2.3))
    assert result['material_weighted_losses'] == pytest.approx(dict(reconstruction=17/9, kl=26/9, total=19.6/9))
    assert result['mean_run_reconstruction'] == 2.




def test_selection_uses_five_percent_and_paired_equal_run_losses():
    losses = {16: .12, 32: .104, 64: .1, 128: .101, 256: .103}
    summaries = {str(value): {'best': {'validation': {
        'losses': {'reconstruction': loss},
        'variability': {'fold_seed': [[1, 42], [2, 42]], 'values': {
            'reconstruction': [loss - .001, loss + .001], 'mean_error': [[1, 2, 3], [2, 3, 4]]}}
    }}} for value, loss in losses.items()}
    result = select_smallest(list(losses), summaries)
    assert result['selected'] == 32
    assert result['eligible'] == [32, 64, 128, 256]
    assert result['threshold'] == pytest.approx(.105)
    comparison = result['paired_comparisons'][0]
    assert (comparison['smaller'], comparison['larger']) == (16, 32)
    assert comparison['paired_mean_loss_reduction'] == pytest.approx(.016)
    np.testing.assert_array_equal(comparison['paired_mean_RRMS_reduction'], [0., 0., 0.])
    summaries['256']['best']['validation']['variability']['fold_seed'].reverse()
    with pytest.raises(ValueError, match='pairing differs'):
        select_smallest(list(losses), summaries)




