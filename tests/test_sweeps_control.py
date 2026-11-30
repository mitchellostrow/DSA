"""
Sweeps over the control models (DMDc, SubspaceDMDc) with the default (n_delays, rank) grid.
"""

import numpy as np
import pytest

from DSA.sweeps import DefaultSweeper, sweep_ranks_delays


@pytest.fixture
def controlled_data():
    rng = np.random.default_rng(0)
    return rng.standard_normal((6, 80, 4)), rng.standard_normal((6, 80, 2))


@pytest.mark.parametrize("model_class", ["DMDc", "SubspaceDMDc"])
def test_default_sweeper_control_models(controlled_data, model_class):
    X, U = controlled_data
    sweeper = DefaultSweeper(X, param1_values=[1, 2], param2_values=[2, 4],
                             model_class=model_class, control_data=U)
    sweeper.sweep()
    assert sweeper.aics.shape == (2, 2)
    assert np.isfinite(sweeper.aics).all()
    assert np.isfinite(sweeper.mases).all()


def test_dmdc_sweep_sets_output_rank(controlled_data):
    X, U = controlled_data
    sweeper = DefaultSweeper(X, param1_values=[2], param2_values=[3],
                             model_class="DMDc", control_data=U)
    model = sweeper.make_model(2, 3)
    assert model.rank_output == 3
    assert model.A_v.shape == (3, 3)
    assert sweeper.get_rank(model) == 3


def test_sweep_ranks_delays_dmdc(controlled_data):
    X, U = controlled_data
    aics, mases, nnormals = sweep_ranks_delays(
        X, [1, 2], [2, 4], control_data=U, model_class="DMDc", return_residuals=False)
    assert aics.shape == (2, 2)
    assert np.isfinite(aics).all()
