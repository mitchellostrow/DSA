import pytest
import numpy as np
from DSA.preprocessing import nonlinear_dimensionality_reduction


@pytest.mark.parametrize("kernel_kwargs", [{}, {"kernel": "rbf"}, {"kernel": "poly", "degree": 2}])
def test_kernel_pca_accepts_kernel_kwarg(kernel_kwargs):
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 30, 4))
    reduced = nonlinear_dimensionality_reduction(
        data,
        method="kernel_pca",
        n_components=2,
        nystrom_components=20,
        random_state=0,
        **kernel_kwargs,
    )
    assert reduced.shape == (2, 30, 2)
