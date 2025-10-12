import numpy as np
import pytest

from amur import admm_lasso


def test_admm_lasso_matches_python():
    A = np.array([[0.8, -0.3], [0.5, 1.2]])
    b = np.array([0.5, -1.0])
    alpha = 0.2

    python_result = admm_lasso(
        A,
        b,
        alpha=alpha,
        max_iter=2000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rust=False,
    )

    core_rust = pytest.importorskip("amur._core_rust", reason="Rust backend not available")
    if not hasattr(core_rust, "admm_lasso"):
        pytest.skip("Rust backend missing admm_lasso function")
    rust_result = admm_lasso(
        A,
        b,
        alpha=alpha,
        max_iter=2000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rust=True,
    )

    np.testing.assert_allclose(rust_result, python_result, atol=1e-6)
