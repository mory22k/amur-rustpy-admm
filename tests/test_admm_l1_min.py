import numpy as np
import pytest

from amur import admm_l1_min


def test_admm_l1_min():
    A = np.array([[0.1, 2.0]])
    b = np.array([1.0])
    expected = np.array([0.0, 0.5])

    python_result = admm_l1_min(
        A,
        b,
        rho=1.0,
        max_iter=1000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rust=False,
    )
    np.testing.assert_allclose(python_result, expected, atol=1e-5)

    pytest.importorskip("amur._core_rust", reason="Rust backend not available")
    rust_result = admm_l1_min(
        A,
        b,
        rho=1.0,
        max_iter=1000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rust=True,
    )
    np.testing.assert_allclose(rust_result, python_result, atol=1e-5)
