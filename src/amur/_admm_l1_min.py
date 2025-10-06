from amur._core_py import admm_l1_min as admm_l1_min_py
from amur._core import admm_l1_min as admm_l1_min_rust
import numpy as np

def admm_l1_min(A, b, AT_AATinv_b=None, AT_AATinv_A=None, rho=1.0, max_iter=5000, rtol=1e-4, stol=1e-4, rust=True):
    """
    Solve the L1-regularized least squares problem using ADMM.

    This function solves the optimization problem:

        minimize 0.5 * ||Ax - b||_2^2 + ||x||_1
    using the Alternating Direction Method of Multipliers (ADMM).
    The implementation leverages precomputed matrices to enhance performance.
    """

    if AT_AATinv_b is None or AT_AATinv_A is None:
        AATinv = np.linalg.inv(A @ A.T)
    if AT_AATinv_b is None:
        AT_AATinv_b = A.T @ AATinv @ b
    if AT_AATinv_A is None:
        AT_AATinv_A = A.T @ AATinv @ A

    if rust:
        return admm_l1_min_rust(AT_AATinv_b, AT_AATinv_A, rho, max_iter, rtol, stol)
    else:
        return admm_l1_min_py(AT_AATinv_b, AT_AATinv_A, rho, max_iter, rtol, stol)
