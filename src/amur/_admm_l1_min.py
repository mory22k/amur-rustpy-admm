from amur._core_py import admm_l1_min as admm_l1_min_py
from amur._core_rust import admm_l1_min as admm_l1_min_rust
import numpy as np


def admm_l1_min(
    A,
    b,
    AT_AATinv_b=None,
    AT_AATinv_A=None,
    rho=1.0,
    max_iter=5000,
    eps_abs=1e-4,
    eps_rel=1e-3,
    rust=True,
):
    """
    Solve the L1-norm minimization problem using the ADMM algorithm.
    """

    if AT_AATinv_b is None or AT_AATinv_A is None:
        AATinv = np.linalg.inv(A @ A.T)
    if AT_AATinv_b is None:
        AT_AATinv_b = A.T @ AATinv @ b
    if AT_AATinv_A is None:
        AT_AATinv_A = A.T @ AATinv @ A

    N = AT_AATinv_b.shape[0]
    IN = np.eye(N)
    IN_minus_AT_AATinv_A = IN - AT_AATinv_A

    if rust:
        return admm_l1_min_rust(
            AT_AATinv_b,
            IN_minus_AT_AATinv_A,
            rho,
            max_iter,
            eps_abs,
            eps_rel,
        )
    else:
        return admm_l1_min_py(
            AT_AATinv_b,
            IN_minus_AT_AATinv_A,
            rho,
            max_iter,
            eps_abs,
            eps_rel,
        )
