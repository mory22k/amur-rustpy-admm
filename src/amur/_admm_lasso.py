from amur._core_py import admm_lasso as admm_lasso_py

try:
    from amur import _core_rust as _core_rust_mod
except ImportError:  # pragma: no cover - handled via runtime availability
    _core_rust_mod = None
import numpy as np
import numpy.typing as npt


def admm_lasso(
    A: npt.NDArray,
    b: npt.NDArray,
    alpha: float,
    ATArhoINinv: npt.NDArray | None = None,
    ATb: npt.NDArray | None = None,
    z_init: npt.NDArray | None = None,
    u_init: npt.NDArray | None = None,
    rho: float | None = None,
    theta: float = 1.5,
    max_iter: int = 5000,
    eps_abs: float = 1e-4,
    eps_rel: float = 1e-4,
    rust: bool = True,
):
    """
    Solve L1-regularized least squares (Lasso) problem using the ADMM algorithm.
    """

    N = A.shape[1]
    if ATArhoINinv is None:
        IN = np.eye(N)
        if rho is None:
            rho = np.trace(A.T @ A) / N
        ATArhoINinv = np.linalg.inv(A.T @ A + rho * IN)
    if ATb is None:
        ATb = A.T @ b

    if ATArhoINinv is not None and rho is None:
        raise ValueError("If ATArhoINinv is provided, rho must also be provided.")

    if z_init is None:
        z_init = np.zeros(N)
    if u_init is None:
        u_init = np.zeros(N)

    ATArhoINinv_ATb = ATArhoINinv @ ATb

    ATArhoINinv = np.asarray(ATArhoINinv, dtype=np.float64)
    ATArhoINinv_ATb = np.asarray(ATArhoINinv_ATb, dtype=np.float64)
    z_init = np.asarray(z_init, dtype=np.float64)
    u_init = np.asarray(u_init, dtype=np.float64)
    rho = float(rho)

    if rust and _core_rust_mod is not None and hasattr(_core_rust_mod, "admm_lasso"):
        return _core_rust_mod.admm_lasso(
            ATArhoINinv,
            ATArhoINinv_ATb,
            z_init,
            u_init,
            alpha,
            rho,
            theta,
            max_iter,
            eps_abs,
            eps_rel,
        )

    return admm_lasso_py(
        ATArhoINinv,
        ATArhoINinv_ATb,
        z_init,
        u_init,
        alpha,
        rho,
        theta,
        max_iter,
        eps_abs,
        eps_rel,
    )
