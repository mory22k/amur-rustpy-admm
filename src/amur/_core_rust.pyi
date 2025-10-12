import numpy as np
import numpy.typing as npt

def admm_l1_min(
    AT_AATinv_b: npt.NDArray[np.float64],
    IN_minus_AT_AATinv_A: npt.NDArray[np.float64],
    rho: float,
    max_iter: int,
    eps_abs: float,
    eps_rel: float,
) -> npt.NDArray[np.float64]: ...

def admm_lasso(
    ATArhoINinv: npt.NDArray[np.float64],
    ATArhoINinv_ATb: npt.NDArray[np.float64],
    z_init: npt.NDArray[np.float64],
    u_init: npt.NDArray[np.float64],
    alpha: float,
    rho: float,
    theta: float,
    max_iter: int,
    eps_abs: float,
    eps_rel: float,
) -> npt.NDArray[np.float64]: ...
