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
