import numpy as np

def soft_thresholding(x, kappa):
    return np.maximum(0, x - kappa) + np.minimum(0, x + kappa)

def admm_l1_min(AT_AATinv_b, AT_AATinv_A, rho, max_iter, rtol, stol):
    N = AT_AATinv_b.shape[0]

    IN = np.eye(N)
    z = np.zeros(N)
    u = np.zeros(N)

    IN_minus_AT_AATinv_A = IN - AT_AATinv_A

    for i in range(max_iter):
        x = AT_AATinv_b + IN_minus_AT_AATinv_A @ (z - u)

        z_new = soft_thresholding(x + u, 1 / rho)

        r_norm = np.linalg.norm(x - z)
        s_norm = np.linalg.norm(-rho * (z_new - z))
        if r_norm < rtol and s_norm < stol:
            break
        z = z_new

        u = u + x - z

    return x
