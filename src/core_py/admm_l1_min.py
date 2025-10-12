import numpy as np


def soft_thresholding(x, kappa):
    return np.maximum(0, x - kappa) + np.minimum(0, x + kappa)


def admm_l1_min(
    AT_AATinv_b,
    IN_minus_AT_AATinv_A,
    rho,
    max_iter,
    eps_abs,
    eps_rel,
):
    N = AT_AATinv_b.shape[0]
    z = np.zeros(N)
    u = np.zeros(N)
    sqrt_n = np.sqrt(N)

    for _ in range(max_iter):
        x = AT_AATinv_b + IN_minus_AT_AATinv_A @ (z - u)

        z_new = soft_thresholding(x + u, 1 / rho)

        r = x - z_new
        r_norm = np.linalg.norm(r)
        s = rho * (z - z_new)
        s_norm = np.linalg.norm(s)

        eps_pri = sqrt_n * eps_abs + eps_rel * max(
            np.linalg.norm(x),
            np.linalg.norm(z_new),
            r_norm,
        )
        u_next = u + r
        eps_dual = sqrt_n * eps_abs + eps_rel * np.linalg.norm(rho * u_next)

        if r_norm <= eps_pri and s_norm <= eps_dual:
            u = u_next
            z = z_new
            break

        z = z_new
        u = u_next

    return x
