import numpy as np


def soft_thresholding(x, kappa):
    return np.maximum(0, x - kappa) + np.minimum(0, x + kappa)


def admm_lasso(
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
):
    z = z_init
    u = u_init
    sqrt_n = np.sqrt(z.size)

    for _ in range(max_iter):
        # update x
        x_new = ATArhoINinv_ATb + rho * ATArhoINinv @ (z - u)

        # update z
        x_hat = theta * x_new + (1 - theta) * z  # over-relaxation
        z_new = soft_thresholding(x_hat + u, alpha / rho)

        # update u
        r = x_new - z_new
        r_norm = np.linalg.norm(r)
        s = rho * (z - z_new)
        s_norm = np.linalg.norm(s)

        eps_pri = sqrt_n * eps_abs + eps_rel * max(
            np.linalg.norm(x_new),
            np.linalg.norm(z_new),
            r_norm,
        )
        u_next = u + r
        eps_dual = sqrt_n * eps_abs + eps_rel * np.linalg.norm(rho * u_next)

        z = z_new
        u = u_next
        x = x_new

        if r_norm <= eps_pri and s_norm <= eps_dual:
            break

    return x
