use ndarray::linalg::general_mat_vec_mul;
use ndarray::Array1;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub fn admm_lasso(
    py: Python<'_>,
    at_arho_ininv: PyReadonlyArray2<'_, f64>,
    at_arho_ininv_atb: PyReadonlyArray1<'_, f64>,
    z_init: PyReadonlyArray1<'_, f64>,
    u_init: PyReadonlyArray1<'_, f64>,
    alpha: f64,
    rho: f64,
    theta: f64,
    max_iter: usize,
    eps_abs: f64,
    eps_rel: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    if rho <= 0.0 {
        return Err(PyValueError::new_err("rho must be positive"));
    }

    let at_arho_ininv = at_arho_ininv.as_array();
    let at_arho_ininv_atb = at_arho_ininv_atb.as_array();
    let mut z = z_init.as_array().to_owned();
    let mut u = u_init.as_array().to_owned();

    let n = z.len();
    if at_arho_ininv_atb.len() != n {
        return Err(PyValueError::new_err(
            "ATArhoINinv_ATb length must match z_init length",
        ));
    }
    if u.len() != n {
        return Err(PyValueError::new_err(
            "u_init length must match z_init length",
        ));
    }
    if at_arho_ininv.shape() != [n, n] {
        return Err(PyValueError::new_err(
            "ATArhoINinv must be a square matrix whose size matches z_init length",
        ));
    }

    let mut x = Array1::<f64>::zeros(n);
    let mut x_new = Array1::<f64>::zeros(n);
    let mut x_hat = Array1::<f64>::zeros(n);
    let mut z_new = Array1::<f64>::zeros(n);
    let mut temp_vec = Array1::<f64>::zeros(n);
    let mut u_next = Array1::<f64>::zeros(n);

    let alpha_over_rho = alpha / rho;
    let sqrt_n = (n as f64).sqrt();

    for _ in 0..max_iter {
        for i in 0..n {
            temp_vec[i] = z[i] - u[i];
        }

        x_new.assign(&at_arho_ininv_atb);
        general_mat_vec_mul(rho, &at_arho_ininv, &temp_vec, 1.0, &mut x_new);

        for i in 0..n {
            x_hat[i] = theta * x_new[i] + (1.0 - theta) * z[i];
        }

        for i in 0..n {
            let x_hat_plus_u = x_hat[i] + u[i];
            temp_vec[i] = x_hat_plus_u;
            let soft = (x_hat_plus_u - alpha_over_rho).max(0.0)
                + (x_hat_plus_u + alpha_over_rho).min(0.0);
            z_new[i] = soft;
        }

        let mut r_norm_sq = 0.0;
        let mut s_norm_sq = 0.0;
        let mut x_new_norm_sq = 0.0;
        let mut z_new_norm_sq = 0.0;
        let mut rho_u_next_norm_sq = 0.0;

        for i in 0..n {
            let x_val = x_new[i];
            let z_val = z[i];
            let z_new_val = z_new[i];
            let u_val = u[i];
            let r = x_val - z_new_val;
            let s = rho * (z_val - z_new_val);
            let u_next_val = u_val + r;

            u_next[i] = u_next_val;

            r_norm_sq += r * r;
            s_norm_sq += s * s;
            x_new_norm_sq += x_val * x_val;
            z_new_norm_sq += z_new_val * z_new_val;
            let rho_u_val = rho * u_next_val;
            rho_u_next_norm_sq += rho_u_val * rho_u_val;
        }

        let r_norm = r_norm_sq.sqrt();
        let s_norm = s_norm_sq.sqrt();
        let x_norm = x_new_norm_sq.sqrt();
        let z_norm = z_new_norm_sq.sqrt();
        let rho_u_norm = rho_u_next_norm_sq.sqrt();

        let eps_pri = sqrt_n * eps_abs + eps_rel * x_norm.max(z_norm).max(r_norm);
        let eps_dual = sqrt_n * eps_abs + eps_rel * rho_u_norm;

        z.assign(&z_new);
        u.assign(&u_next);
        x.assign(&x_new);

        if r_norm <= eps_pri && s_norm <= eps_dual {
            break;
        }
    }

    Ok(PyArray1::from_vec_bound(py, x.to_vec()).unbind())
}
