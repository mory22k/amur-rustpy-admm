use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Zip};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyfunction]
pub fn admm_l1_min(
    py: Python<'_>,
    at_aatinv_b: PyReadonlyArray1<'_, f64>,
    in_minus_at_aatinv_a: PyReadonlyArray2<'_, f64>,
    rho: f64,
    max_iter: usize,
    eps_abs: f64,
    eps_rel: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let y = at_aatinv_b.as_array();
    let i_minus_a = in_minus_at_aatinv_a.as_array();

    let n = y.len();
    let sqrt_n = (n as f64).sqrt();

    let mut z = Array1::<f64>::zeros(n);
    let mut u = Array1::<f64>::zeros(n);
    let mut x = Array1::<f64>::zeros(n);
    let mut z_new = Array1::<f64>::zeros(n);
    let mut z_minus_u = Array1::<f64>::zeros(n);
    let mut u_next = Array1::<f64>::zeros(n);
    let inv_rho = 1.0 / rho;

    for _ in 0..max_iter {
        // Precompute z - u once per iteration.
        Zip::from(&mut z_minus_u)
            .and(&z)
            .and(&u)
            .for_each(|zmu, &z_val, &u_val| {
                *zmu = z_val - u_val;
            });

        // Compute x = y + (I - A) @ (z - u)
        x.assign(&y);
        general_mat_vec_mul(1.0, &i_minus_a, &z_minus_u, 1.0, &mut x);

        let mut x_norm_sq = 0.0;
        for &x_val in x.iter() {
            x_norm_sq += x_val * x_val;
        }

        Zip::from(&mut z_new)
            .and(&x)
            .and(&u)
            .for_each(|z_new_val, &x_val, &u_val| {
                let x_plus_u = x_val + u_val;
                *z_new_val = (x_plus_u - inv_rho).max(0.0) + (x_plus_u + inv_rho).min(0.0);
            });

        let mut r_norm_sq = 0.0;
        let mut s_norm_sq = 0.0;
        let mut z_new_norm_sq = 0.0;
        let mut rho_u_next_norm_sq = 0.0;

        Zip::from(&mut u_next)
            .and(&z_new)
            .and(&x)
            .and(&z)
            .and(&u)
            .for_each(|u_next_val, &z_new_val, &x_val, &z_val, &u_val| {
                z_new_norm_sq += z_new_val * z_new_val;
                let r = x_val - z_new_val;
                r_norm_sq += r * r;
                *u_next_val = u_val + r;
                let rho_u_val = rho * *u_next_val;
                rho_u_next_norm_sq += rho_u_val * rho_u_val;
                let s = rho * (z_val - z_new_val);
                s_norm_sq += s * s;
            });

        let r_norm = r_norm_sq.sqrt();
        let s_norm = s_norm_sq.sqrt();
        let x_norm = x_norm_sq.sqrt();
        let z_new_norm = z_new_norm_sq.sqrt();
        let rho_u_next_norm = rho_u_next_norm_sq.sqrt();

        let eps_pri = sqrt_n * eps_abs + eps_rel * x_norm.max(z_new_norm).max(r_norm);
        let eps_dual = sqrt_n * eps_abs + eps_rel * rho_u_next_norm;

        if r_norm <= eps_pri && s_norm <= eps_dual {
            z.assign(&z_new);
            u.assign(&u_next);
            break;
        }

        z.assign(&z_new);
        u.assign(&u_next);
    }

    let result = PyArray1::from_vec_bound(py, x.to_vec()).unbind();
    Ok(result)
}
