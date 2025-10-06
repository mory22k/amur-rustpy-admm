use ndarray::linalg::general_mat_vec_mul;
use ndarray::{Array1, Array2, Zip};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyfunction]
fn admm_l1_min(
    py: Python<'_>,
    at_aatinv_b: PyReadonlyArray1<'_, f64>,
    at_aatinv_a: PyReadonlyArray2<'_, f64>,
    rho: f64,
    max_iter: usize,
    rtol: f64,
    stol: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let y = at_aatinv_b.as_array();
    let a = at_aatinv_a.as_array();

    let n = y.len();
    if a.shape() != [n, n] {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "AT_AATinv_A must be a square matrix with size matching AT_AATinv_b length.",
        ));
    }

    let mut z = Array1::<f64>::zeros(n);
    let mut u = Array1::<f64>::zeros(n);
    let mut x = Array1::<f64>::zeros(n);
    let mut z_new = Array1::<f64>::zeros(n);
    let mut z_minus_u = Array1::<f64>::zeros(n);
    let inv_rho = 1.0 / rho;
    let rtol_sq = rtol * rtol;
    let stol_sq = stol * stol;

    // Precompute (I - A) to avoid repeated work each iteration.
    let mut i_minus_a = Array2::<f64>::eye(n);
    i_minus_a -= &a;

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

        let mut r_norm_sq = 0.0;
        let mut s_norm_sq = 0.0;

        Zip::from(&mut z_new)
            .and(&x)
            .and(&u)
            .for_each(|z_new_val, &x_val, &u_val| {
                let x_plus_u = x_val + u_val;
                *z_new_val = (x_plus_u - inv_rho).max(0.0) + (x_plus_u + inv_rho).min(0.0);
            });

        Zip::from(&x)
            .and(&z)
            .for_each(|&x_val, &z_val| {
                let r = x_val - z_val;
                r_norm_sq += r * r;
            });

        Zip::from(&z_new)
            .and(&z)
            .for_each(|&z_new_val, &z_val| {
                let s = -rho * (z_new_val - z_val);
                s_norm_sq += s * s;
            });

        if r_norm_sq < rtol_sq && s_norm_sq < stol_sq {
            break;
        }

        z.assign(&z_new);
        Zip::from(&mut u)
            .and(&x)
            .and(&z)
            .for_each(|u_val, &x_val, &z_val| {
                *u_val += x_val - z_val;
            });
    }

    let result = PyArray1::from_vec_bound(py, x.to_vec()).unbind();
    Ok(result)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(admm_l1_min, m)?)?;
    Ok(())
}
