use pyo3::prelude::*;
mod core_rust;

#[pymodule]
fn _core_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_rust::admm_l1_min::admm_l1_min, m)?)?;
    m.add_function(wrap_pyfunction!(core_rust::admm_lasso::admm_lasso, m)?)?;
    Ok(())
}
