# amur: an ADMM solver in Rust with Python bindings

A small alternating direction method of multipliers (ADMM) solver written in Rust and exposed to Python.

## Features

- ADMM solver for basis pursuit / L1-minimization via `amur.admm_l1_min`
- ADMM solver for Lasso via `amur.admm_lasso`, with shared Python and Rust implementations
- Optional precomputation hooks so you can reuse matrix factorizations across solves
- Pure Python fallback for environments without the Rust extension

## Dependencies

- Python 3.13 or newer
    - numpy (>= 2.3.3)
- Rust toolchain with edition 2021 support
    - Crates: pyo3 (0.22), numpy (0.22), ndarray (0.16)
- mise-en-place version manager https://mise.jdx.dev/

## Setup

Clone the repository:
```bash
git clone
cd amur-rustpy-admm
```

Install Rust and Python dependencies using `mise`:
```bash
mise trust
mise install
```

Build the package:
```bash
uv sync
uv run maturin develop --release
```

Enjoy!

## Usage

```python
import numpy as np
from amur import admm_l1_min, admm_lasso

# Underdetermined system Ax = b with sparse solution
A = np.array([[0.1, 2.0]])
b = np.array([1.0])
x_l1 = admm_l1_min(A, b, rho=1.0)

# Lasso regression minimize ||Ax - b||_2^2 + alpha * ||x||_1
A = np.array([[0.8, -0.3], [0.5, 1.2]])
b = np.array([0.5, -1.0])
x_lasso = admm_lasso(A, b, alpha=0.2, rho=1.0)
```

When solving multiple problems with the same `A`, precompute `ATArhoINinv` and `ATb` once and pass them into `admm_lasso` to skip repeated inversions. Set `rust=False` if you want to force the pure Python implementation.

## Example code

See the [notebooks](notebooks) directory for example usage.
