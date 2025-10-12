# amur: an ADMM solver in Rust with Python bindings

A small alternating direction method of multipliers (ADMM) solver written in Rust and exposed to Python.

Currently `amur` targets simple L1-minimization problems and relies on Rust for the heavy linear algebra steps while keeping a minimal Python interface.

## Dependencies

- Python 3.13 or newer
    - numpy (>= 2.3.3)
    - matplotlib (>= 3.10.6, optional for plotting examples)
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

## Example code

See the [notebooks](notebooks) directory for example usage.
