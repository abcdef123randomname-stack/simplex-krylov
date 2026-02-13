# simplex-krylov

A research-oriented LP solver implementing **primal revised simplex** with swappable basis-solve backends:

- **Direct**: Sparse LU factorization (`scipy.sparse.linalg.splu`)
- **Iterative (Krylov)**: GMRES, BiCGSTAB, LGMRES, CGS, GCROT(m,k) — each with optional ILU preconditioning

The primary goal is to provide a clean, instrumented codebase for comparing direct vs iterative basis solves per simplex iteration, with automated benchmarking against HiGHS.

## Accepted LP Form

```
min  c'x
s.t. Ax <= b,  x >= 0,  b >= 0
```

Internally converted to standard form with slack variables (Big-M method).

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]

# Run tests
pytest

# Solve an MPS file
python scripts/solve_one.py /path/to/problem.mps

# Compare backends on a single problem
python scripts/compare_backends.py /path/to/problem.mps

# Run full benchmark suite (built-in problems + optional MPS files)
python scripts/benchmark.py --output results.xlsx
python scripts/benchmark.py problem.mps --output results.xlsx
python scripts/benchmark.py --mps-dir /path/to/mps/ --output results.xlsx
```

### Benchmark Options

```
--max-iters N          Max simplex iterations (default: 10000)
--accuracy-tol TOL     Pass/fail tolerance vs HiGHS (default: 1e-6)
--big-m M              Big-M penalty for artificials (default: 1e6)
--obj-rel-gap TOL      Stop when relative obj change < TOL (disabled by default)
--obj-gap-window N     Look-back window for obj convergence (default: 50)
--no-progress          Disable progress bars
```

## Project Structure

```
src/simplex_krylov/
  config.py            — solver & iterative-solver configuration dataclasses
  types.py             — core data types (LP, SolveResult, SolveStatus, etc.)
  lp_model.py          — LP model helpers

  io/mps.py            — MPS file parser
  preprocess/           — standardize, validate, scaling
  solvers/              — primal simplex, basis manager, pricing, pivot rules
  linsolve/             — basis-solve backends (direct LU, iterative Krylov)
  benchmark/            — benchmark runner, HiGHS reference solver, Excel export
  logging/              — iteration records, CSV/JSON export
  utils/                — sparse helpers, timers, progress bar

scripts/
  benchmark.py          — full benchmark suite with Excel export
  solve_one.py          — solve a single MPS file
  compare_backends.py   — quick direct vs iterative comparison
  batch_run.py          — batch solve multiple MPS files

tests/                  — pytest test suite
```

## Configuration

### SolverConfig (see `config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_iters` | 10000 | Iteration limit |
| `opt_tol` | 1e-8 | Optimality tolerance for reduced costs |
| `pivot_tol` | 1e-8 | Positivity threshold in ratio test |
| `feas_tol` | 1e-8 | Feasibility / residual tolerance |
| `obj_rel_gap` | None | Relative objective convergence tolerance (disabled by default) |
| `obj_gap_window` | 50 | Look-back window for objective convergence |
| `progress` | False | Display a live progress bar during solving |

### IterativeSolverConfig

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | GMRES | Krylov method: GMRES, BiCGSTAB, LGMRES, CGS, GCROTMK |
| `tol` | 1e-10 | Krylov solver relative tolerance |
| `maxiter` | 200 | Max Krylov iterations per basis solve |
| `use_ilu` | True | Enable ILU preconditioner |
| `ilu_drop_tol` | 1e-4 | Drop tolerance for ILU factorization |
| `ilu_fill_factor` | 10.0 | Fill factor for ILU factorization |

## Built-in Benchmark Problems

The benchmark script includes three built-in test LPs of increasing size:

| Problem | Variables | Constraints | Density | Notes |
|---------|-----------|-------------|---------|-------|
| `random_50x25` | 50 | 25 | 25% | Small, well-conditioned |
| `random_100x50` | 100 | 50 + 100 UB | ~1% | Sparse with variable upper bounds |
| `random_500x250` | 500 | 250 + 500 UB | ~1% | Larger sparse problem |

All problems are generated with known feasible points to guarantee feasibility and explicit variable upper bounds to guarantee boundedness.

## License

MIT — see [LICENSE](LICENSE) for details.
