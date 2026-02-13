PRD: Primal Revised Simplex Solver with Swappable Direct vs Iterative Basis Solves (Python)

1. Purpose

Build a research-oriented LP solver in Python implementing primal revised simplex where the linear systems with the basis matrix 
B
B can be solved using either:

Direct sparse factorization (LU via SciPy), and
Iterative Krylov methods (e.g., GMRES) with configurable preconditioning (e.g., ILU)
Primary outcome: a clean, instrumented codebase to compare direct vs iterative basis solves per simplex iteration.

2. Goals & Success Criteria

Goals

Implement primal revised simplex for LPs in standard form.
Enable swapping the basis solve backend without changing simplex logic.
Provide metrics per iteration (objective, feasibility, reduced costs, solve residuals, Krylov iterations).
Provide a reproducible test suite and small benchmark runner.
Success criteria (MVP)

Solves a set of small LPs correctly (optimal objective and feasibility within tolerance).
Iterative backend reaches the same solution as direct backend on small problems under tight tolerances.
Logs clearly show, per simplex iteration, whether factorization/solve succeeded and with what residual.
3. Non-Goals (initially)

Full production robustness (anti-cycling strategies beyond basics, advanced scaling, crash bases).
Dual simplex, barrier/IPM, presolve, cut generation.
LU update schemes (Forrest–Tomlin, etc.). (We may add later; MVP can refactor each pivot.)
Handling general infeasible starts (Phase I) unless explicitly added later.
4. Users / Use Cases

Primary user

You (research/dev) running experiments in Cursor.

Use cases

Compare iteration count and runtime between direct LU and GMRES(+ILU) on the same LP.
Study how iterative tolerance affects simplex stability (wrong pivots, infeasibility drift).
Export iteration logs to CSV/JSON for analysis.
5. Problem Statement

Revised simplex requires repeated applications of 
B
−
1
B 
−1
  and 
B
−
⊤
B 
−⊤
 . Standard implementations use direct factorization and updates. This project explores whether iterative methods can replace direct solves, and under what settings they remain stable and efficient.

6. Scope

In-scope (MVP)

Input form:
latex
\min \; c^\top x
\quad \text{s.t.}\quad
Ax \le b,\; x \ge 0,\; b \ge 0.
Convert to standard form by adding slack variables:
latex
A' x' = b,\quad x' \ge 0.
Initial basis: slack variables (feasible start).
Primal revised simplex iterations with:
compute
latex
x_B = B^{-1} b
compute
latex
y = B^{-\top} c_B
reduced costs
latex
\bar c_N = c_N - A_N^\top y
pivot: choose entering variable (Dantzig), ratio test for leaving.
Basis solve backends:
Direct: sparse LU factorization and triangular solves
Iterative: GMRES solves with optional ILU preconditioner
Instrumentation: per-iteration logs and solve residual checks.
Out-of-scope (MVP)

Constraints with 
b
<
0
b<0, equalities, 
≥
≥ constraints (Phase I).
Degeneracy handling beyond simple tolerances; Bland’s rule optional later.
Sophisticated sparse basis updates.
7. Functional Requirements

FR1 — LP input & standardization

Accept 
A
A as sparse matrix, 
b
,
c
b,c as vectors.
Validate dimensions and 
b
≥
0
b≥0 (MVP).
Convert to standard form with slack variables.
FR2 — Simplex solver (primal revised)

Implement primal revised simplex for standard form.
Termination statuses: optimal, unbounded, iter_limit, numerical.
Configurable tolerances:
optimality tolerance for reduced costs
pivot tolerance for ratio test
feasibility/residual tolerance for basis solves
FR3 — Basis abstraction

Maintain basis index set 
B
B.
Provide solve(rhs) for solving:
latex
Bx = \mathrm{rhs}
Provide solve_T(rhs) for solving:
latex
B^\top x = \mathrm{rhs}
Support pivot operation (entering/leaving) and trigger refactor (MVP: every pivot).
FR4 — Direct solve backend

Factor 
B
B using sparse LU.
Provide solves for:
latex
Bx = \mathrm{rhs}
and

latex
B^\top x = \mathrm{rhs}.
FR5 — Iterative solve backend

Solve using GMRES (or similar) for both:
latex
Bx = \mathrm{rhs}
and

latex
B^\top x = \mathrm{rhs}.
Optional ILU preconditioner (rebuild on refactor), e.g.
latex
M \approx B^{-1}.
Provide stats: iteration count, solver info flag, residual norm.
FR6 — Logging & metrics

Per simplex iteration, record:

iteration index
objective value (current/basic)
min reduced cost
entering/leaving variables
ratio test step length
feasibility metrics (examples):
latex
\lVert Bx_B - b \rVert_2
optionally:

latex
\lVert Ax - b \rVert_2
for iterative solves: GMRES iters, residual norm, convergence info
Export formats:

Console logs (MVP)
Structured list of dicts for later CSV/JSON export (recommended)
FR7 — Tests

Unit tests for standardization and small LP solves.
Comparative test: direct vs iterative should match objective within tolerance on small LPs.
8. Non-Functional Requirements

Python 3.10+
Deterministic runs where possible (control random seeds if generating LPs)
Reasonable performance for small-to-medium sparse LPs (research-grade)
Clear code organization and docstrings for Cursor-assisted iteration
9. Algorithmic Details (MVP)

LP Form

Start from:

latex
\min \; c^\top x
\quad \text{s.t.}\quad
Ax \le b,\; x \ge 0,\; b \ge 0.
Convert with slacks 
s
≥
0
s≥0:

latex
\min \; \begin{bmatrix}c\\0\end{bmatrix}^\top
\begin{bmatrix}x\\s\end{bmatrix}
\quad \text{s.t.}\quad
\begin{bmatrix}A & I\end{bmatrix}
\begin{bmatrix}x\\s\end{bmatrix} = b,\;
\begin{bmatrix}x\\s\end{bmatrix} \ge 0.
Iteration steps

Basis and nonbasis definition:
latex
B = A[:, B_{\text{idx}}]
latex
N = \{1,\dots,n\}\setminus B_{\text{idx}}.
Compute basic values:
latex
x_B = B^{-1} b.
Compute dual multipliers:
latex
B^\top y = c_B
\quad\Rightarrow\quad
y = B^{-\top}c_B.
Reduced costs:
latex
\bar c_N = c_N - A_N^\top y.
Optimality test:
latex
\min(\bar c_N) \ge -\epsilon
\quad\Rightarrow\quad
\text{optimal.}
Choose entering variable (Dantzig):
latex
j = \arg\min_{k\in N} \bar c_k.
Direction:
latex
d = B^{-1} a_j.
Unboundedness test:
latex
d \le 0 \; (\text{componentwise})
\quad\Rightarrow\quad
\text{unbounded.}
Ratio test (leaving):
latex
i = \arg\min_{r:\; d_r > 0} \frac{x_{B,r}}{d_r}.
Pivot and refactor.
Numerical safeguards (MVP)

Check solve residuals:
latex
\lVert Bx_B - b \rVert_2
and (optional):

latex
\lVert B^\top y - c_B \rVert_2.
If residual too large or iterative solver fails: return numerical or trigger refactor/retry (later enhancement)
10. Interfaces / APIs

Proposed top-level API

to_standard_form_with_slacks(LP_LEQ) -> LP_STD
primal_revised_simplex(lp_std, solver_backend, config...) -> SolveResult
DirectLUSolver()
IterativeSolver(tol=..., use_ilu=..., ...)
Data outputs

SolveResult(status, x, obj, iters, log_records=...) (log_records optional but recommended)
11. Configuration Parameters

max_iters
opt_tol (reduced cost optimality)
pivot_tol (positivity threshold in ratio test)
Iterative solver:
tol (GMRES relative tolerance)
maxiter
use_ilu, ilu_drop_tol, ilu_fill_factor
Logging:
log=True/False
collect_logs=True/False
12. Milestones

M1 — MVP (correctness first)

Slack conversion
Direct LU backend
Primal simplex with refactor every pivot
2–3 small LP tests
M2 — Iterative backend + instrumentation

GMRES backend + optional ILU
Record per-iteration iterative stats
Compare results vs direct on tests
M3 — Experiment harness

CLI or notebook runner
Export logs to CSV/JSON
A few medium sparse LPs for stress testing
13. Risks & Mitigations

Iterative instability causes wrong pivots → add residual checks, tighten tolerances, optionally retry with direct LU.
Degeneracy/cycling → add Bland’s rule option and perturbation later.
Performance (refactor every pivot is slow) → later add refactor frequency controls or basis update schemes.

Technical architecture 

High-level components

Data ingestion
Load LPs from .mps
Convert to internal model (sparse 
A
A, vectors 
b
,
c
b,c, bounds, row senses)
Model normalization
MVP path: restrict/transform to the form below (or fail fast)
Solver core
Primal revised simplex loop (pricing, ratio test, pivot, termination)
Basis manager (tracks basis indices, builds/factors 
B
B, refactor policy)
Linear system backends
Direct sparse LU
Iterative GMRES(+ILU), with stats
Instrumentation
Iteration records, backend stats, residual checks
Export results/logs to JSON/CSV
CLI / scripts
Solve one .mps, batch a folder, compare backends, write reports
Folder structure (recommended)

markdown
simplex-krylov/
  README.md
  pyproject.toml
  .gitignore

  src/
    simplex_krylov/
      __init__.py

      config.py
      types.py
      lp_model.py

      io/
        __init__.py
        mps.py

      preprocess/
        __init__.py
        standardize.py
        validate.py
        scaling.py

      solvers/
        __init__.py
        primal_simplex.py
        basis.py
        pricing.py
        pivot_rules.py

      linsolve/
        __init__.py
        base.py
        direct_lu.py
        iterative_gmres.py

      logging/
        __init__.py
        records.py
        exporters.py

      utils/
        __init__.py
        sparse.py
        timers.py

  scripts/
    solve_one.py
    batch_run.py
    compare_backends.py

  tests/
    test_mps_read_smoke.py
    test_standardize_slacks.py
    test_small_lp_direct.py
    test_iter_vs_direct.py
Key Python libraries

Required

numpy
scipy (scipy.sparse, scipy.sparse.linalg)
pytest
For .mps parsing (choose one)

highspy (recommended for robustness), or
an MPS parser like pymps (may be less complete depending on MPS variants)
Optional: pandas, ruff, mypy

Virtual environment setup (copyable)

Option A: built-in venv

bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install -U pip
pip install -e .[dev]
Data layout (separate folder; .mps)

Example:

bash
/path/to/lp_data/
  netlib/
    afiro.mps
    sc105.mps
  misc/
    myproblem.mps
Mathematical model & solver equations (copyable LaTeX codes)

MVP accepted input form

latex
\min \; c^\top x
\quad \text{s.t.}\quad
Ax \le b,\; x \ge 0,\; b \ge 0.
Standard form conversion with slacks

Introduce slack variables 
s
≥
0
s≥0:

latex
\min \; \begin{bmatrix}c\\0\end{bmatrix}^\top
\begin{bmatrix}x\\s\end{bmatrix}
\quad \text{s.t.}\quad
\begin{bmatrix}A & I\end{bmatrix}
\begin{bmatrix}x\\s\end{bmatrix} = b,\;
\begin{bmatrix}x\\s\end{bmatrix} \ge 0.
Basis definition

latex
B = A[:, B_{\mathrm{idx}}]
Basis solves (backend interface)

solve(rhs) corresponds to:

latex
Bx = \mathrm{rhs}
solve_T(rhs) corresponds to:

latex
B^\top x = \mathrm{rhs}
Primal revised simplex iteration equations

Basic solution:

latex
x_B = B^{-1} b,\qquad x_N = 0.
Dual multipliers:

latex
B^\top y = c_B
\quad\Rightarrow\quad
y = B^{-\top} c_B.
Reduced costs:

latex
\bar c_N = c_N - A_N^\top y.
Optimality condition:

latex
\min(\bar c_N) \ge -\varepsilon_{\mathrm{opt}}
\quad\Rightarrow\quad
\text{optimal.}
Entering variable (Dantzig rule):

latex
j = \arg\min_{k\in N} \bar c_k.
Direction:

latex
d = B^{-1} a_j.
Unboundedness test:

latex
d \le 0 \; (\text{componentwise})
\quad\Rightarrow\quad
\text{unbounded.}
Ratio test (leaving variable):

latex
i = \arg\min_{r:\; d_r > \varepsilon_{\mathrm{pivot}}} \frac{x_{B,r}}{d_r}.
Iterative-solver-specific residual checks

Basis residual:

latex
r_b = b - Bx_B,\qquad \|r_b\|_2 \le \varepsilon_{\mathrm{resid}}.
Transpose residual (optional but recommended for GMRES):

latex
r_c = c_B - B^\top y,\qquad \|r_c\|_2 \le \varepsilon_{\mathrm{resid}}.
Optional preconditioner statement

latex
M \approx B^{-1}.
Potential implementation challenges (with copyable LaTeX where relevant)

MPS generality vs MVP restrictions

MPS often includes equalities and 
≥
≥ constraints, and nontrivial bounds.
If you extend beyond MVP, you’ll need standardization/Phase I.
Need for Phase I

Slack-feasible start requires 
b
≥
0
b≥0 and compatible row senses.
Otherwise you need artificials to find a feasible basis.
Degeneracy & cycling

May require Bland’s rule / perturbation later.
Iterative solve accuracy

Inexact solves can corrupt reduced costs and pivots; residual checks + fallback help.
Performance

Refactor-every-pivot is slow; updates or refactor frequency controls come later.