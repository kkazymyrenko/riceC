# VQLS for the 2D steady heat equation (mixed Dirichlet / Neumann)

-Δu = f on [0,1]², u = g on left and bottom edges, ∂u/∂n = 0 on right and top edges.

| file | content |
|---|---|
| `heat.py` | `HeatProblem` config, cell-centred mixed-BC operator `setA` (Kronecker sum), `set_b` with Dirichlet lifting, Schmidt-spectrum tool |
| `qsim.py` | fast real statevector simulator, ansätze (`real_amplitudes` = Qiskit's, identity-initialised `brick_ansatz`, `staircase_ansatz`), multigrid `grow_*`, adjoint gradient, Jacobian |
| `solver.py` | `StatevectorEvaluator` (p, d, analytic gradient), L-BFGS-B, `rotosolve_ratio` (exact coordinate update, hardware-friendly), `solve_gauss_newton` (A-metric natural gradient), `multigrid`, diagnostics |
| `measure.py` | hardware estimators: p from one circuit, d from `max(n_x,n_y)+1` circuits measuring squared differences (no Pauli decomposition) |
| `main.py` | demo: `python main.py --levels 5 --plot` |
| `vqls_legacy.py` | the original `rice/vqls.py` with only the bug fixes |
| `exp_*.py`, `results_*.json` | experiments behind the report |
| `tests/` | `pytest -q tests` (includes bit-exact checks against Qiskit) |

Qubit convention: flat index `i = ix*Ny + iy`, y register = low qubits (Qiskit little endian), as in the original code.
Requires numpy, scipy, qiskit ≥ 2.1 (tested on 2.6.3), matplotlib for plots.
