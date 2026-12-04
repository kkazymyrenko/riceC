"""Multigrid + layer-wise staircase growth vs single-level, 4..12 qubits."""
import numpy as np, json, sys
from heat import HeatProblem, setA, set_b
from qsim import staircase_ansatz, grow_staircase, _staircase, chain, RealCircuit
from solver import StatevectorEvaluator, solve_bfgs, solve_gauss_newton, reconstruct, diagnostics

def run_level(p, a, th, inner, extra_layers, rng, kick=1e-2):
    """optimise, then add staircases one at a time (layer-wise growth)."""
    A = setA(p); _, _, bh = set_b(p); tot = 0
    for k in range(extra_layers + 1):
        if k:
            m0 = a.n_params; _staircase(a, chain(p.n_x, p.n_y))
            th = np.concatenate([th, kick * rng.standard_normal(a.n_params - m0)])
        ev = StatevectorEvaluator(A, bh, RealCircuit(a, p.n_x, p.n_y))
        r = inner(ev, th); th = r.x; tot += ev.n_evals
    d = diagnostics(A, bh, *reconstruct(ev, th), r.fun)
    return a, th, tot, d

def mg(nmax, inner, layers_per_level=1, tag=""):
    rng = np.random.default_rng(0)
    a = staircase_ansatz(1, 1, 1); th = np.array(a.theta0); cum = 0; rows = []
    for n in range(1, nmax + 1):
        p = HeatProblem(n, n)
        if n > 1:
            a, th = grow_staircase(a, th, n - 1, n - 1, 1, 1, layers=0)
            A = setA(p); _, _, bh = set_b(p)
            ev0 = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
            E0 = -np.divide(*ev0.evaluate(th))
            d0 = diagnostics(A, bh, *reconstruct(ev0, th), E0)["eps_E"]
        else:
            d0 = float("nan")
        a, th, ne, d = run_level(p, a, th, inner, layers_per_level if n > 1 else 0, rng)
        cum += ne
        rows.append(dict(method=tag, q=2*n, m=a.n_params, prolong_epsE=d0, evals=ne, cum=cum, **d))
        print(f"  {tag} {2*n:2d}q m={a.n_params:4d} after-prolongation epsE={d0:.1e} -> epsE={d['eps_E']:.1e} "
              f"epsx={d['eps_x']:.1e} 1-F={d['infidelity']:.1e} evals={ne} cum={cum}", flush=True)
    return rows

GN = lambda ev, t: solve_gauss_newton(ev, t, maxiter=60)
BF = lambda ev, t: solve_bfgs(ev, t, maxiter=1500)
rows = []
rows += mg(6, GN, 1, "MG+GN")
rows += mg(6, BF, 1, "MG+BFGS")
json.dump(rows, open("results_multigrid.json", "w"), indent=1, default=float)
