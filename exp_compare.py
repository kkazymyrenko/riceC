"""Original pipeline vs improved pipeline on the mixed-BC heat problem."""
import numpy as np, time, json, sys
from scipy.optimize import minimize
from heat import HeatProblem, setA, set_b
from qsim import real_amplitudes, brick_ansatz, grow_ansatz, RealCircuit
from solver import StatevectorEvaluator, solve_bfgs, rotosolve_ratio, reconstruct, diagnostics

def report(tag, p, A, bh, ev, r, extra=""):
    x, psi = reconstruct(ev, r.x)
    d = diagnostics(A, bh, x, psi, r.fun)
    row = dict(case=tag, q=p.n, params=len(r.x), evals=ev.n_evals, wall=round(r.wall,2),
               eps_E=d["eps_E"], eps_x=d["eps_x"], infid=d["infidelity"])
    print(f"{tag:34s} q={p.n:2d} m={len(r.x):4d} evals={ev.n_evals:7d} t={r.wall:7.2f}s "
          f"epsE={d['eps_E']:.1e} epsx={d['eps_x']:.1e} 1-F={d['infidelity']:.1e} {extra}", flush=True)
    return row

def original_style(p, A, bh, reps, seed=42):
    """RealAmplitudes, random init in [-pi,pi], BFGS with finite differences (as in rice/vqls.py)."""
    a = real_amplitudes(p.n_x, p.n_y, reps)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, p.n_x, p.n_y))
    th0 = np.random.default_rng(seed).uniform(-np.pi, np.pi, a.n_params)
    t = time.time()
    r = minimize(lambda th: -np.divide(*ev.evaluate(th)), th0, method="BFGS",
                 options=dict(maxiter=3000, gtol=1e-8))
    from solver import Result
    return ev, Result(r.x, r.fun, r.nit, ev.n_evals, [], time.time() - t, r.message)

rows = []
for n in [2, 3, 4]:
    p = HeatProblem(n, n); A = setA(p); _, _, bh = set_b(p)
    # 1 original
    ev, r = original_style(p, A, bh, reps=2 * n)
    rows.append(report("orig: RA rand-init FD-BFGS", p, A, bh, ev, r, r.message[:30]))
    # 2 same ansatz, adjoint gradient, 5 seeds best
    best = None
    for seed in range(5):
        a = real_amplitudes(n, n, 2 * n)
        ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
        th0 = np.random.default_rng(seed).uniform(-np.pi, np.pi, a.n_params)
        r = solve_bfgs(ev, th0)
        if best is None or r.fun < best[1].fun: best = (ev, r)
    rows.append(report("RA rand-init adjoint-BFGS best/5", p, A, bh, *best))
    # 3 identity-init brick, blocked, few layers
    for L in [2, 4]:
        a = brick_ansatz(n, n, L)
        ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
        r = solve_bfgs(ev, np.array(a.theta0))
        rows.append(report(f"brick L={L} id-init adjoint-BFGS", p, A, bh, ev, r))
    a = brick_ansatz(n, n, 4, order="interleaved")
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
    r = solve_bfgs(ev, np.array(a.theta0))
    rows.append(report("brick L=4 interleaved", p, A, bh, ev, r))
    # 4 rotosolve
    a = brick_ansatz(n, n, 4)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
    r = rotosolve_ratio(ev, np.array(a.theta0), sweeps=60, tol=1e-10)
    rows.append(report("brick L=4 Rotosolve-ratio", p, A, bh, ev, r, f"sweeps={r.nit}"))
json.dump(rows, open("results_compare.json", "w"), indent=1)
