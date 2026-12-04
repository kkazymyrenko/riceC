"""Demo: 2D steady heat equation, Dirichlet (left, bottom) + homogeneous
Neumann (right, top), uniform source, solved with the improved VQLS:
cell-centred operator, |b> = H^n, staircase (MPS-like) ansatz, analytic
gradients, multigrid continuation with layer-wise growth.

    python main.py --levels 4 --plot
"""
import argparse

import numpy as np

from heat import HeatProblem, setA, set_b, to_field
from qsim import staircase_ansatz, grow_staircase, _staircase, chain, RealCircuit
from solver import (StatevectorEvaluator, solve_bfgs, solve_gauss_newton,
                    reconstruct, diagnostics)


def solve_heat(n_final=4, optimizer="bfgs", layers_per_level=1, seed=0, verbose=True, **pkw):
    inner = (lambda ev, t: solve_bfgs(ev, t, maxiter=1500)) if optimizer == "bfgs" \
        else (lambda ev, t: solve_gauss_newton(ev, t, maxiter=60))
    rng = np.random.default_rng(seed)
    a = staircase_ansatz(1, 1, 1)
    th = np.array(a.theta0)
    for n in range(1, n_final + 1):
        p = HeatProblem(n, n, **pkw)
        A = setA(p); b, B, bh = set_b(p)
        if n > 1:                                   # prolongate coarse solution
            a, th = grow_staircase(a, th, n - 1, n - 1, 1, 1, layers=0)
        for k in range(layers_per_level + 1 if n > 1 else 1):
            if k:                                   # layer-wise growth
                m0 = a.n_params
                _staircase(a, chain(n, n))
                th = np.concatenate([th, 1e-2 * rng.standard_normal(a.n_params - m0)])
            ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
            r = inner(ev, th)
            th = r.x
        x_hat, psi = reconstruct(ev, th)
        d = diagnostics(A, bh, x_hat, psi, r.fun)
        if verbose:
            print(f"{2 * n:2d} qubits ({2**n}x{2**n}), {a.n_params:4d} params: "
                  f"eps_E={d['eps_E']:.1e} eps_x={d['eps_x']:.1e} 1-F={d['infidelity']:.1e}")
    return p, B * x_hat, d, a, th


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--optimizer", default="bfgs", choices=["bfgs", "gn"])
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    p, u, d, a, th = solve_heat(args.levels, args.optimizer)
    import scipy.sparse.linalg as spla
    A = setA(p); b, B, _ = set_b(p)
    u_ref = spla.spsolve(A.tocsc(), b)
    print("mean temperature  VQLS %.6f  classical %.6f" % (u.mean(), u_ref.mean()))
    print("max  temperature  VQLS %.6f  classical %.6f" % (u.max(), u_ref.max()))

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        ext = [0, p.L_x, 0, p.L_y]
        for k, (F, t) in enumerate([(to_field(p, u), "VQLS"), (to_field(p, u_ref), "classical"),
                                    (to_field(p, u - u_ref), "difference")]):
            im = ax[k].imshow(F.T, origin="lower", extent=ext, cmap="inferno" if k < 2 else "RdBu_r")
            ax[k].set_title(t); fig.colorbar(im, ax=ax[k])
        plt.tight_layout(); plt.savefig("heat_solution.png", dpi=140)
        print("saved heat_solution.png")
