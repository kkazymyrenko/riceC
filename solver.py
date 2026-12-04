"""Variational energy solver  E(θ) = -p/d,  p = <b|ψ>^2,  d = <ψ|A|ψ>.

E_min = -b^T A^{-1} b  and  E - E_min = ||x_θ - x*||_A^2  (design note eq. 6).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from qsim import RealCircuit


class StatevectorEvaluator:
    def __init__(self, A, b_hat, circuit: RealCircuit):
        self.A = A
        self.b = np.asarray(b_hat, float)
        self.circ = circuit
        self.n_evals = 0         # number of (p, d) "circuit evaluations"

    def state(self, theta):
        return self.circ.state(theta)

    def evaluate(self, theta):
        self.n_evals += 1
        psi = self.state(theta)
        o = self.b @ psi
        return float(o * o), float(psi @ (self.A @ psi))

    def value_and_grad(self, theta):
        self.n_evals += 1
        psi = self.state(theta)
        Apsi = self.A @ psi
        o = self.b @ psi
        d = psi @ Apsi
        p = o * o
        if not np.isfinite(d) or d <= 0:
            raise ValueError("invalid denominator")
        g = -2 * o / d * self.b + 2 * p / d ** 2 * Apsi
        return -p / d, self.circ.vjp(theta, psi, g)


@dataclass
class Result:
    x: np.ndarray
    fun: float
    nit: int
    n_evals: int
    history: list = field(default_factory=list)
    wall: float = 0.0
    message: str = ""


def solve_bfgs(ev, theta0, maxiter=2000, gtol=1e-10):
    hist = []
    t0 = time.time()

    def f(th):
        E, g = ev.value_and_grad(th)
        return E, g

    r = minimize(f, theta0, jac=True, method="L-BFGS-B",
                 callback=lambda th: hist.append(ev.value_and_grad(th)[0]),
                 options=dict(maxiter=maxiter, gtol=gtol, ftol=1e-15, maxcor=30))
    return Result(r.x, r.fun, r.nit, ev.n_evals, hist, time.time() - t0, r.message)


def rotosolve_ratio(ev, theta0, sweeps=200, tol=1e-12, order=None):
    """Exact coordinate minimisation of the ratio  -p/d  (Rotosolve-type).

    For a gate exp(-iθP/2):  ψ(θ) = c ψ_a + s ψ_b,  (c, s) = (cos θ/2, sin θ/2).
    Hence p(θ) = (w·v)^2 and d(θ) = v^T D v with v = (c, s): a 2x2 generalised
    Rayleigh quotient whose maximum is  w^T D^{-1} w  at  v ∝ D^{-1} w.
    w and D are reconstructed from (p, d) measured at θ = 0, π, π/2, so the
    update is valid on hardware (3 evaluations per parameter, no step size,
    no learning rate, robust to the flat landscape far from the optimum).
    """
    th = np.array(theta0, float)
    m = len(th)
    order = range(m) if order is None else order
    hist = []
    t0 = time.time()
    E_prev = None
    for sw in range(sweeps):
        for k in order:
            vals = []
            for a in (0.0, np.pi, np.pi / 2):
                th[k] = a
                vals.append(ev.evaluate(th))
            (p0, d0), (p1, d1), (ph, dh) = vals
            # global sign of w is irrelevant; relative sign from
            # p(pi/2) = (w1 + w2)^2 / 2  ->  w1 w2 = p(pi/2) - (p0 + p1)/2
            cross = ph - 0.5 * (p0 + p1)
            w = np.array([np.sqrt(max(p0, 0.0)),
                          np.copysign(np.sqrt(max(p1, 0.0)), cross)])
            D12 = dh - 0.5 * (d0 + d1)
            D = np.array([[d0, D12], [D12, d1]])
            v = np.linalg.solve(D, w)
            th[k] = 2 * np.arctan2(v[1], v[0])
        E = -float(np.divide(*ev.evaluate(th)))
        hist.append(E)
        if E_prev is not None and abs(E_prev - E) <= tol * abs(E):
            break
        E_prev = E
    return Result(th, hist[-1], sw + 1, ev.n_evals, hist, time.time() - t0)


def reconstruct(ev, theta, B=1.0):
    psi = ev.state(theta)
    o = ev.b @ psi
    d = psi @ (ev.A @ psi)
    return B * (o / d) * psi, psi


def diagnostics(A, b_hat, x_hat, psi, E):
    """All quantities for normalised b (multiply x by B for physical units)."""
    import scipy.sparse.linalg as spla
    import scipy.sparse as sp
    xs = spla.spsolve(sp.csc_matrix(A), b_hat) if sp.issparse(A) else np.linalg.solve(A, b_hat)
    Emin = -b_hat @ xs
    psis = xs / np.linalg.norm(xs)
    return dict(
        E=E, Emin=Emin,
        eps_E=(E - Emin) / abs(Emin),
        eps_x=np.linalg.norm(x_hat - xs) / np.linalg.norm(xs),
        eps_r=np.linalg.norm(A @ x_hat - b_hat),
        infidelity=1 - (psis @ psi) ** 2,
    )


def solve_gauss_newton(ev, theta0, maxiter=200, tol=1e-14, mu0=1e-6, rcond=1e-12):
    """A-metric Gauss-Newton ("energy natural gradient").

    x(α, θ) = α ψ(θ),  F(x) = ½ xᵀAx - bᵀx  is *exactly* quadratic in x, so
    Newton in x-space restricted to the ansatz tangent space J = [ψ, α ∂ψ]
    solves   (Jᵀ A J + μ I) δ = -Jᵀ (A x - b).
    Its convergence does not depend on κ(A) the way first-order methods do;
    the metric Jᵀ A J is the A-weighted analogue of the quantum Fisher
    information (measurable with Hadamard-test / parameter-shift circuits).
    """
    from qsim import jacobian
    import time as _t
    A, b = ev.A, ev.b
    th = np.array(theta0, float)
    t0 = _t.time(); hist = []
    mu = mu0

    def energy(t):
        p, d = ev.evaluate(t)
        return -p / d

    E = energy(th)
    for it in range(maxiter):
        psi, Jt = jacobian(ev.circ, th)
        ev.n_evals += 1 + 2 * ev.circ.n_params    # hardware-equivalent: ψ + parameter shifts
        o, d = b @ psi, psi @ (A @ psi)
        alpha = o / d
        J = np.hstack([psi[:, None], alpha * Jt])
        AJ = A @ J
        M = J.T @ AJ
        g = J.T @ (A @ (alpha * psi) - b)
        scale = np.trace(M) / M.shape[0]
        accepted = False
        for _ in range(30):
            w, V = np.linalg.eigh(M + mu * scale * np.eye(len(M)))
            keep = w > rcond * w.max()
            delta = -(V[:, keep] @ ((V[:, keep].T @ g) / w[keep]))
            th_new = th + delta[1:]
            E_new = energy(th_new)
            if E_new < E:
                accepted = True
                break
            mu *= 10
        if not accepted:
            break
        dE = E - E_new
        th, E = th_new, E_new
        mu = max(mu / 10, 1e-12)
        hist.append(E)
        if dE <= tol * abs(E):
            break
    return Result(th, E, it + 1, ev.n_evals, hist, _t.time() - t0)


def multigrid(problem_factory, levels, make_ansatz, grow, inner, verbose=True):
    """Coarse-to-fine continuation.  levels: list of (n_x, n_y).
    make_ansatz(nx, ny) -> Ansatz for the coarsest level,
    grow(ansatz, theta, nx, ny, dx, dy) -> (ansatz, theta0) for the next,
    inner(ev, theta0) -> Result."""
    from heat import setA, set_b
    from qsim import RealCircuit
    out = []
    a = th = None
    total = 0
    for i, (nx, ny) in enumerate(levels):
        p = problem_factory(nx, ny)
        A = setA(p); _, _, bh = set_b(p)
        if i == 0:
            a = make_ansatz(nx, ny); th0 = np.array(a.theta0)
        else:
            pnx, pny = levels[i - 1]
            a, th0 = grow(a, th, pnx, pny, nx - pnx, ny - pny)
        ev = StatevectorEvaluator(A, bh, RealCircuit(a, nx, ny))
        E0 = -np.divide(*ev.evaluate(th0)); ev.n_evals -= 1
        r = inner(ev, th0)
        th = r.x
        total += ev.n_evals
        x, psi = reconstruct(ev, th)
        d = diagnostics(A, bh, x, psi, r.fun)
        d0 = diagnostics(A, bh, *reconstruct(ev, th0), E0)
        out.append(dict(level=(nx, ny), params=a.n_params, evals=ev.n_evals, cum_evals=total,
                        init_epsE=d0["eps_E"], **d, wall=r.wall, nit=r.nit))
        if verbose:
            print(f"  level {nx}+{ny}: m={a.n_params:4d} start epsE={d0['eps_E']:.1e} -> "
                  f"epsE={d['eps_E']:.1e} epsx={d['eps_x']:.1e} 1-F={d['infidelity']:.1e} "
                  f"it={r.nit} evals={ev.n_evals} t={r.wall:.1f}s", flush=True)
    return out, a, th
