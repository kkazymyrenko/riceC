"""2D steady heat equation  -k Δu = f  on [0,Lx]x[0,Ly].

Boundary conditions (the case requested):
    left   (x = 0)  : Dirichlet  u = g_left
    bottom (y = 0)  : Dirichlet  u = g_bottom
    right  (x = Lx) : homogeneous Neumann  du/dx = 0
    top    (y = Ly) : homogeneous Neumann  du/dy = 0

Discretisation: cell-centred finite volumes, N = 2**n cells per direction,
x_i = (i + 1/2) h.  Ghost cells:
    Dirichlet  u_{-1} = 2 g - u_0     ->  first diagonal entry 3
    Neumann    u_{N}  = u_{N-1}       ->  last  diagonal entry 1
The 1D matrix  T = tridiag(-1, 2, -1) with T[0,0] = 3, T[-1,-1] = 1 is
symmetric positive definite and the 2D operator is the Kronecker sum

    A = w_x T_x (x) I + w_y I (x) T_y ,   w = (h_min / h)^2 ,

i.e. the matrix is scaled by h_min^2 so that its entries are O(1).
Cell-centring keeps the source vector of a uniform heat source exactly
uniform, so |b> = H^{(x) n}|0>: no amplitude loading is needed.

Ordering (Qiskit little endian, identical to the original code):
    flat index i = ix * Ny + iy ; y register = low qubits 0..n_y-1,
    x register = qubits n_y .. n-1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class HeatProblem:
    n_x: int = 2
    n_y: int = 2
    L_x: float = 1.0
    L_y: float = 1.0
    conductivity: float = 1.0
    # source: None -> uniform f = source_value ; otherwise f(X, Y) callable
    source_value: float = 1.0
    source: Optional[Callable] = None
    g_left: float | Callable = 0.0     # Dirichlet value(s) on x = 0, function of y
    g_bottom: float | Callable = 0.0   # Dirichlet value(s) on y = 0, function of x

    @property
    def n(self):
        return self.n_x + self.n_y

    @property
    def Nx(self):
        return 2 ** self.n_x

    @property
    def Ny(self):
        return 2 ** self.n_y

    @property
    def shape(self):
        return (self.Nx, self.Ny)

    @property
    def hx(self):
        return self.L_x / self.Nx

    @property
    def hy(self):
        return self.L_y / self.Ny

    def grid(self):
        x = (np.arange(self.Nx) + 0.5) * self.hx
        y = (np.arange(self.Ny) + 0.5) * self.hy
        return np.meshgrid(x, y, indexing="ij")   # X[ix, iy]

    @property
    def uniform_rhs(self) -> bool:
        """True when b is exactly the uniform state H^n|0>."""
        g0 = lambda g: (not callable(g)) and g == 0.0
        return self.source is None and g0(self.g_left) and g0(self.g_bottom)


# ----------------------------------------------------------------------
# operators
# ----------------------------------------------------------------------

def T_dn(N: int) -> sp.csr_matrix:
    """1D cell-centred Dirichlet(left)-Neumann(right) stencil, h^2 * (-d2/dx2)."""
    main = 2.0 * np.ones(N)
    main[0] = 3.0
    main[-1] = 1.0 if N > 1 else 2.0   # N = 1: one cell, Dirichlet left / Neumann right
    if N == 1:
        main[0] = 2.0
    off = -np.ones(N - 1)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr")


def T_dn_eigs(N: int):
    """Closed form eigen-decomposition of T_dn (used for tests / analysis).
    lambda_k = 4 sin^2((2k+1) pi / (4N)),  v_k(i) ~ sin((2k+1) pi (i+1/2) / (2N))."""
    k = np.arange(N)
    lam = 4 * np.sin((2 * k + 1) * np.pi / (4 * N)) ** 2
    i = np.arange(N)
    V = np.sin(np.outer(i + 0.5, (2 * k + 1) * np.pi / (2 * N)))
    V /= np.linalg.norm(V, axis=0)
    return lam, V


def weights(problem: HeatProblem):
    h2 = min(problem.hx, problem.hy) ** 2
    return h2 / problem.hx ** 2, h2 / problem.hy ** 2, h2


def setA(problem: HeatProblem, dense: bool = False):
    """Scaled operator  A = h_min^2 * (-Δ_h)  (conductivity moved into b)."""
    wx, wy, _ = weights(problem)
    A = wx * sp.kron(T_dn(problem.Nx), sp.identity(problem.Ny)) \
        + wy * sp.kron(sp.identity(problem.Nx), T_dn(problem.Ny))
    A = A.tocsr()
    return A.toarray() if dense else A


def set_b(problem: HeatProblem):
    """Physical right-hand side (scaled consistently with setA), its norm and
    the normalised state vector.  Returns (b_phys, B, b_hat)."""
    wx, wy, h2 = weights(problem)
    X, Y = problem.grid()
    if problem.source is None:
        F = problem.source_value * np.ones(problem.shape)
    else:
        F = problem.source(X, Y)
    rhs = h2 * F / problem.conductivity
    # Dirichlet lifting: ghost u_{-1} = 2 g - u_0 contributes 2 g w / ...
    gl = problem.g_left(Y[0, :]) if callable(problem.g_left) else problem.g_left * np.ones(problem.Ny)
    gb = problem.g_bottom(X[:, 0]) if callable(problem.g_bottom) else problem.g_bottom * np.ones(problem.Nx)
    rhs[0, :] += 2.0 * wx * gl
    rhs[:, 0] += 2.0 * wy * gb
    b = rhs.reshape(-1)              # i = ix * Ny + iy
    B = np.linalg.norm(b)
    return b, B, b / B


def to_field(problem: HeatProblem, x: np.ndarray) -> np.ndarray:
    return np.asarray(x).reshape(problem.shape)


def schmidt_values(problem: HeatProblem, psi: np.ndarray, order: list[int] | None = None):
    """Singular values across every cut of a qubit chain.
    order: qubit indices along the chain (default: little-endian 0..n-1).
    Returns list of singular-value arrays, one per bond."""
    n = problem.n
    order = list(range(n)) if order is None else list(order)
    # reshape state to tensor with axis q <-> qubit q  (numpy C-order: axis 0 = MSB)
    t = np.asarray(psi).reshape([2] * n)               # axis a <-> qubit n-1-a
    axes = [n - 1 - q for q in order]
    t = np.transpose(t, axes).reshape(-1)
    out = []
    for cut in range(1, n):
        s = np.linalg.svd(t.reshape(2 ** cut, -1), compute_uv=False)
        out.append(s)
    return out
