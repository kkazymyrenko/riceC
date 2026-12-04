"""Tiny real-arithmetic statevector simulator for real-amplitude ansätze.

Every parameterised gate is a Pauli rotation  G(θ) = exp(-i θ P / 2)  with an
odd number of Y factors in P, so  -iP  is a real signed permutation and the
whole circuit stays in R^N.  This covers RY (P = Y) and the two-qubit
rotations YX, XY, YZ, ZY that, together with RY⊗RY, generate SO(4).

Why not Qiskit Statevector?  `assign_parameters` + `Statevector.from_instruction`
rebuilds a circuit per call (milliseconds); here a gate is two vector ops, and
the exact gradient costs ~3 circuit passes (adjoint method) instead of the
m+1 passes and O(sqrt(eps)) error of SciPy's finite differences.

Qubits are given *labels* ('x', level) / ('y', level), level 0 = most
significant bit.  Adding a finer level (new least-significant qubit) keeps all
existing labels, which is what makes multigrid warm starts trivial.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------
# labels <-> physical qubits (Qiskit little endian, y register low)
# ----------------------------------------------------------------------

def phys(label, n_x, n_y):
    reg, lev = label
    if reg == "y":
        return n_y - 1 - lev
    return n_y + n_x - 1 - lev


def chain(n_x, n_y, order="blocked"):
    """Qubit labels along the 1D chain used for nearest-neighbour blocks."""
    xs = [("x", l) for l in range(n_x)]
    ys = [("y", l) for l in range(n_y)]
    if order == "blocked":            # physical order 0..n-1 (Qiskit default)
        return sorted(ys + xs, key=lambda q: phys(q, n_x, n_y))
    if order == "interleaved":        # x0 y0 x1 y1 ... coarse scales first
        out = []
        for l in range(max(n_x, n_y)):
            if l < n_x:
                out.append(("x", l))
            if l < n_y:
                out.append(("y", l))
        return out
    raise ValueError(order)


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------

@dataclass
class Gate:
    kind: str                 # "rot" or "cx"
    qubits: tuple             # labels
    pauli: str = ""           # for rot, one char per qubit, e.g. "Y", "YX"
    param: int = -1           # parameter index for rot


@dataclass
class Ansatz:
    gates: list = field(default_factory=list)
    n_params: int = 0
    theta0: list = field(default_factory=list)    # suggested initial values

    def rot(self, pauli, qubits, init=0.0):
        assert pauli.count("Y") % 2 == 1, "need odd number of Y for a real gate"
        self.gates.append(Gate("rot", tuple(qubits), pauli, self.n_params))
        self.n_params += 1
        self.theta0.append(init)

    def cx(self, c, t):
        self.gates.append(Gate("cx", (c, t)))


def real_amplitudes(n_x, n_y, reps, order="blocked"):
    """Same circuit as qiskit real_amplitudes(n, reps, entanglement='linear')
    when order='blocked' (verified in tests).  Random init like the original."""
    q = chain(n_x, n_y, order)
    a = Ansatz()
    for r in range(reps + 1):
        if r > 0:
            for i in range(len(q) - 1):
                a.cx(q[i], q[i + 1])
        for qq in q:
            a.rot("Y", [qq])
    return a


SO4 = ("YI", "IY", "YX", "XY", "YZ", "ZY")


def brick_layer(a: Ansatz, q, generators=SO4, parity=None):
    pairs = [(q[i], q[i + 1]) for i in range(len(q) - 1)]
    if parity is not None:
        pairs = pairs[parity::2]
    for (q1, q2) in pairs:
        for P in generators:
            # drop identity factors
            labels = [l for l, s in zip((q1, q2), P) if s != "I"]
            a.rot(P.replace("I", ""), labels, 0.0)


def brick_ansatz(n_x, n_y, layers, order="blocked", generators=SO4):
    """Identity-initialised real brick-wall ansatz.
    RY(pi/2) on every qubit prepares |+>^n = |b> for a uniform source; every
    other parameter starts at 0 so the initial state *is* |b> (no barren
    plateau at start, ψ(θ0) = b gives a non-degenerate cost)."""
    q = chain(n_x, n_y, order)
    a = Ansatz()
    for qq in q:
        a.rot("Y", [qq], np.pi / 2)
    for L in range(layers):
        brick_layer(a, q, generators, parity=L % 2 if len(q) > 2 else None)
    return a


def grow_ansatz(a: Ansatz, theta, n_x, n_y, new_x, new_y, layers=1,
                order="blocked", generators=SO4):
    """Multigrid prolongation: add finer levels (new least-significant
    qubits).  New qubits get RY(pi/2) -> |+>, i.e. piecewise-constant
    interpolation of the coarse solution on the cell-centred grid; the new
    brick layers start at identity.  Returns (ansatz, theta_init)."""
    b = Ansatz(list(a.gates), a.n_params, list(theta))
    for l in range(n_x, n_x + new_x):
        b.rot("Y", [("x", l)], np.pi / 2)
    for l in range(n_y, n_y + new_y):
        b.rot("Y", [("y", l)], np.pi / 2)
    q = chain(n_x + new_x, n_y + new_y, order)
    for L in range(layers):
        brick_layer(b, q, generators, parity=L % 2 if len(q) > 2 else None)
    return b, np.array(b.theta0)


# ----------------------------------------------------------------------
# compiled simulator
# ----------------------------------------------------------------------

class RealCircuit:
    def __init__(self, ansatz: Ansatz, n_x: int, n_y: int):
        self.n_x, self.n_y = n_x, n_y
        self.n = n_x + n_y
        self.N = 2 ** self.n
        self.n_params = ansatz.n_params
        idx = np.arange(self.N)
        self.ops = []
        for g in ansatz.gates:
            qs = [phys(l, n_x, n_y) for l in g.qubits]
            if g.kind == "cx":
                c, t = qs
                perm = idx ^ (((idx >> c) & 1) << t)
                self.ops.append(("cx", perm, None, None))
                continue
            m = 0
            sign = np.ones(self.N)
            nY = 0
            for s, qb in zip(g.pauli, qs):
                bit = (idx >> qb) & 1
                if s in "XY":
                    m |= 1 << qb
                if s in "YZ":
                    sign = sign * (1 - 2 * bit)
                if s == "Y":
                    nY += 1
            # (-i P)|j> = -(i)^{nY} (-1)^{#Y,Z bits set}... see module doc
            pref = -(1j ** (nY + 1))
            assert abs(pref.imag) < 1e-12
            sign = sign * pref.real
            self.ops.append(("rot", idx ^ m, sign, g.param))

    @staticmethod
    def _mP(op, v):
        _, perm, sign, _ = op
        return (sign * v)[perm]

    def state(self, theta, psi0=None):
        v = np.zeros(self.N)
        v[0] = 1.0
        if psi0 is not None:
            v = np.array(psi0, float)
        for op in self.ops:
            if op[0] == "cx":
                v = v[op[1]]
            else:
                t = theta[op[3]] / 2
                v = np.cos(t) * v + np.sin(t) * self._mP(op, v)
        return v

    def vjp(self, theta, psi, g):
        """Adjoint pass: returns d<g, psi(θ)>/dθ given final state psi."""
        grad = np.zeros(self.n_params)
        phi, lam = psi.copy(), g.copy()
        for op in reversed(self.ops):
            if op[0] == "cx":
                phi, lam = phi[op[1]], lam[op[1]]
                continue
            k = op[3]
            grad[k] += 0.5 * lam @ self._mP(op, phi)
            t = -theta[k] / 2
            c, s = np.cos(t), np.sin(t)
            phi = c * phi + s * self._mP(op, phi)
            lam = c * lam + s * self._mP(op, lam)
        return grad


def jacobian(circ: "RealCircuit", theta):
    """Forward-mode statevector Jacobian J[:, k] = dψ/dθ_k (N x m), one pass
    that carries all derivative columns along with ψ (cost O(m^2 N / 2))."""
    v = np.zeros(circ.N); v[0] = 1.0
    cols = np.zeros((circ.N, 0))
    order = []
    for op in circ.ops:
        if op[0] == "cx":
            v = v[op[1]]; cols = cols[op[1], :]
            continue
        t = theta[op[3]] / 2
        c, s = np.cos(t), np.sin(t)
        perm, sign = op[1], op[2]
        v = c * v + s * (sign * v)[perm]
        if cols.shape[1]:
            cols = c * cols + s * (sign[:, None] * cols)[perm, :]
        # derivative of the gate just applied: 0.5 (-iP) G ψ
        cols = np.hstack([cols, 0.5 * (sign * v)[perm][:, None]])
        order.append(op[3])
    J = np.zeros((circ.N, circ.n_params))
    for j, k in enumerate(order):
        J[:, k] += cols[:, j]
    return v, J


def staircase_ansatz(n_x, n_y, layers, order="blocked", generators=SO4):
    """Sequential (MPS-like) circuit: each layer is a staircase of SO(4)
    blocks along the chain.  One staircase spans every real bond-dimension-2
    MPS; L staircases reach bond dimension up to 2^L.  Matches the observed
    low bond ranks of the heat-equation solution.  Identity initialised."""
    q = chain(n_x, n_y, order)
    a = Ansatz()
    for qq in q:
        a.rot("Y", [qq], np.pi / 2)
    for _ in range(layers):
        _staircase(a, q, generators)
    return a


def _staircase(a, q, generators=SO4):
    for i in range(len(q) - 1):
        for P in generators:
            labels = [l for l, s in zip((q[i], q[i + 1]), P) if s != "I"]
            a.rot(P.replace("I", ""), labels, 0.0)


def grow_staircase(a, theta, n_x, n_y, new_x, new_y, layers=1, order="blocked"):
    b, th = grow_ansatz(a, theta, n_x, n_y, new_x, new_y, layers=0, order=order)
    q = chain(n_x + new_x, n_y + new_y, order)
    for _ in range(layers):
        _staircase(b, q)
    return b, np.array(b.theta0)
