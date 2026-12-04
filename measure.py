"""Hardware-ready estimators for p = <b|ψ>^2 and d = <ψ|A|ψ>.

Structure used (no Pauli decomposition):
    ψᵀ T_dn ψ = Σ_i (ψ_{i+1} - ψ_i)^2 + 2 ψ_0^2           (Dirichlet ghost)
The neighbour pairs (i, i+1) split into n classes by the number k of trailing
ones of i:  i = a 0 1^k,  i+1 = a 1 0^k.  The circuit

    CNOT(control q_k -> target q_j) for j < k ,  then H on q_k

maps every pair of class k to |a, ±, 1^k>, and

    Σ_{class k} (ψ_{i+1} - ψ_i)^2 = 2 · Prob(q_k = 1 and q_j = 1 for j < k).

So every term of d is a *probability* (no cancellation between O(1) terms).
x- and y-register classes act on disjoint qubits and share one circuit:

    circuits per evaluation of d : max(n_x, n_y) + 1   (incl. one Z-basis circuit)
    circuit for p                : U(θ) then U_b^† = H^n, Prob(0^n)

versus up to 4^n Pauli strings for SparsePauliOp.from_operator(A).
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp

from heat import HeatProblem, weights
from qsim import Ansatz, phys


def to_qiskit(ansatz: Ansatz, n_x: int, n_y: int, theta=None) -> QuantumCircuit:
    """Qiskit circuit; RY for single-Y rotations, PauliEvolutionGate otherwise
    (each two-qubit real rotation transpiles to 2 CNOTs + 1-qubit gates)."""
    from qiskit.circuit import ParameterVector
    n = n_x + n_y
    th = ParameterVector("θ", ansatz.n_params) if theta is None else theta
    qc = QuantumCircuit(n)
    for g in ansatz.gates:
        qs = [phys(l, n_x, n_y) for l in g.qubits]
        if g.kind == "cx":
            qc.cx(*qs)
        elif g.pauli == "Y":
            qc.ry(th[g.param], qs[0])
        else:
            qc.append(PauliEvolutionGate(SparsePauliOp(g.pauli[::-1]), time=th[g.param] / 2), qs)
    return qc


def register_qubits(problem: HeatProblem, reg):
    """Physical qubits of a register, least significant first."""
    if reg == "y":
        return list(range(problem.n_y))
    return list(range(problem.n_y, problem.n))


def measurement_circuits(problem: HeatProblem, state_circ: QuantumCircuit):
    """Returns dict name -> circuit (with measurements)."""
    circs = {}
    c = state_circ.copy()
    c.h(range(problem.n))                 # U_b^† for the uniform source
    c.measure_all()
    circs["overlap"] = c
    c = state_circ.copy(); c.measure_all()
    circs["z"] = c
    for k in range(max(problem.n_x, problem.n_y)):
        c = state_circ.copy()
        for reg in ("x", "y"):
            q = register_qubits(problem, reg)
            if k < len(q):
                for j in range(k):
                    c.cx(q[k], q[j])
                c.h(q[k])
        c.measure_all()
        circs[f"shift{k}"] = c
    return circs


def estimate_from_probs(problem: HeatProblem, probs: dict[str, np.ndarray]):
    """probs[name] : array of length 2^n of outcome probabilities (or
    empirical frequencies), index = integer bitstring (little endian).
    Returns (p, d, parts)."""
    wx, wy, _ = weights(problem)
    n = problem.n
    idx = np.arange(2 ** n)
    p = probs["overlap"][0]
    d = 0.0
    parts = {}
    for reg, w in (("x", wx), ("y", wy)):
        q = register_qubits(problem, reg)
        regmask = sum(1 << b for b in q)
        dir_term = 2 * probs["z"][(idx & regmask) == 0].sum()
        diff = 0.0
        for k in range(len(q)):
            mask = sum(1 << q[j] for j in range(k + 1))
            diff += 2 * probs[f"shift{k}"][(idx & mask) == mask].sum()
        parts[reg] = (dir_term, diff)
        d += w * (dir_term + diff)
    return p, d, parts


def estimate_cancelling(problem, probs):
    """Same circuits, but the textbook form  d = Σ diag - 2 Σ ψ_i ψ_{i+1}
    (what a Pauli/shift-operator expectation gives): O(1) terms cancel."""
    wx, wy, _ = weights(problem)
    n = problem.n; idx = np.arange(2 ** n)
    d = 0.0
    for reg, w in (("x", wx), ("y", wy)):
        q = register_qubits(problem, reg)
        N = 2 ** len(q)
        regval = np.zeros(2 ** n, int)
        for j, b in enumerate(q):
            regval |= ((idx >> b) & 1) << j
        diag = np.full(N, 2.0); diag[0] = 3.0; diag[-1] = 1.0
        if N == 1:
            diag[:] = 2.0
        term = (probs["z"] * diag[regval]).sum()
        for k in range(len(q)):
            low = sum(1 << q[j] for j in range(k))
            sel = (idx & low) == low
            bitk = (idx >> q[k]) & 1
            # Σ ψ_i ψ_{i+1} over class k = ½ [P(bit=0) - P(bit=1)] on the selection
            s = 0.5 * (probs[f"shift{k}"][sel & (bitk == 0)].sum() - probs[f"shift{k}"][sel & (bitk == 1)].sum())
            term -= 2 * s
        d += w * term
    return d
