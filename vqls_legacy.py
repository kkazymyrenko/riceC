import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes
from qiskit.quantum_info import Statevector

from scipy.optimize import minimize


def VQLS(AA, n_x, n_y, reps=3, maxiter=1000, seed=42, b_circuit=None):
    """Minimal-change version of rice/vqls.py (bug fixes only). Accepts a
    sparse or dense A; b_circuit defaults to H on all n qubits (uniform heat
    source) -- pass the original H-on-y circuit to recover the old RHS."""

    n = n_x + n_y
    N = 2**n

    import scipy.sparse as sp
    AA = AA.toarray() if sp.issparse(AA) else np.asarray(AA)   # FIX: was the global A

    assert AA.shape == (N, N)
    assert np.allclose(AA, AA.conj().T)
    assert np.allclose(AA.imag, 0), "Real matrix required"

    # --------------------------------------------------
    # 1. Preparation of |b>
    # --------------------------------------------------

    if b_circuit is None:
        b_circuit = QuantumCircuit(n)
        b_circuit.h(range(n))      # uniform source on the cell-centred grid

    b = Statevector.from_instruction(b_circuit).data

    # --------------------------------------------------
    # 2. Variational ansatz |psi(theta)>
    # --------------------------------------------------

    ansatz = real_amplitudes(
        num_qubits=n,
        reps=reps,
        entanglement="linear"
    )

    n_params = ansatz.num_parameters

    def get_state(theta):

        circuit = ansatz.assign_parameters(theta)

        psi = Statevector.from_instruction(circuit).data

        return psi

    # --------------------------------------------------
    # 3. Cost function
    # --------------------------------------------------

    def cost(theta):

        psi = get_state(theta)

        overlap = np.real(np.vdot(b, psi))

        expectation = np.real(np.vdot(psi, AA @ psi))

        E = -overlap**2 / expectation   # FIX: no /2, so E_min = -b^T A^-1 b

        return E

    # --------------------------------------------------
    # 4. Classical optimization
    # --------------------------------------------------

    rng = np.random.default_rng(seed)

    theta_0 = rng.uniform(-np.pi, np.pi, n_params)

    history = [cost(theta_0)]

    def callback(theta):
        history.append(cost(theta))

    result = minimize(
        cost,
        theta_0,
        method="BFGS",
        callback=callback,
        options={
            "maxiter": maxiter,
            "gtol": 1e-8
        }
    )

    # --------------------------------------------------
    # 5. Optimal quantum state
    # --------------------------------------------------

    theta_opt = result.x

    psi_opt = get_state(theta_opt)

    # --------------------------------------------------
    # 6. Reconstruction of the non-normalized solution
    # --------------------------------------------------

    overlap = np.real(np.vdot(b, psi_opt))

    expectation = np.real(np.vdot(psi_opt, AA @ psi_opt))

    alpha = overlap / expectation

    x_quantum = alpha * psi_opt

    return x_quantum, psi_opt, result, history

if __name__ == "__main__":

    from heat import HeatProblem, setA
    import matplotlib.pyplot as plt

    # --------------------------------------------------
    # Parameters
    # --------------------------------------------------

    n_x = 1
    n_y = 1

    n = n_x + n_y
    N = 2**n

    reps = 1

    # --------------------------------------------------
    # Matrix and right-hand side
    # --------------------------------------------------

    A = setA(HeatProblem(n_x, n_y), dense=True)

    b = np.ones(N) / np.sqrt(N)

    # --------------------------------------------------
    # Variational quantum solution
    # --------------------------------------------------

    x_quantum, psi_opt, result, history = VQLS(
        A,
        n_x,
        n_y,
        reps=reps,
        maxiter=2000,
    )

    # --------------------------------------------------
    # Exact classical solution
    # --------------------------------------------------

    x_exact = np.linalg.solve(A, b)

    psi_exact = x_exact / np.linalg.norm(x_exact)

    E_exact = -np.vdot(b, x_exact).real

    # --------------------------------------------------
    # Error and fidelity
    # --------------------------------------------------

    error = (
        np.linalg.norm(x_quantum - x_exact)
        / np.linalg.norm(x_exact)
    )

    residual = (
        np.linalg.norm(A @ x_quantum - b)
        / np.linalg.norm(b)
    )

    fidelity = np.abs(np.vdot(psi_exact, psi_opt))**2

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print("\n--- SYSTEM ---")
    print("Number of qubits:", n)
    print("Matrix dimension:", N)
    print("Degrees of freedom:", N - 1)
    print("Variational parameters:", len(result.x))
    print("Condition number:", np.linalg.cond(A))

    print("\n--- OPTIMIZATION ---")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Iterations:", result.nit)
    print("Function evaluations:", result.nfev)

    print("\n--- RESULTS ---")
    print("Variational energy:", result.fun)
    print("Exact energy:", E_exact)
    print("Energy error:", result.fun - E_exact)
    print("Relative error:", error)
    print("Relative residual:", residual)
    print("Fidelity:", fidelity)

    print("\nExact solution:")
    print(x_exact)

    print("\nQuantum solution:")
    print(x_quantum.real)

    # --------------------------------------------------
    # Energy convergence
    # --------------------------------------------------

    plt.figure()

    plt.plot(history, "o-", label="VQLS")
    plt.axhline(E_exact, linestyle="--", label="Exact")

    plt.xlabel("Iteration")
    plt.ylabel("Energy")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Energy error
    # --------------------------------------------------

    plt.figure()

    energy_error = np.abs(np.array(history) - E_exact)

    plt.semilogy(
        np.maximum(energy_error, 1e-16),
        "o-"
    )

    plt.xlabel("Iteration")
    plt.ylabel("Energy error")
    plt.grid()
    plt.tight_layout()

    # --------------------------------------------------
    # Comparison of solutions
    # --------------------------------------------------

    plt.figure()

    plt.plot(x_exact, "o-", label="Exact")
    plt.plot(x_quantum.real, "x--", label="VQLS")

    plt.xlabel("Index")
    plt.ylabel("Solution amplitude")
    plt.legend()
    plt.grid()
    plt.tight_layout()

    plt.show()
