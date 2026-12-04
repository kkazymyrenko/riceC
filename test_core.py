import numpy as np, pytest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from heat import HeatProblem, setA, set_b, T_dn
from qsim import real_amplitudes, brick_ansatz, grow_ansatz, RealCircuit
from solver import StatevectorEvaluator, solve_bfgs, rotosolve_ratio, reconstruct, diagnostics

def test_operator_spd_and_uniform_b():
    p = HeatProblem(2, 3)
    A = setA(p, dense=True)
    assert np.allclose(A, A.T) and np.linalg.eigvalsh(A)[0] > 0
    b, B, bh = set_b(p)
    assert np.allclose(bh, 1 / np.sqrt(2 ** p.n)) and p.uniform_rhs

@pytest.mark.parametrize("nx,ny,reps", [(1, 1, 1), (2, 3, 2)])
def test_real_amplitudes_matches_qiskit(nx, ny, reps):
    from qiskit.circuit.library import real_amplitudes as qra
    from qiskit.quantum_info import Statevector
    n = nx + ny
    qc = qra(n, reps=reps, entanglement="linear")
    th = np.random.default_rng(0).uniform(-np.pi, np.pi, qc.num_parameters)
    ref = Statevector.from_instruction(qc.assign_parameters(th)).data
    mine = RealCircuit(real_amplitudes(nx, ny, reps), nx, ny).state(th)
    assert np.allclose(ref.real, mine) and np.allclose(ref.imag, 0)

def test_two_qubit_paulis_match_qiskit():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp, Statevector
    a = brick_ansatz(2, 2, 2)
    th = np.random.default_rng(1).uniform(-3, 3, a.n_params)
    c = RealCircuit(a, 2, 2)
    qc = QuantumCircuit(4)
    from qsim import phys
    for g in a.gates:
        qs = [phys(l, 2, 2) for l in g.qubits]
        # qiskit label: rightmost char = lowest qubit in the op's qubit list
        qc.append(PauliEvolutionGate(SparsePauliOp(g.pauli[::-1]), time=th[g.param] / 2), qs)
    ref = Statevector.from_instruction(qc).data
    assert np.allclose(ref.real, c.state(th)) and np.allclose(ref.imag, 0, atol=1e-12)

def test_adjoint_gradient():
    p = HeatProblem(2, 2); A = setA(p); _, _, bh = set_b(p)
    a = brick_ansatz(2, 2, 2)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, 2, 2))
    th = np.random.default_rng(3).uniform(-1, 1, a.n_params)
    E, g = ev.value_and_grad(th)
    fd = np.array([(ev.value_and_grad(th + 1e-6 * e)[0] - ev.value_and_grad(th - 1e-6 * e)[0]) / 2e-6
                   for e in np.eye(len(th))])
    assert np.allclose(g, fd, atol=1e-8)

def test_energy_identity_and_exact_two_qubit():
    p = HeatProblem(1, 1); A = setA(p, dense=True); _, _, bh = set_b(p)
    a = brick_ansatz(1, 1, 1)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, 1, 1))
    th = np.random.default_rng(0).uniform(-1, 1, a.n_params)
    x, psi = reconstruct(ev, th)
    xs = np.linalg.solve(A, bh)
    E = -np.divide(*ev.evaluate(th))
    assert np.isclose(E + bh @ xs, (x - xs) @ A @ (x - xs))
    r = solve_bfgs(ev, np.array(a.theta0))
    assert diagnostics(A, bh, *reconstruct(ev, r.x), r.fun)["eps_x"] < 1e-7

def test_rotosolve_matches_bfgs():
    p = HeatProblem(2, 2); A = setA(p); _, _, bh = set_b(p)
    a = brick_ansatz(2, 2, 3)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, 2, 2))
    r1 = rotosolve_ratio(ev, np.array(a.theta0), sweeps=100, tol=1e-13)
    r2 = solve_bfgs(ev, np.array(a.theta0))
    # exact coordinate minimisation => monotone; but slow on ill-conditioned A
    assert np.all(np.diff(r1.history) <= 1e-12)
    assert abs(r1.fun - r2.fun) < 2e-3 * abs(r2.fun)

def test_prolongation_is_piecewise_constant():
    p = HeatProblem(2, 2); A = setA(p); _, _, bh = set_b(p)
    a = brick_ansatz(2, 2, 2)
    th = np.random.default_rng(5).uniform(-1, 1, a.n_params)
    coarse = RealCircuit(a, 2, 2).state(th).reshape(4, 4)
    a2, th2 = grow_ansatz(a, th, 2, 2, 1, 1, layers=1)
    fine = RealCircuit(a2, 3, 3).state(th2).reshape(8, 8)
    expect = np.kron(coarse, np.ones((2, 2))) / 2
    assert np.allclose(fine, expect)
