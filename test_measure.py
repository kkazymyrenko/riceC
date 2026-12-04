import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from qiskit.quantum_info import Statevector
from heat import HeatProblem, setA, set_b
from qsim import staircase_ansatz, RealCircuit
from measure import to_qiskit, measurement_circuits, estimate_from_probs, estimate_cancelling

def test_structured_estimator_exact():
    for nx, ny in [(1, 2), (2, 2), (3, 2)]:
        p = HeatProblem(nx, ny); A = setA(p, dense=True); _, _, bh = set_b(p)
        a = staircase_ansatz(nx, ny, 2)
        th = np.random.default_rng(1).uniform(-2, 2, a.n_params)
        psi = RealCircuit(a, nx, ny).state(th)
        circs = measurement_circuits(p, to_qiskit(a, nx, ny, th))
        P = {k: Statevector.from_instruction(c.remove_final_measurements(inplace=False)).probabilities()
             for k, c in circs.items()}
        pe, de, _ = estimate_from_probs(p, P)
        assert np.isclose(pe, (bh @ psi) ** 2) and np.isclose(de, psi @ A @ psi)
        assert np.isclose(estimate_cancelling(p, P), de)
        assert len(circs) == max(nx, ny) + 2
