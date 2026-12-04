import numpy as np, json, time
from qiskit.quantum_info import Statevector, SparsePauliOp, Operator
from heat import HeatProblem, setA, set_b
from qsim import staircase_ansatz, RealCircuit
from solver import StatevectorEvaluator, solve_bfgs
from measure import to_qiskit, measurement_circuits, estimate_from_probs, estimate_cancelling

def exact_probs(circs):
    return {k: Statevector.from_instruction(c.remove_final_measurements(inplace=False)).probabilities()
            for k, c in circs.items()}

rows = []
rng = np.random.default_rng(7)
for n in [1, 2, 3, 4, 5]:
    p = HeatProblem(n, n); A = setA(p); _, _, bh = set_b(p)
    a = staircase_ansatz(n, n, 2)
    ev = StatevectorEvaluator(A, bh, RealCircuit(a, n, n))
    th = solve_bfgs(ev, np.array(a.theta0) + 0.01 * rng.standard_normal(a.n_params), maxiter=800).x
    psi = ev.state(th)
    qc = to_qiskit(a, n, n, th)
    sv = Statevector.from_instruction(qc).data
    assert np.allclose(sv.real, psi, atol=1e-10)
    circs = measurement_circuits(p, qc)
    P = exact_probs(circs)
    pe, de, _ = estimate_from_probs(p, P)
    assert np.isclose(pe, (bh @ psi) ** 2) and np.isclose(de, psi @ A @ psi), (pe, de)
    assert np.isclose(estimate_cancelling(p, P), de)
    # shot noise: S shots per circuit, 400 repetitions
    S = 10000; R = 400
    dsq, dcan, pp = [], [], []
    for _ in range(R):
        F = {k: rng.multinomial(S, v / v.sum()) / S for k, v in P.items()}
        a_, b_, _ = estimate_from_probs(p, F); pp.append(a_); dsq.append(b_)
        dcan.append(estimate_cancelling(p, F))
    # Pauli count (dense decomposition) for small sizes
    if 2 * n <= 10:
        t = time.time()
        spo = SparsePauliOp.from_operator(Operator(A.toarray())).simplify()
        groups = len(spo.group_commuting(qubit_wise=True))
        npauli = len(spo)
    else:
        npauli = groups = None
    row = dict(qubits=2 * n, kappa=float(np.linalg.cond(A.toarray())), d=de, p=pe,
               circuits_new=len(circs), pauli_terms=npauli, qwc_groups=groups,
               relstd_d_squared=float(np.std(dsq) / de), relstd_d_cancel=float(np.std(dcan) / de),
               relstd_p=float(np.std(pp) / pe),
               relstd_E_squared=float(np.std(np.array(pp) / np.array(dsq)) / (pe / de)))
    rows.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
json.dump(rows, open("results_measure.json", "w"), indent=1)
