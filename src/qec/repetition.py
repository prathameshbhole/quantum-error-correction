"""n-qubit repetition code (n odd)."""
from math import comb

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer.noise import pauli_error


def logical_error_rate(n, p):
    """Probability that more than half of n qubits flip."""
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def monte_carlo(n, p, shots, seed=0):
    errors = np.random.default_rng(seed).random((shots, n)) < p
    return float(np.mean(errors.sum(axis=1) > n // 2))


def three_qubit_circuit(p):
    """Encode |0>, apply bit flips, measure the syndrome, correct, read out."""
    q, a = QuantumRegister(3, "q"), QuantumRegister(2, "a")
    s, m = ClassicalRegister(2, "s"), ClassicalRegister(3, "m")
    qc = QuantumCircuit(q, a, s, m)
    qc.cx(q[0], q[1])
    qc.cx(q[0], q[2])
    noise = pauli_error([("X", p), ("I", 1 - p)])
    for qubit in q:
        qc.append(noise, [qubit])
    qc.cx(q[0], a[0])
    qc.cx(q[1], a[0])
    qc.cx(q[1], a[1])
    qc.cx(q[2], a[1])
    qc.measure(a, s)
    # syndrome value = s1 s0 read as an integer
    for value, target in ((1, 0), (3, 1), (2, 2)):
        with qc.if_test((s, value)):
            qc.x(q[target])
    qc.measure(q, m)
    return qc


def logical_error_from_counts(counts):
    """Majority vote on the data bits (first field of each count key)."""
    bad = sum(c for key, c in counts.items() if key.split()[0].count("1") >= 2)
    return bad / sum(counts.values())
