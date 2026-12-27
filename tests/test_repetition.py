import pytest
from qiskit_aer import AerSimulator

from qec import repetition as rep


def test_analytic_three_qubits():
    p = 0.1
    assert rep.logical_error_rate(3, p) == pytest.approx(3 * p**2 - 2 * p**3)


def test_monte_carlo_matches_analytic():
    assert rep.monte_carlo(5, 0.2, 200_000) == pytest.approx(rep.logical_error_rate(5, 0.2), abs=0.003)


def test_circuit_matches_analytic():
    result = AerSimulator().run(rep.three_qubit_circuit(0.2), shots=100_000, seed_simulator=1).result()
    rate = rep.logical_error_from_counts(result.get_counts())
    assert rate == pytest.approx(rep.logical_error_rate(3, 0.2), abs=0.005)
