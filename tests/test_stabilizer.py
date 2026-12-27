import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qec import codes
from qec.stabilizer import pauli, single_errors

ALL = [codes.five_qubit, codes.steane, codes.shor_code]


@pytest.mark.parametrize("make", ALL)
def test_corrects_single_errors(make):
    code = make()
    assert not any(code.fails(e) for e in single_errors(code.n))


@pytest.mark.parametrize("make", ALL)
def test_knill_laflamme(make):
    code = make()
    assert code.knill_laflamme(["I" * code.n] + single_errors(code.n))


def test_five_qubit_saturates_hamming_bound():
    code = codes.five_qubit()
    syndromes = {code.syndrome(e) for e in ["IIIII"] + single_errors(5)}
    assert len(syndromes) == 16


@pytest.mark.parametrize("bit", [0, 1])
def test_steane_encoder(bit):
    qc = QuantumCircuit(7)
    if bit:
        qc.x(2)
    qc.compose(codes.steane_encoder(), inplace=True)
    expected = codes.steane().basis()[:, bit]
    assert abs(np.vdot(expected, Statevector(qc).data)) == pytest.approx(1)


def test_syndrome_circuit():
    code = codes.five_qubit()
    state = Statevector(np.kron(np.eye(16)[0], code.basis()[:, 0]))
    state = state.evolve(pauli("IYIII"), range(5)).evolve(code.syndrome_circuit())
    probs = state.probabilities_dict(qargs=range(5, 9))
    measured = max(probs, key=probs.get)[::-1]
    assert tuple(map(int, measured)) == code.syndrome("IYIII")
    assert max(probs.values()) == pytest.approx(1)
