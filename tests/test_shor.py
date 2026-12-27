import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace, state_fidelity

from qec import shor


@pytest.mark.parametrize("gate", ["x", "y", "z"])
@pytest.mark.parametrize("qubit", range(9))
def test_corrects_any_single_error(gate, qubit):
    target = QuantumCircuit(1)
    target.ry(1.1, 0)
    target.rz(0.4, 0)
    qc = QuantumCircuit(9)
    qc.compose(target, [0], inplace=True)
    qc.compose(shor.encoder(), inplace=True)
    getattr(qc, gate)(qubit)
    qc.compose(shor.decoder(), inplace=True)
    out = partial_trace(Statevector(qc), range(1, 9))
    assert state_fidelity(out, Statevector(target)) == pytest.approx(1)


def test_no_weight_one_failures():
    assert shor._weights()[:2] == [0, 0]
