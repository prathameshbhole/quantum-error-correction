import numpy as np
import pytest

from qec.noise import fidelity, pauli_channel


def test_depolarizing_fidelity():
    psi = np.array([np.cos(0.3), np.exp(0.7j) * np.sin(0.3)])
    rho = pauli_channel(np.outer(psi, psi.conj()), 0.1, 0.1, 0.1)
    assert np.trace(rho).real == pytest.approx(1)
    assert fidelity(psi, rho) == pytest.approx(1 - 2 * 0.3 / 3)
