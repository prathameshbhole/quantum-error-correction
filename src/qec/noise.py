"""Single-qubit Pauli channels."""
import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def pauli_channel(rho, px=0.0, py=0.0, pz=0.0):
    """Apply X, Y, Z errors with probabilities px, py, pz."""
    out = (1 - px - py - pz) * rho
    for p, P in ((px, X), (py, Y), (pz, Z)):
        out = out + p * P @ rho @ P.conj().T
    return out


def fidelity(psi, rho):
    """<psi|rho|psi> for a pure state psi."""
    return float(np.real(np.conj(psi) @ rho @ psi))
