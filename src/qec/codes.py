"""Code definitions."""
import numpy as np
from qiskit import QuantumCircuit

from .stabilizer import Code

HAMMING = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]])


def css_stabilizers(hx, hz):
    """CSS construction; requires hx hz^T = 0 (mod 2)."""
    assert not (hx @ hz.T % 2).any()
    return [
        "".join(p if bit else "I" for bit in row)
        for h, p in ((hx, "X"), (hz, "Z"))
        for row in h
    ]


def five_qubit():
    return Code(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], "XXXXX", "ZZZZZ")


def steane():
    return Code(css_stabilizers(HAMMING, HAMMING), "X" * 7, "Z" * 7)


def shor_code():
    zz = ["ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII", "IIIIIIZZI", "IIIIIIIZZ"]
    # for this code the logical X is a string of Z, and the reverse
    return Code(zz + ["XXXXXXIII", "IIIXXXXXX"], "Z" * 9, "X" * 9)


def steane_encoder():
    """Encode the state of qubit 2."""
    qc = QuantumCircuit(7)
    qc.cx(2, 4)
    qc.cx(2, 5)
    for pivot, rest in ((3, (4, 5, 6)), (1, (2, 5, 6)), (0, (2, 4, 6))):
        qc.h(pivot)
        for target in rest:
            qc.cx(pivot, target)
    return qc
