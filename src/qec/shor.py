"""Shor [[9,1,3]] code."""
from itertools import product

from qiskit import QuantumCircuit

BLOCKS = (0, 3, 6)


def encoder():
    qc = QuantumCircuit(9)
    qc.cx(0, 3)
    qc.cx(0, 6)
    for b in BLOCKS:
        qc.h(b)
        qc.cx(b, b + 1)
        qc.cx(b, b + 2)
    return qc


def decoder():
    """Decode and correct coherently; the logical state ends on qubit 0."""
    qc = QuantumCircuit(9)
    for b in BLOCKS:
        qc.cx(b, b + 1)
        qc.cx(b, b + 2)
        qc.ccx(b + 2, b + 1, b)
        qc.h(b)
    qc.cx(0, 3)
    qc.cx(0, 6)
    qc.ccx(6, 3, 0)
    return qc


def is_logical_error(x, z):
    """x, z: 9 bits each, the X and Z parts of a Pauli error."""
    # two or more X in a block defeats that block; two defeated blocks cancel
    bad_x = sum(sum(x[b : b + 3]) >= 2 for b in BLOCKS) % 2 == 1
    # Z errors act on a block only through their parity
    bad_z = sum(sum(z[b : b + 3]) % 2 for b in BLOCKS) >= 2
    return bad_x or bad_z


def _weights():
    """Count failing errors by weight, over all 4^9 Pauli errors."""
    counts = [0] * 10
    paulis = ((0, 0), (1, 0), (1, 1), (0, 1))  # I, X, Y, Z
    for err in product(paulis, repeat=9):
        x, z = zip(*err)
        if is_logical_error(x, z):
            counts[sum(a or b for a, b in err)] += 1
    return counts


def logical_error_rates(ps):
    """Exact logical error rate under depolarizing noise for each p in ps."""
    counts = _weights()
    return [sum(c * (p / 3) ** w * (1 - p) ** (9 - w) for w, c in enumerate(counts)) for p in ps]
