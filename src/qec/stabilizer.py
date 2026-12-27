"""Small stabilizer codes. Paulis are strings; character i acts on qubit i."""
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli


def commute(a, b):
    return sum("I" not in (p, q) and p != q for p, q in zip(a, b)) % 2 == 0


def weight(p):
    return len(p) - p.count("I")


def pauli(p):
    """Qiskit orders labels with qubit 0 on the right."""
    return Pauli(p[::-1])


def single_errors(n):
    return ["I" * i + e + "I" * (n - i - 1) for i in range(n) for e in "XYZ"]


def all_errors(n):
    return ("".join(p) for p in product("IXYZ", repeat=n))


class Code:
    def __init__(self, stabilizers, logical_x, logical_z):
        assert all(commute(a, b) for a in stabilizers for b in stabilizers)
        assert all(commute(s, logical) for s in stabilizers for logical in (logical_x, logical_z))
        assert not commute(logical_x, logical_z)
        self.stabilizers = stabilizers
        self.logical_x, self.logical_z = logical_x, logical_z
        self.n = len(logical_x)
        self._table = None

    def syndrome(self, error):
        return tuple(int(not commute(error, s)) for s in self.stabilizers)

    @property
    def table(self):
        """Lowest-weight correction for every syndrome."""
        if self._table is None:
            self._table = {}
            for e in sorted(all_errors(self.n), key=weight):
                self._table.setdefault(self.syndrome(e), e)
        return self._table

    def fails(self, error):
        """True if error followed by its correction is a logical operator."""
        fix = self.table[self.syndrome(error)]
        # the residual anticommutes with L if exactly one of the two factors does
        return any(commute(error, l) != commute(fix, l) for l in (self.logical_x, self.logical_z))

    def logical_error_rates(self, ps):
        """Exact rates under depolarizing noise, by enumerating all errors."""
        counts = np.zeros(self.n + 1)
        for e in all_errors(self.n):
            if self.fails(e):
                counts[weight(e)] += 1
        return [sum(c * (p / 3) ** w * (1 - p) ** (self.n - w) for w, c in enumerate(counts)) for p in ps]

    def basis(self):
        """Columns are |0_L> and |1_L> as state vectors."""
        dim = 2**self.n
        proj = np.eye(dim)
        for s in self.stabilizers + [self.logical_z]:
            proj = proj @ (np.eye(dim) + pauli(s).to_matrix()) / 2
        zero = proj[:, np.argmax(np.linalg.norm(proj, axis=0))]
        zero = zero / np.linalg.norm(zero)
        return np.column_stack([zero, pauli(self.logical_x).to_matrix() @ zero])

    def knill_laflamme(self, errors):
        """Check P Ea^dag Eb P = c_ab P for every pair of errors."""
        v = self.basis()
        images = [pauli(e).to_matrix() @ v for e in errors]
        for a in images:
            for b in images:
                m = a.conj().T @ b
                if not np.allclose(m, m[0, 0] * np.eye(2)):
                    return False
        return True

    def syndrome_circuit(self):
        """Measure each stabilizer onto its own ancilla (no measure gates)."""
        m = len(self.stabilizers)
        qc = QuantumCircuit(self.n + m)
        for i, s in enumerate(self.stabilizers):
            a = self.n + i
            qc.h(a)
            for q, p in enumerate(s):
                if p != "I":
                    getattr(qc, "c" + p.lower())(a, q)
            qc.h(a)
        return qc
