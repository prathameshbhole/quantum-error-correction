"""Lattice surgery (noiseless) and 15-to-1 magic state distillation."""
from itertools import product

import numpy as np
import stim


def patch_checks(rows, cols, offset=0, width=None):
    """Rotated surface code checks on rows x cols data qubits, as (type, qubits).

    Qubit (r, c) has index (r + offset) * width + c.
    """
    width = width or cols
    checks = []
    for i in range(-1, rows):
        for j in range(-1, cols):
            qubits = [
                (r + offset) * width + c
                for r in (i, i + 1) for c in (j, j + 1)
                if 0 <= r < rows and 0 <= c < cols
            ]
            kind = "X" if (i + j) % 2 == 0 else "Z"
            if len(qubits) == 1 or (i in (-1, rows - 1) and kind == "Z"):
                continue
            if j in (-1, cols - 1) and kind == "X":
                continue
            checks.append((kind, qubits))
    return checks


def operator(kind, qubits, n):
    p = stim.PauliString(n)
    for q in qubits:
        p[q] = kind
    return p


def bell_pair_by_surgery(d=3, seed=0):
    """Merge and split two |+> patches. d must be odd.

    Returns (simulator, merge outcome, seam outcome, Z1Z2 operator, X1X2 operator).
    The outcomes are bits: 0 means +1.
    """
    n = (2 * d + 1) * d
    seam = [d * d + c for c in range(d)]
    patches = patch_checks(d, d, 0, d) + patch_checks(d, d, d + 1, d)
    merged = patch_checks(2 * d + 1, d)
    sim = stim.TableauSimulator(seed=seed)
    sim.h(*range(n))

    def measure(checks):
        return [sim.measure_observable(operator(k, q, n)) for k, q in checks]

    measure(patches)
    outcomes = measure(merged)
    # the new Z checks touch the seam; their product is Z1 Z2
    zz = sum(o for (k, q), o in zip(merged, outcomes) if k == "Z" and set(q) & set(seam)) % 2
    xs = [sim.measure_observable(operator("X", [q], n)) for q in seam]
    measure(patches)
    row = lambda r: [r * d + c for c in range(d)]
    z1z2 = operator("Z", row(d - 1) + row(d + 1), n)
    x1x2 = operator("X", [r * d for r in range(2 * d + 1) if r != d], n)
    return sim, zz, int(xs[0]), z1z2, x1x2


def distill_15_to_1(p):
    """Exact (output error, acceptance) for independent Z errors on 15 T gates."""
    checks = np.array([[(q >> b) & 1 for q in range(1, 16)] for b in range(4)])
    errors = np.array(list(product((0, 1), repeat=15)))
    accepted = errors[~(errors @ checks.T % 2).any(axis=1)]
    w = accepted.sum(axis=1)
    prob = p**w * (1 - p) ** (15 - w)
    return float(prob[w % 2 == 1].sum() / prob.sum()), float(prob.sum())
