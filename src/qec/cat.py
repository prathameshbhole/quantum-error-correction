"""Effective Pauli model of cat qubits with a classical code against phase flips."""
import numpy as np
from ldpc import BpOsdDecoder


def cat_error_rates(nbar, kappa_ratio=0.01):
    """Per cycle: phase flips grow linearly, bit flips fall exponentially with nbar."""
    return nbar * kappa_ratio, 0.5 * np.exp(-2 * nbar)


def repetition_checks(d):
    return (np.eye(d - 1, d, dtype=np.uint8) + np.eye(d - 1, d, 1, dtype=np.uint8)) % 2


def cyclic_checks():
    """[15,4,8] cyclic code with weight-3 checks, from 1 + x + x^4."""
    return np.array([np.roll([1, 1, 0, 0, 1] + [0] * 10, i) for i in range(15)], dtype=np.uint8)


def phase_failure_rate(h, p, rounds, shots, seed=0):
    """Data and measurement flips with probability p; the last round is perfect."""
    m, n = h.shape
    time_part = np.eye(rounds, rounds - 1, dtype=np.uint8) + np.eye(rounds, rounds - 1, -1, dtype=np.uint8)
    h_st = np.hstack(
        [np.kron(np.eye(rounds, dtype=np.uint8), h), np.kron(time_part, np.eye(m, dtype=np.uint8))]
    )
    decoder = BpOsdDecoder(
        h_st, error_rate=float(p), max_iter=30, bp_method="minimum_sum", osd_method="osd_0"
    )
    rng = np.random.default_rng(seed)
    failures = 0
    for _ in range(shots):
        error = (rng.random(h_st.shape[1]) < p).astype(np.uint8)
        residual = error ^ decoder.decode((h_st @ error % 2).astype(np.uint8))
        data = residual[: n * rounds].reshape(rounds, n).sum(axis=0) % 2
        failures += bool(data.any())
    return failures / shots


def per_cycle_error(h, nbar, rounds, shots, blocks=1, seed=0):
    """Total logical error per cycle for `blocks` copies of the code."""
    pz, px = cat_error_rates(nbar)
    phase = phase_failure_rate(h, pz, rounds, shots, seed)
    ok = (1 - phase) ** blocks * (1 - px) ** (h.shape[1] * blocks * rounds)
    return float(1 - ok ** (1 / rounds))
