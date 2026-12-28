"""CSS qLDPC codes, color-code circuits and general parity-check decoders."""
import time

import numpy as np
import relay_bp
import stim
from ldpc import BpDecoder, BpOsdDecoder
from scipy.sparse import csr_matrix


def row_reduce(a):
    """Reduced row echelon form over GF(2); returns (matrix, pivot columns)."""
    a = a.copy() % 2
    pivots = []
    for col in range(a.shape[1]):
        r = len(pivots)
        rows = np.flatnonzero(a[r:, col]) + r
        if len(rows) == 0:
            continue
        a[[r, rows[0]]] = a[[rows[0], r]]
        for other in np.flatnonzero(a[:, col]):
            if other != r:
                a[other] ^= a[r]
        pivots.append(col)
    return a[: len(pivots)], pivots


def rank(a):
    return len(row_reduce(a)[1])


def nullspace(a):
    r, pivots = row_reduce(a)
    free = [c for c in range(a.shape[1]) if c not in pivots]
    basis = np.zeros((len(free), a.shape[1]), dtype=np.uint8)
    for i, f in enumerate(free):
        basis[i, f] = 1
        basis[i, pivots] = r[:, f]
    return basis


def logical_z(hx, hz):
    """A basis of Z logicals: ker(hx) modulo the rows of hz."""
    stack, out = hz.copy(), []
    for v in nullspace(hx):
        if rank(np.vstack([stack, v])) > rank(stack):
            stack = np.vstack([stack, v])
            out.append(v)
    return np.array(out, dtype=np.uint8)


def hypergraph_product(h1, h2):
    (m1, n1), (m2, n2) = h1.shape, h2.shape
    eye = lambda k: np.eye(k, dtype=np.uint8)
    hx = np.hstack([np.kron(h1, eye(n2)), np.kron(eye(m1), h2.T)])
    hz = np.hstack([np.kron(eye(n1), h2), np.kron(h1.T, eye(m2))])
    return hx.astype(np.uint8), hz.astype(np.uint8)


def gross_code():
    """[[144,12,12]] bivariate bicycle code (Bravyi et al. 2024)."""
    l, m = 12, 6
    x = np.kron(np.roll(np.eye(l, dtype=np.uint8), 1, axis=1), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(l, dtype=np.uint8), np.roll(np.eye(m, dtype=np.uint8), 1, axis=1))
    power = np.linalg.matrix_power
    a = (power(x, 3) + y + power(y, 2)) % 2
    b = (power(y, 3) + x + power(x, 2)) % 2
    return np.hstack([a, b]), np.hstack([b.T, a.T])


def phenomenological(h, logicals, p, rounds):
    """Data and measurement flips each round; the last round is perfect.

    Returns (check matrix, logical matrix, error priors). rounds=1 is code capacity.
    """
    m = h.shape[0]
    eye_t = np.eye(rounds, dtype=np.uint8)
    time_part = eye_t[:, :-1] + np.eye(rounds, rounds - 1, -1, dtype=np.uint8)
    check = np.hstack([np.kron(eye_t, h), np.kron(time_part, np.eye(m, dtype=np.uint8))])
    extra = np.zeros((len(logicals), m * (rounds - 1)), dtype=np.uint8)
    obs = np.hstack([np.tile(logicals, rounds), extra])
    return check, obs, np.full(check.shape[1], p)


def color_code(distance, p):
    """Circuit-level color-code memory from Stim, as (check, logical, priors)."""
    circuit = stim.Circuit.generated(
        "color_code:memory_xyz",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )
    dem = circuit.detector_error_model().flattened()
    errors = [i for i in dem if i.type == "error"]
    check = np.zeros((dem.num_detectors, len(errors)), dtype=np.uint8)
    obs = np.zeros((dem.num_observables, len(errors)), dtype=np.uint8)
    for j, inst in enumerate(errors):
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                check[t.val, j] ^= 1
            elif t.is_logical_observable_id():
                obs[t.val, j] ^= 1
    return check, obs, np.array([e.args_copy()[0] for e in errors])


def make_decoder(name, check, priors):
    h = csr_matrix(check)
    if name == "relay-bp":
        return relay_bp.RelayDecoderF64(h, priors, num_sets=60, set_max_iter=60)
    options = dict(
        error_channel=list(priors), max_iter=100, bp_method="minimum_sum", ms_scaling_factor=0.625
    )
    if name == "bp":
        return BpDecoder(h, **options)
    if name == "bp-osd":
        return BpOsdDecoder(h, osd_method="osd_cs", osd_order=7, **options)
    raise ValueError(name)


def evaluate(check, obs, priors, name, shots, seed=0):
    """Failure rate and per-shot decoding time in microseconds (median, 99th percentile)."""
    decoder = make_decoder(name, check, priors)
    h, logicals = csr_matrix(check, dtype=np.int32), csr_matrix(obs, dtype=np.int32)
    rng = np.random.default_rng(seed)
    failures, times = 0, []
    for _ in range(shots):
        error = (rng.random(check.shape[1]) < priors).astype(np.uint8)
        syndrome = (h @ error % 2).astype(np.uint8)
        start = time.perf_counter()
        guess = decoder.decode(syndrome)
        times.append(time.perf_counter() - start)
        wrong = np.any(h @ guess % 2 != syndrome) or np.any(logicals @ (guess ^ error) % 2)
        failures += bool(wrong)
    return failures / shots, float(np.median(times) * 1e6), float(np.percentile(times, 99) * 1e6)
