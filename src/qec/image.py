"""NEQR image encoding, and noisy storage of its qubits protected by QEC codes.

A code is simulated on its own to get logical flips, which are then applied to the
image readouts. "flips" arrays have shape (samples, k, 2): column 0 flips a qubit
stored in the Z basis, column 1 a qubit stored in the X basis.
"""
import numpy as np
import pymatching
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from . import biased, qldpc
from .union_find import UnionFindDecoder

BITS = 8  # grey levels


def phantom(size=32):
    """Modified Shepp-Logan phantom as uint8."""
    ellipses = (  # intensity, a, b, x0, y0, angle in degrees
        (1, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0),
        (-.2, .11, .31, .22, 0, -18), (-.2, .16, .41, -.22, 0, 18),
        (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
        (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0),
        (.1, .023, .023, 0, -.606, 0), (.1, .023, .046, .06, -.605, 0),
    )
    axis = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(axis, -axis)
    img = np.zeros((size, size))
    for value, a, b, x0, y0, angle in ellipses:
        t = np.deg2rad(angle)
        u = (x - x0) * np.cos(t) + (y - y0) * np.sin(t)
        v = -(x - x0) * np.sin(t) + (y - y0) * np.cos(t)
        img[(u / a) ** 2 + (v / b) ** 2 <= 1] += value
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)


def neqr_circuit(img):
    """Qubits 0..7 hold the grey value, the rest the pixel position."""
    flat = img.ravel()
    n_pos = int(np.log2(flat.size))
    assert 2**n_pos == flat.size
    qc = QuantumCircuit(BITS + n_pos)
    position = list(range(BITS, BITS + n_pos))
    qc.h(position)
    for index, value in enumerate(flat):
        if value == 0:
            continue
        zeros = [q for i, q in enumerate(position) if not (index >> i) & 1]
        if zeros:
            qc.x(zeros)
        for bit in range(BITS):
            if (int(value) >> bit) & 1:
                qc.mcx(position, bit)
        if zeros:
            qc.x(zeros)
    qc.measure_all()
    return qc


def readouts(img, shots, seed=0):
    """Measured bits, shape (shots, qubits), column i being qubit i."""
    result = AerSimulator().run(neqr_circuit(img), shots=shots, seed_simulator=seed, memory=True).result()
    return np.array([[int(b) for b in reversed(s)] for s in result.get_memory()], dtype=np.uint8)


def reconstruct(bits, shape):
    """Mean grey value of the readouts at each position."""
    weights = 1 << np.arange(bits.shape[1])
    outcome = bits.astype(np.int64) @ weights
    position, value = outcome >> BITS, outcome & (2**BITS - 1)
    size = shape[0] * shape[1]
    total = np.bincount(position, weights=value, minlength=size)
    count = np.bincount(position, minlength=size)
    return (total / np.maximum(count, 1)).reshape(shape)


def apply_flips(bits, flips, seed=0):
    """Give every readout and qubit a random logical qubit sample from `flips`.

    Qubits are stored alternately in the Z and X basis, so both error types count.
    """
    rng = np.random.default_rng(seed)
    shots, n = bits.shape
    k = flips.shape[1]
    blocks = -(-n // k)
    drawn = flips[rng.integers(len(flips), size=(shots, blocks))].reshape(shots, blocks * k, 2)[:, :n]
    basis = np.arange(n) % 2
    return bits ^ drawn[:, np.arange(n), basis]


def scores(img, out, clean, noisy):
    """Percentages: correct readouts, image similarity, pixels within 5 grey levels."""
    diff = np.abs(out - img.astype(float))
    return (
        float((clean == noisy).all(axis=1).mean() * 100),
        float((1 - diff.mean() / 255) * 100),
        float((diff <= 5).mean() * 100),
    )


def noise(samples, n, p, eta, rng):
    """X and Z parts of Pauli noise with total probability p and bias eta."""
    px = py = p / (2 * (eta + 1))
    pz = p * eta / (eta + 1)
    u = rng.random((samples, n))
    return (u < px + py).astype(np.uint8), ((u >= px) & (u < px + py + pz)).astype(np.uint8), px + py, pz + py


def paired_logicals(hx, hz):
    """Logical X and Z bases with Lx[i].Lz[j] = delta_ij."""
    lz, lx = qldpc.logical_z(hx, hz), qldpc.logical_z(hz, hx)
    k = len(lz)
    augmented = np.hstack([lx @ lz.T % 2, np.eye(k, dtype=np.uint8)]).astype(np.uint8)
    inverse = qldpc.row_reduce(augmented)[0][:, k:]
    return (inverse @ lx % 2).astype(np.uint8), lz


def _logical_flips(h, logicals, errors, prob, decoder):
    """Logical flips left after decoding each row of errors."""
    out = errors @ logicals.T % 2
    if len(h) == 0:
        return out
    priors = np.clip(prob, 1e-9, 0.499)
    if decoder in ("matching", "union-find"):
        matching = pymatching.Matching.from_check_matrix(
            h, weights=np.log((1 - priors) / priors), faults_matrix=logicals
        )
        solver = matching if decoder == "matching" else UnionFindDecoder(matching)
        decode = solver.decode
    elif hasattr(decoder, "decode_batch"):
        decode = lambda s: decoder.decode_batch(s[None, :])[0]
    else:
        solver = qldpc.make_decoder(decoder, h, priors)
        decode = lambda s: logicals @ solver.decode(s) % 2
    syndromes = (errors @ h.T % 2).astype(np.uint8)
    unique, inverse = np.unique(syndromes, axis=0, return_inverse=True)
    predicted = np.array([np.asarray(decode(s)) for s in unique], dtype=np.uint8)
    return out ^ predicted[inverse.ravel()]


def css_flips(hx, hz, decoder, p, eta=0.5, samples=10_000, seed=0, rotate=None, decoders=None):
    """Logical flips of a CSS code. `rotate` marks qubits with a Hadamard (XZZX)."""
    rng = np.random.default_rng(seed)
    n = hx.shape[1]
    ex, ez, qx, qz = noise(samples, n, p, eta, rng)
    prob_x, prob_z = np.full(n, qx), np.full(n, qz)
    if rotate is not None:
        ex[:, rotate], ez[:, rotate] = ez[:, rotate].copy(), ex[:, rotate].copy()
        prob_x[rotate], prob_z[rotate] = prob_z[rotate].copy(), prob_x[rotate].copy()
    lx, lz = paired_logicals(hx, hz)
    dx, dz = decoders or (decoder, decoder)
    z_basis = _logical_flips(hz, lz, ex, prob_x, dx)
    x_basis = _logical_flips(hx, lx, ez, prob_z, dz)
    return np.stack([z_basis, x_basis], axis=2).astype(np.uint8)


def lookup_flips(code, p, eta=0.5, samples=10_000, seed=0):
    """Logical flips of a small stabilizer code with its lookup table."""
    rng = np.random.default_rng(seed)
    ex, ez, _, _ = noise(samples, code.n, p, eta, rng)
    letters = np.array([["I", "Z"], ["X", "Y"]])
    cache, out = {}, np.zeros((samples, 1, 2), dtype=np.uint8)
    for i in range(samples):
        error = "".join(letters[ex[i], ez[i]])
        if error not in cache:
            fix = code.table[code.syndrome(error)]
            residual_syndrome = [
                int(sum("I" not in (a, b) and a != b for a, b in zip(error, l)) % 2)
                ^ int(sum("I" not in (a, b) and a != b for a, b in zip(fix, l)) % 2)
                for l in (code.logical_z, code.logical_x)
            ]
            cache[error] = residual_syndrome
        out[i, 0] = cache[error]
    return out


def color_code(d):
    """Triangular 6.6.6 color code; returns its check matrix (used for X and Z)."""
    side = 3 * (d - 1) // 2
    points = [(a, b) for a in range(side + 1) for b in range(side + 1 - a)]
    faces = [q for q in points if (q[0] - q[1]) % 3 == 1]
    data = [q for q in points if q not in faces]
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    h = np.zeros((len(faces), len(data)), dtype=np.uint8)
    for i, (a, b) in enumerate(faces):
        for da, db in steps:
            if (a + da, b + db) in data:
                h[i, data.index((a + da, b + db))] = 1
    return h


def surface(d):
    hx, hz, _, _ = biased.rotated_surface(d)
    rotate = (np.indices((d, d)).sum(axis=0) % 2 == 1).ravel()
    return hx, hz, rotate
