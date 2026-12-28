"""Rotated surface code and its XZZX variant under biased noise (perfect measurement)."""
import numpy as np
import pymatching


def rotated_surface(d):
    """Return Hx, Hz, logical X, logical Z for a distance-d patch."""
    hx, hz = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            row = np.zeros((d, d), dtype=np.uint8)
            row[max(i, 0) : i + 2, max(j, 0) : j + 2] = 1
            is_x = (i + j) % 2 == 0
            top_bottom, left_right = i in (-1, d - 1), j in (-1, d - 1)
            if row.sum() == 1 or (top_bottom and not is_x) or (left_right and is_x):
                continue
            (hx if is_x else hz).append(row.ravel())
    xl, zl = np.zeros((2, d, d), dtype=np.uint8)
    xl[:, 0] = 1
    zl[0, :] = 1
    return np.array(hx), np.array(hz), xl.ravel(), zl.ravel()


def logical_error_rate(d, p, eta, xzzx, shots=20_000, seed=0):
    """eta = pZ / (pX + pY). X and Z parts are matched independently."""
    hx, hz, xl, zl = rotated_surface(d)
    px = py = p / (2 * (eta + 1))
    pz = p * eta / (eta + 1)
    n = d * d
    u = np.random.default_rng(seed).random((shots, n))
    x_part = u < px + py
    z_part = (u >= px) & (u < px + py + pz)
    prob_x, prob_z = np.full(n, px + py), np.full(n, pz + py)
    if xzzx:  # Hadamard on every other qubit swaps the roles of X and Z there
        rot = (np.indices((d, d)).sum(axis=0) % 2 == 1).ravel()
        x_part[:, rot], z_part[:, rot] = z_part[:, rot], x_part[:, rot]
        prob_x[rot], prob_z[rot] = prob_z[rot], prob_x[rot]
    failed = np.zeros(shots, dtype=bool)
    for h, logical, errors, prob in ((hx, xl, z_part, prob_z), (hz, zl, x_part, prob_x)):
        matching = pymatching.Matching.from_check_matrix(
            h, weights=np.log((1 - prob) / prob), faults_matrix=logical[None, :]
        )
        predicted = matching.decode_batch((errors @ h.T % 2).astype(np.uint8))[:, 0]
        failed |= predicted != errors @ logical % 2
    return float(failed.mean())


def crossing(eta, xzzx, ps, distances=(5, 9)):
    """p where the two distances cross, by linear interpolation."""
    small, large = (np.array([logical_error_rate(d, p, eta, xzzx) for p in ps]) for d in distances)
    diff = large - small
    for i in range(len(ps) - 1):
        if diff[i] < 0 <= diff[i + 1]:
            return float(ps[i] - diff[i] * (ps[i + 1] - ps[i]) / (diff[i + 1] - diff[i]))
    return float("nan")
