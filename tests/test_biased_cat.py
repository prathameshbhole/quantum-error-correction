from itertools import product

import numpy as np
import pytest

from qec import biased, cat


@pytest.mark.parametrize("d", [3, 5])
def test_surface_code_matrices(d):
    hx, hz, xl, zl = biased.rotated_surface(d)
    assert len(hx) + len(hz) == d * d - 1
    assert not (hx @ hz.T % 2).any()
    assert not (hz @ xl % 2).any() and not (hx @ zl % 2).any()
    assert xl @ zl % 2 == 1


def test_xzzx_wins_under_strong_bias():
    css = biased.logical_error_rate(7, 0.15, 100, False)
    xzzx = biased.logical_error_rate(7, 0.15, 100, True)
    assert xzzx < css / 3


def test_cyclic_code_parameters():
    h = cat.cyclic_checks()
    words = [w for w in product((0, 1), repeat=15) if not (h @ w % 2).any()]
    assert len(words) == 16
    assert min(sum(w) for w in words if any(w)) == 8


def test_no_noise_no_failures():
    assert cat.phase_failure_rate(cat.repetition_checks(5), 1e-12, 3, 50) == 0


def test_longer_repetition_code_is_better():
    rates = [cat.phase_failure_rate(cat.repetition_checks(d), 0.03, d, 4000) for d in (3, 7)]
    assert rates[1] < rates[0]
