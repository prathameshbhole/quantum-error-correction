import numpy as np
import pytest

from qec import image, qldpc


def test_neqr_round_trip():
    img = image.phantom(8)
    bits = image.readouts(img, 4000)
    assert np.array_equal(image.reconstruct(bits, img.shape), img)


@pytest.mark.parametrize("d", [3, 5])
def test_color_code(d):
    h = image.color_code(d)
    assert h.shape[1] == (3 * d * d + 1) // 4
    assert not (h @ h.T % 2).any()
    assert h.shape[1] - 2 * qldpc.rank(h) == 1


def test_no_noise_no_flips():
    hx, hz, _ = image.surface(3)
    assert not image.css_flips(hx, hz, "matching", 1e-12, samples=200).any()


def test_qec_reduces_flips():
    hx, hz, _ = image.surface(5)
    assert image.css_flips(hx, hz, "matching", 0.02).mean() < 0.005


@pytest.mark.parametrize("d", [3, 5])
def test_union_find_on_check_matrix(d):
    hx, hz, _ = image.surface(d)
    assert image.css_flips(hx, hz, "union-find", 0.02, samples=500).mean() < 0.05
