import numpy as np
import pytest

from qec import qldpc
from qec.codes import HAMMING


def params(hx, hz):
    assert not (hx @ hz.T % 2).any()
    n = hx.shape[1]
    return n, n - qldpc.rank(hx) - qldpc.rank(hz)


def test_gross_code_parameters():
    hx, hz = qldpc.gross_code()
    assert params(hx, hz) == (144, 12)
    assert set(hx.sum(axis=1)) == set(hz.sum(axis=1)) == {6}
    assert len(qldpc.logical_z(hx, hz)) == 12


def test_hypergraph_product_parameters():
    assert params(*qldpc.hypergraph_product(HAMMING, HAMMING)) == (58, 16)


@pytest.mark.parametrize("name", ["bp", "bp-osd", "relay-bp"])
def test_decoders_fix_single_errors(name):
    hx, hz = qldpc.gross_code()
    check, _, priors = qldpc.phenomenological(hz, qldpc.logical_z(hx, hz), 0.01, 1)
    decoder = qldpc.make_decoder(name, check, priors)
    for q in range(0, 144, 7):
        error = np.eye(144, dtype=np.uint8)[q]
        assert np.array_equal(decoder.decode((check @ error % 2).astype(np.uint8)), error)


def test_color_code_distance_helps():
    rates = [qldpc.evaluate(*qldpc.color_code(d, 0.001), "bp-osd", 4000)[0] for d in (3, 5)]
    assert rates[1] < rates[0]
