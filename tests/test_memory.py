import numpy as np
import pytest

from qec.memory import logical_error_rate, matcher, memory_circuit
from qec.union_find import UnionFindDecoder


@pytest.mark.parametrize("code", ["repetition", "surface"])
def test_no_noise_no_errors(code):
    assert logical_error_rate(memory_circuit(code, 3, 0.0), 100)[0] == 0


@pytest.mark.parametrize("code", ["repetition", "surface"])
@pytest.mark.parametrize("distance", [3, 5])
def test_union_find_corrects_single_edges(code, distance):
    matching = matcher(memory_circuit(code, distance, 0.001))
    decoder = UnionFindDecoder(matching)
    for u, v, data in matching.edges():
        syndrome = np.zeros(matching.num_detectors, dtype=np.uint8)
        syndrome[u] = 1
        if v is not None:
            syndrome[v] = 1
        assert set(np.flatnonzero(decoder.decode(syndrome))) == data["fault_ids"]


def test_distance_helps_below_threshold():
    rates = [logical_error_rate(memory_circuit("surface", d, 0.002), 100_000)[0] for d in (3, 5)]
    assert rates[1] < rates[0]
