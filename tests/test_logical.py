import pytest

from qec import logical
from qec.memory import logical_error_rate, memory_circuit, sample
from qec.neural import NeuralDecoder


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("seed", range(5))
def test_surgery_makes_bell_pair(d, seed):
    sim, zz, seam, z1z2, x1x2 = logical.bell_pair_by_surgery(d, seed)
    assert sim.peek_observable_expectation(z1z2) == 1 - 2 * zz
    assert sim.peek_observable_expectation(x1x2) == 1 - 2 * seam


def test_distillation_leading_order():
    error, accept = logical.distill_15_to_1(1e-3)
    assert error == pytest.approx(35e-9, rel=0.02)
    assert accept == pytest.approx(1 - 15e-3, abs=2e-4)


def test_neural_decoder_beats_guessing_no_flip():
    circuit = memory_circuit("surface", 3, 0.005)
    detectors, flips = sample(circuit, 50_000, seed=1)
    net = NeuralDecoder(circuit.num_detectors)
    net.train(detectors, flips, epochs=5)
    test_x, test_y = sample(circuit, 50_000, seed=2)
    assert (net.decode_batch(test_x) != test_y).mean() < 0.7 * test_y.mean()
