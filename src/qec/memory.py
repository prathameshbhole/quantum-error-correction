"""Memory experiments under circuit-level noise."""
import numpy as np
import pymatching
import stim

TASKS = {"repetition": "repetition_code:memory", "surface": "surface_code:rotated_memory_z"}


def memory_circuit(code, distance, p, rounds=None):
    """d rounds by default; the same p for every noise location."""
    return stim.Circuit.generated(
        TASKS[code],
        distance=distance,
        rounds=rounds or distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def matcher(circuit):
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def sample(circuit, shots, seed=0):
    """Return detector events and true logical flips."""
    return circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)


def logical_error_rate(circuit, shots, decoder=None, seed=0):
    """Return (rate, standard error). The default decoder is matching."""
    detectors, observables = sample(circuit, shots, seed)
    predicted = (decoder or matcher(circuit)).decode_batch(detectors)
    rate = float(np.mean(np.any(predicted != observables, axis=1)))
    return rate, float(np.sqrt(rate * (1 - rate) / shots))
