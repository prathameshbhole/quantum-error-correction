"""A one-hidden-layer neural decoder in NumPy."""
import numpy as np


class NeuralDecoder:
    def __init__(self, inputs, hidden=64, seed=0):
        self.rng = np.random.default_rng(seed)
        self.weights = [
            self.rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)),
            np.zeros(hidden),
            self.rng.normal(0, 1 / np.sqrt(hidden), hidden),
            np.zeros(1),
        ]

    def _forward(self, x):
        w1, b1, w2, b2 = self.weights
        h = np.maximum(x @ w1 + b1, 0)
        return h, 1 / (1 + np.exp(-np.clip(h @ w2 + b2, -30, 30)))

    def train(self, detectors, flips, epochs=10, batch=256, lr=3e-3):
        """Adam on the cross-entropy loss."""
        x, y = detectors.astype(float), flips.ravel().astype(float)
        m = [np.zeros_like(w) for w in self.weights]
        v = [np.zeros_like(w) for w in self.weights]
        step = 0
        for _ in range(epochs):
            order = self.rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start : start + batch]
                xb = x[idx]
                h, out = self._forward(xb)
                delta = (out - y[idx]) / len(idx)
                dh = np.outer(delta, self.weights[2]) * (h > 0)
                grads = [xb.T @ dh, dh.sum(axis=0), h.T @ delta, np.array([delta.sum()])]
                step += 1
                for i, g in enumerate(grads):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g**2
                    scale = lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                    self.weights[i] -= scale * m[i] / (np.sqrt(v[i]) + 1e-8)

    def decode_batch(self, detectors):
        return (self._forward(detectors.astype(float))[1] > 0.5)[:, None]
