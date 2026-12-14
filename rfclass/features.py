"""Hand-made features for the baseline: higher-order cumulants and envelope statistics.

These are the classic features used for modulation recognition before deep learning.
They are phase invariant (magnitudes only), so the random carrier phase does not matter.
"""
import numpy as np


def features(X: np.ndarray) -> np.ndarray:
    """X has shape (N, 2, L). Returns (N, 10) float32 features."""
    x = X[:, 0, :] + 1j * X[:, 1, :]
    x = x - x.mean(axis=1, keepdims=True)
    p = np.mean(np.abs(x) ** 2, axis=1, keepdims=True)
    x = x / np.sqrt(p)
    xc = np.conj(x)

    m20 = np.mean(x * x, axis=1)
    m21 = np.mean(x * xc, axis=1).real
    m40 = np.mean(x ** 4, axis=1)
    m41 = np.mean(x ** 3 * xc, axis=1)
    m42 = np.mean(x ** 2 * xc ** 2, axis=1).real
    m63 = np.mean(x ** 3 * xc ** 3, axis=1).real

    c40 = m40 - 3 * m20 ** 2
    c41 = m41 - 3 * m20 * m21
    c42 = m42 - np.abs(m20) ** 2 - 2 * m21 ** 2
    c63 = m63 - 9 * c42 * m21 - 6 * m21 ** 3

    a = np.abs(x)
    a_n = a / a.mean(axis=1, keepdims=True)
    inst_f = np.angle(x[:, 1:] * xc[:, :-1])
    spec = np.abs(np.fft.fft(x, axis=1)) ** 2
    spec = spec / spec.sum(axis=1, keepdims=True)
    spec_flat = np.exp(np.mean(np.log(spec + 1e-12), axis=1)) / np.mean(spec, axis=1)

    feats = [
        np.abs(m20), np.abs(c40), np.abs(c41), np.abs(c42), np.abs(c63),
        a_n.std(axis=1),
        np.mean((a_n - 1) ** 4, axis=1),
        inst_f.std(axis=1),
        np.abs(np.diff(inst_f, axis=1)).mean(axis=1),
        spec_flat,
    ]
    return np.stack(feats, axis=1).astype(np.float32)
