"""Synthetic I/Q signal generator.

Every example is a window of complex baseband samples from one modulation, with a
random phase, a small carrier frequency offset, a random timing offset and white
Gaussian noise at a chosen SNR. SNR here is signal power over noise power measured
across the whole sampled bandwidth. Each finished example is scaled to unit power.
"""
from __future__ import annotations

import numpy as np

CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "GFSK", "2FSK"]

SPS = 4            # samples per symbol
LENGTH = 256       # samples per example (64 symbols)
RRC_BETA = 0.35    # roll-off of the root raised cosine pulse
RRC_SPAN = 8       # pulse length in symbols
MAX_CFO = 0.01     # largest carrier offset, in cycles per sample


def rrc_taps(beta: float = RRC_BETA, sps: int = SPS, span: int = RRC_SPAN) -> np.ndarray:
    """Root raised cosine filter taps with unit energy."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif beta > 0 and abs(abs(ti) - 1 / (4 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) / (
                np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def constellation(name: str) -> np.ndarray:
    """Symbol alphabet for a linear modulation, scaled to unit average power."""
    if name.endswith("PSK") and name != "2FSK":
        m = {"BPSK": 2, "QPSK": 4, "8PSK": 8}[name]
        offset = np.pi / 4 if m == 4 else 0.0
        pts = np.exp(1j * (2 * np.pi * np.arange(m) / m + offset))
    elif name.endswith("QAM"):
        m = int(name[:-3])
        k = int(np.sqrt(m))
        levels = np.arange(-(k - 1), k, 2)
        pts = (levels[:, None] + 1j * levels[None, :]).ravel()
    elif name == "PAM4":
        pts = np.array([-3, -1, 1, 3], dtype=complex)
    else:
        raise ValueError(f"{name} is not a linear modulation")
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def _gaussian_taps(bt: float, sps: int, span: int = 4) -> np.ndarray:
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    g = np.sqrt(np.pi) / alpha * np.exp(-(np.pi * t / alpha) ** 2)
    return g / g.sum()


def _fsk(rng: np.random.Generator, n_sym: int, h: float, bt: float | None, sps: int) -> np.ndarray:
    bits = rng.integers(0, 2, n_sym) * 2 - 1
    freq = np.repeat(bits.astype(float), sps)
    if bt is not None:
        freq = np.convolve(freq, _gaussian_taps(bt, sps), mode="same")
    phase = np.pi * h * np.cumsum(freq) / sps
    return np.exp(1j * phase)


def clean_signal(name: str, rng: np.random.Generator, length: int = LENGTH, sps: int = SPS) -> np.ndarray:
    """A noise-free window of `length` samples with unit average power."""
    n_sym = length // sps + 2 * RRC_SPAN + 2
    if name == "GFSK":
        x = _fsk(rng, n_sym, h=0.5, bt=0.3, sps=sps)
    elif name == "2FSK":
        x = _fsk(rng, n_sym, h=1.0, bt=None, sps=sps)
    else:
        pts = constellation(name)
        syms = pts[rng.integers(0, len(pts), n_sym)]
        up = np.zeros(n_sym * sps, dtype=complex)
        up[::sps] = syms
        x = np.convolve(up, rrc_taps(sps=sps), mode="same")
    start = rng.integers(RRC_SPAN * sps, len(x) - length - RRC_SPAN * sps)
    x = x[start:start + length]
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def impair(x: np.ndarray, rng: np.random.Generator, max_cfo: float = MAX_CFO) -> np.ndarray:
    """Random carrier phase and frequency offset."""
    n = np.arange(len(x))
    cfo = rng.uniform(-max_cfo, max_cfo)
    phi = rng.uniform(0, 2 * np.pi)
    return x * np.exp(1j * (2 * np.pi * cfo * n + phi))


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex white Gaussian noise so that P_signal / P_noise = snr_db."""
    p_sig = np.mean(np.abs(x) ** 2)
    p_noise = p_sig / 10 ** (snr_db / 10)
    noise = np.sqrt(p_noise / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x + noise


def example(name: str, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """One training example as a float32 array of shape (2, LENGTH): rows are I and Q.

    The noisy window is scaled to unit power, the same way predict.py scales a real
    capture, so the model cannot use the absolute signal level as a clue."""
    x = add_awgn(impair(clean_signal(name, rng), rng), snr_db, rng)
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    return np.stack([x.real, x.imag]).astype(np.float32)


def make_dataset(n_per: int, snrs, seed: int):
    """Return X (N, 2, LENGTH), y (N,) class index, s (N,) SNR in dB."""
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for ci, name in enumerate(CLASSES):
        for snr in snrs:
            for _ in range(n_per):
                X.append(example(name, snr, rng))
                y.append(ci)
                s.append(snr)
    return np.stack(X), np.array(y, dtype=np.int64), np.array(s, dtype=np.float32)
