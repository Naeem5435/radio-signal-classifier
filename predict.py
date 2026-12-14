"""Classify a signal with the trained model in results/model.pt.

    python predict.py --demo 16QAM --snr 10     # make a fresh example of one class and classify it
    python predict.py --file my_capture.npy     # your own samples

The .npy file can hold 256 complex samples, or a float array of shape (2, 256) with I and Q as rows.
Longer captures are cut into 256-sample windows and the votes are combined.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rfclass import signals as S
from rfclass.model import IQNet

ROOT = Path(__file__).parent


def load_model(path: Path = ROOT / "results" / "model.pt") -> IQNet:
    model = IQNet(len(S.CLASSES))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def to_windows(x: np.ndarray) -> np.ndarray:
    """Return float32 windows of shape (n, 2, LENGTH), each scaled to unit power."""
    if np.iscomplexobj(x):
        x = np.asarray(x).ravel()
    else:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] != 2:
            raise ValueError("a real array must have shape (2, N) with I and Q as rows")
        x = x[0] + 1j * x[1]
    n = len(x) // S.LENGTH
    if n == 0:
        raise ValueError(f"need at least {S.LENGTH} samples, got {len(x)}")
    w = x[:n * S.LENGTH].reshape(n, S.LENGTH)
    w = w / np.sqrt(np.mean(np.abs(w) ** 2, axis=1, keepdims=True))
    return np.stack([w.real, w.imag], axis=1).astype(np.float32)


@torch.no_grad()
def classify(model: IQNet, x: np.ndarray) -> np.ndarray:
    """Average class probabilities over all windows."""
    probs = torch.softmax(model(torch.from_numpy(to_windows(x))), dim=1)
    return probs.mean(0).numpy()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", choices=S.CLASSES, help="generate an example of this class")
    g.add_argument("--file", type=Path, help=".npy file with your own samples")
    ap.add_argument("--snr", type=float, default=10.0, help="SNR in dB for --demo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.demo:
        x = S.example(args.demo, args.snr, np.random.default_rng(args.seed))
        print(f"Generated one {args.demo} example at {args.snr:g} dB SNR.")
    else:
        x = np.load(args.file)
        print(f"Loaded {args.file} with shape {x.shape}.")

    p = classify(load_model(), x)
    for i in np.argsort(-p)[:3]:
        print(f"  {S.CLASSES[i]:6s} {100 * p[i]:5.1f}%")
    print(f"Prediction: {S.CLASSES[int(np.argmax(p))]}")


if __name__ == "__main__":
    main()
