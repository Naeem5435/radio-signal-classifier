from pathlib import Path

import numpy as np
import pytest
import torch

from rfclass import signals as S
from rfclass.model import IQNet, n_params
import predict

MODEL = Path(__file__).parents[1] / "results" / "model.pt"


def test_model_output_shape_and_size():
    model = IQNet(len(S.CLASSES)).eval()
    out = model(torch.zeros(4, 2, S.LENGTH))
    assert out.shape == (4, len(S.CLASSES))
    assert n_params(model) == 106_760


def test_windows_from_complex_and_real_input():
    x = np.exp(1j * np.arange(600))
    w = predict.to_windows(x)
    assert w.shape == (2, 2, S.LENGTH) and w.dtype == np.float32
    assert np.allclose(np.mean(w[:, 0] ** 2 + w[:, 1] ** 2, axis=1), 1.0, atol=1e-5)
    assert predict.to_windows(np.stack([x.real, x.imag])).shape == (2, 2, S.LENGTH)
    with pytest.raises(ValueError):
        predict.to_windows(np.ones(10, dtype=complex))


@pytest.mark.skipif(not MODEL.exists(), reason="trained model not present")
def test_trained_model_recognises_clean_easy_classes():
    model = predict.load_model(MODEL)
    rng = np.random.default_rng(5)
    for name in ("BPSK", "PAM4", "GFSK", "2FSK"):
        p = predict.classify(model, S.example(name, 20, rng))
        assert S.CLASSES[int(np.argmax(p))] == name


@pytest.mark.skipif(not MODEL.exists(), reason="trained model not present")
def test_prediction_does_not_depend_on_signal_level():
    # A real capture can be any amplitude. predict.py rescales it, so the answer must not change.
    model = predict.load_model(MODEL)
    rng = np.random.default_rng(6)
    for name in ("QPSK", "GFSK", "PAM4"):
        x = S.example(name, 15, rng)
        iq = x[0] + 1j * x[1]
        assert np.allclose(predict.classify(model, iq), predict.classify(model, 37.5 * iq), atol=1e-5)
        assert S.CLASSES[int(np.argmax(predict.classify(model, 0.01 * iq)))] == name
