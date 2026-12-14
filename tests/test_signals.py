import numpy as np
import pytest

from rfclass import signals as S


def test_rrc_has_unit_energy_and_no_isi():
    h = S.rrc_taps()
    assert np.isclose(np.sum(h ** 2), 1.0)
    # Two RRC filters in cascade make a raised cosine: zero at every other symbol instant.
    # Cutting the pulse to 8 symbols leaves a small residue, well under 1% of the peak.
    rc = np.convolve(h, h)
    mid = len(rc) // 2
    others = [rc[mid + k * S.SPS] for k in range(-3, 4) if k != 0]
    assert np.allclose(others, 0, atol=5e-3)
    assert rc[mid] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("name", ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4"])
def test_constellations_have_unit_power_and_right_size(name):
    pts = S.constellation(name)
    assert len(pts) == {"BPSK": 2, "QPSK": 4, "8PSK": 8, "16QAM": 16, "64QAM": 64, "PAM4": 4}[name]
    assert np.mean(np.abs(pts) ** 2) == pytest.approx(1.0)


@pytest.mark.parametrize("name", S.CLASSES)
def test_clean_signal_shape_and_power(name):
    x = S.clean_signal(name, np.random.default_rng(0))
    assert x.shape == (S.LENGTH,)
    assert np.mean(np.abs(x) ** 2) == pytest.approx(1.0)


def test_fsk_has_constant_envelope():
    for name in ("GFSK", "2FSK"):
        x = S.clean_signal(name, np.random.default_rng(1))
        assert np.allclose(np.abs(x), 1.0)


@pytest.mark.parametrize("snr", [-10, 0, 10, 20])
def test_awgn_hits_requested_snr(snr):
    rng = np.random.default_rng(2)
    measured = []
    for _ in range(200):
        x = S.clean_signal("QPSK", rng)
        y = S.add_awgn(x, snr, rng)
        noise = y - x
        measured.append(10 * np.log10(np.mean(np.abs(x) ** 2) / np.mean(np.abs(noise) ** 2)))
    assert np.mean(measured) == pytest.approx(snr, abs=0.3)


def test_dataset_layout():
    X, y, s = S.make_dataset(n_per=2, snrs=[0, 10], seed=0)
    assert X.shape == (len(S.CLASSES) * 2 * 2, 2, S.LENGTH)
    assert X.dtype == np.float32
    assert set(y.tolist()) == set(range(len(S.CLASSES)))
    assert set(s.tolist()) == {0.0, 10.0}


def test_same_seed_same_data():
    a = S.make_dataset(1, [5], seed=7)[0]
    b = S.make_dataset(1, [5], seed=7)[0]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("snr", [-10, 0, 20])
def test_examples_have_unit_power_at_any_snr(snr):
    x = S.example("16QAM", snr, np.random.default_rng(4))
    assert np.mean(x[0] ** 2 + x[1] ** 2) == pytest.approx(1.0, abs=1e-5)
