import numpy as np
import pytest
from scipy import signal

from seizure.edf import read_edf, write_edf
from seizure.features import (
    BANDS, band_power, hjorth, line_length, preprocess, welch_psd, window_features,
    window_labels, window_times, windows,
)

FS = 256


def test_edf_round_trip(tmp_path):
    t = np.arange(10 * FS) / FS
    data = np.vstack([100 * np.sin(2 * np.pi * 5 * t), 50 * np.cos(2 * np.pi * 11 * t), -20 + 0 * t])
    path = tmp_path / "test.edf"
    write_edf(path, data, FS, ["A-B", "C-D", "E-F"])
    rec = read_edf(path)
    assert rec.labels == ["A-B", "C-D", "E-F"]
    assert rec.fs == FS
    # 16-bit storage over +-3200 uV gives a step of about 0.1 uV.
    assert np.max(np.abs(rec.data - data)) < 0.1
    picked = read_edf(path, channels=["C-D"])
    assert picked.data.shape == (1, 10 * FS)
    assert np.allclose(picked.data[0], rec.data[1])


def test_welch_matches_scipy_and_parseval():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 10, size=(4, 2 * FS))
    freqs, mine = welch_psd(x, FS)
    f2, ref = signal.welch(x, fs=FS, window="hann", nperseg=FS, noverlap=FS // 2, detrend="constant")
    assert np.allclose(freqs, f2)
    assert np.allclose(mine, ref, rtol=1e-10)
    # Parseval: total power equals variance, for white noise on average.
    noise = rng.normal(0, 3, size=(200, 2 * FS))
    f, p = welch_psd(noise, FS)
    assert (p.sum(axis=-1) * (f[1] - f[0])).mean() == pytest.approx(9.0, rel=0.05)


def test_a_sine_puts_its_power_in_the_right_band():
    t = np.arange(2 * FS) / FS
    for name, (lo, hi) in BANDS.items():
        f0 = (lo + hi) / 2
        x = 40 * np.sin(2 * np.pi * f0 * t)
        freqs, psd = welch_psd(x[None, :], FS)
        share = band_power(freqs, psd, lo, hi) / band_power(freqs, psd, 0.5, 40)
        assert share[0] > 0.9, name
        # Power of a sine with amplitude A is A^2 / 2.
        assert band_power(freqs, psd, 0, FS / 2)[0] == pytest.approx(40**2 / 2, rel=0.05)


def test_hjorth_of_a_sine():
    t = np.arange(4 * FS) / FS
    f0 = 7.0
    mobility, complexity = hjorth(np.sin(2 * np.pi * f0 * t)[None, :])
    # Mobility of a sine is its angular frequency per sample: 2 sin(pi f / fs) for differences.
    assert mobility[0] == pytest.approx(2 * np.sin(np.pi * f0 / FS), rel=1e-3)
    assert complexity[0] == pytest.approx(1.0, abs=5e-3)  # the ends of a finite signal add a little


def test_line_length_of_a_ramp_and_a_sine():
    assert line_length(np.arange(100.0)[None, :])[0] == pytest.approx(1.0)
    t = np.arange(FS + 1) / FS  # one full cycle, both ends included
    # One full cycle of A sin travels 4A in total.
    assert line_length(np.sin(2 * np.pi * t)[None, :])[0] * FS == pytest.approx(4.0, rel=1e-6)


def amplitude(x, f0):
    """Amplitude of the f0 component, by projecting onto a sine and cosine."""
    t = np.arange(len(x)) / FS
    return 2 * np.hypot(np.mean(x * np.sin(2 * np.pi * f0 * t)), np.mean(x * np.cos(2 * np.pi * f0 * t)))


def test_the_filter_keeps_eeg_and_removes_drift_and_mains():
    # A causal filter delays each frequency a little, so compare how much of
    # each frequency gets through, not the samples themselves.
    t = np.arange(140 * FS) / FS
    x = np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 0.05 * t) + 2 * np.sin(2 * np.pi * 60 * t)
    out = preprocess(x[None, :], FS)[0, 40 * FS:]  # skip the filter's start-up; 100 s left
    assert amplitude(out, 10) == pytest.approx(1.0, abs=0.03)
    assert amplitude(out, 0.05) < 0.05 * 5
    assert amplitude(out, 60) < 0.01 * 2


def test_the_filter_is_causal():
    x = np.zeros(10 * FS)
    x[5 * FS] = 1.0  # an impulse at 5 s
    out = preprocess(x[None, :], FS)[0]
    assert np.all(out[: 5 * FS] == 0)


def test_windows_and_their_labels_line_up():
    x = np.arange(10 * FS, dtype=float)[None, :]
    w = windows(x, FS)
    assert w.shape == (9, 1, 2 * FS)
    assert w[3, 0, 0] == 3 * FS  # window 3 starts at 3 s
    labels = window_labels(9, [(4, 6)])
    # Centres at 1, 2, ..., 9 s: only the windows centred at 4 and 5 s are inside.
    assert labels.tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0]
    assert window_times(3).tolist() == [2.0, 3.0, 4.0]


def test_features_have_one_value_per_channel_and_measure():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(5, 18, 2 * FS))
    f = window_features(w, FS)
    assert f.shape == (5, 18 * 11)
    assert np.isfinite(f).all()
