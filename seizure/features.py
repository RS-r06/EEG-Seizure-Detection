"""From raw EEG to numbers a classifier can use.

The signal is cut into 2-second windows, one every second. For each window
and each of 18 channels the code measures:

- power in the classic EEG bands, from a Welch power spectrum;
- how the power is spread across frequencies (spectral entropy, edge frequency);
- line length, the average size of each step in the signal;
- Hjorth's mobility and complexity, which describe the signal's shape.

Seizures in these children show up as large, rhythmic activity, usually
between 3 and 30 Hz, so these are the measures the literature relies on
(Shoeb and Guttag, 2010; Esteller et al., 2001; Hjorth, 1970).

All filters are causal: each output depends only on the past, as it would
have to in a device running live at the bedside.
"""

import numpy as np
from scipy import signal

# The 18 channels of the standard "double banana" bipolar montage, present in
# every recording used here.
MONTAGE = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
WINDOW_S = 2.0
STEP_S = 1.0
SEGMENT_S = 1.0  # Welch segment length inside each window
PER_CHANNEL = ["log_power", *[f"rel_{b}" for b in BANDS], "log_line_length",
               "mobility", "complexity", "spectral_entropy", "edge_90"]


def preprocess(x, fs, mains=60.0):
    """Causal band-pass 0.5 to 40 Hz and a notch at the mains frequency (60 Hz in the US)."""
    band = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    b, a = signal.iirnotch(mains, Q=30.0, fs=fs)
    notch = signal.tf2sos(b, a)
    return signal.sosfilt(np.vstack([band, notch]), x, axis=-1)


def windows(x, fs, window_s=WINDOW_S, step_s=STEP_S):
    """View of x as overlapping windows, shape (n_windows, channels, samples)."""
    n, step = int(window_s * fs), int(step_s * fs)
    view = np.lib.stride_tricks.sliding_window_view(x, n, axis=-1)[:, ::step, :]
    return np.ascontiguousarray(view.transpose(1, 0, 2))


def welch_psd(w, fs, segment_s=SEGMENT_S):
    """One-sided power spectral density by Welch's method, along the last axis.

    Split into half-overlapping segments, taper each with a Hann window,
    average the squared Fourier magnitudes. Scaled so that the integral of the
    PSD over frequency equals the variance of the (tapered) signal, which is
    Parseval's theorem. Units: signal units squared per Hz.
    """
    nseg = int(segment_s * fs)
    step = nseg // 2
    taper = np.hanning(nseg + 1)[:-1]  # periodic Hann, as scipy uses
    segs = np.lib.stride_tricks.sliding_window_view(w, nseg, axis=-1)[..., ::step, :]
    segs = segs - segs.mean(axis=-1, keepdims=True)
    spectrum = np.abs(np.fft.rfft(segs * taper, axis=-1)) ** 2
    psd = spectrum.mean(axis=-2) / (fs * np.sum(taper**2))
    psd[..., 1:-1] *= 2  # fold negative frequencies in, except DC and Nyquist
    freqs = np.fft.rfftfreq(nseg, 1 / fs)
    return freqs, psd


def band_power(freqs, psd, lo, hi):
    df = freqs[1] - freqs[0]
    mask = (freqs >= lo) & (freqs < hi)
    return psd[..., mask].sum(axis=-1) * df


def hjorth(w):
    """Hjorth mobility and complexity along the last axis.

    mobility   = sqrt(var(x') / var(x)), a mean frequency
    complexity = mobility(x') / mobility(x), 1 for a pure sine
    """
    d1 = np.diff(w, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = w.var(axis=-1), d1.var(axis=-1), d2.var(axis=-1)
    mobility = np.sqrt(v1 / v0)
    complexity = np.sqrt(v2 / v1) / mobility
    return mobility, complexity


def line_length(w):
    """Mean absolute step between samples (Esteller et al., 2001)."""
    return np.abs(np.diff(w, axis=-1)).mean(axis=-1)


def window_features(w, fs):
    """Features for windows of shape (n, channels, samples). Returns (n, channels * 11)."""
    w = w - w.mean(axis=-1, keepdims=True)
    freqs, psd = welch_psd(w, fs)
    total = band_power(freqs, psd, 0.5, 40.0)
    rel = [band_power(freqs, psd, lo, hi) / total for lo, hi in BANDS.values()]

    keep = (freqs >= 0.5) & (freqs < 40.0)
    p = psd[..., keep] / psd[..., keep].sum(axis=-1, keepdims=True)
    entropy = -(p * np.log(p + 1e-20)).sum(axis=-1) / np.log(keep.sum())  # 0 to 1
    edge = freqs[keep][np.argmax(np.cumsum(p, axis=-1) >= 0.9, axis=-1)]

    mobility, complexity = hjorth(w)
    stack = [np.log10(total), *rel, np.log10(line_length(w)), mobility, complexity, entropy, edge]
    return np.stack(stack, axis=-1).reshape(w.shape[0], -1).astype(np.float32)


def feature_names():
    return [f"{ch}:{f}" for ch in MONTAGE for f in PER_CHANNEL]


def window_labels(n_windows, seizures, window_s=WINDOW_S, step_s=STEP_S):
    """1 where the window's centre falls inside a marked seizure, else 0."""
    centres = np.arange(n_windows) * step_s + window_s / 2
    label = np.zeros(n_windows, dtype=np.int8)
    for start, end in seizures:
        label[(centres >= start) & (centres < end)] = 1
    return label


def window_times(n_windows, window_s=WINDOW_S, step_s=STEP_S):
    """Time, in seconds from the start of the recording, at which each window ends.

    A live detector can only score a window once all of it has arrived.
    """
    return np.arange(n_windows) * step_s + window_s
