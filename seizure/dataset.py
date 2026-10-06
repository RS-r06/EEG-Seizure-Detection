"""Features for every recording, computed once and cached."""

from pathlib import Path

import numpy as np

from .edf import read_edf, read_header
from .features import MONTAGE, preprocess, window_features, window_labels, window_times, windows
from .records import RAW, load_index

CACHE = Path("data") / "features"
CHUNK = 600  # windows per batch, to keep memory use modest


def resolve_channels(labels):
    """Map the montage onto a file's labels. A few CHB-MIT files repeat a
    channel and tag the copies -0 and -1; the first copy is used."""
    picked = []
    for name in MONTAGE:
        if name in labels:
            picked.append(name)
        elif f"{name}-0" in labels:
            picked.append(f"{name}-0")
        else:
            raise KeyError(f"channel {name} missing")
    return picked


def edf_channels(path):
    with open(path, "rb") as f:
        head = f.read(256)
        ns = int(head[252:256])
        head += f.read(256 * ns)
    return read_header(head)["label"]


def record_features(patient, record):
    """X (windows x features), y (0/1 per window), window end times and duration."""
    cache = CACHE / f"{record['file'][:-4]}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["y"], z["t"], float(z["duration"])

    path = RAW / patient / record["file"]
    rec = read_edf(path, channels=resolve_channels(edf_channels(path)))
    x = preprocess(rec.data, rec.fs)
    w = windows(x, rec.fs)
    X = np.vstack([window_features(w[i:i + CHUNK], rec.fs) for i in range(0, len(w), CHUNK)])
    y = window_labels(len(w), record["seizures"])
    t = window_times(len(w))
    duration = rec.data.shape[1] / rec.fs
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, t=t, duration=duration)
    return X, y, t, duration


def load_patient(patient):
    """All recordings of one patient, as a list of dicts."""
    out = []
    for record in load_index()[patient]:
        X, y, t, duration = record_features(patient, record)
        out.append({"file": record["file"], "seizures": record["seizures"],
                    "X": X, "y": y, "t": t, "duration": duration})
    return out
