"""A small reader and writer for EDF, the European Data Format for biosignals.

An EDF file is a fixed-width ASCII header followed by data records. Each
record holds a fixed number of 16-bit samples per channel, one channel after
another. Samples are stored as integers and scaled to physical units (here
microvolts) with a straight line set by each channel's digital and physical
minimum and maximum. Specification: Kemp et al., 1992, and edfplus.info.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Field widths of the per-channel header entries, in order.
SIGNAL_FIELDS = [
    ("label", 16), ("transducer", 80), ("unit", 8), ("phys_min", 8), ("phys_max", 8),
    ("dig_min", 8), ("dig_max", 8), ("prefilter", 80), ("samples", 8), ("reserved", 32),
]


@dataclass
class Recording:
    labels: list
    fs: float
    data: np.ndarray  # shape (channels, samples), physical units
    units: list


def read_header(raw):
    n_records = int(raw[236:244])
    duration = float(raw[244:252])
    ns = int(raw[252:256])
    pos = 256
    fields = {}
    for name, width in SIGNAL_FIELDS:
        fields[name] = [raw[pos + i * width: pos + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
        pos += width * ns
    return {
        "header_bytes": int(raw[184:192]),
        "n_records": n_records,
        "duration": duration,
        "ns": ns,
        **fields,
    }


def read_edf(path, channels=None):
    """Read an EDF file. channels picks labels by name (first match wins)."""
    raw = Path(path).read_bytes()
    h = read_header(raw)
    samples = [int(s) for s in h["samples"]]
    if len(set(samples)) != 1:
        raise ValueError("channels with different sample rates are not supported")
    per_record = samples[0]
    fs = per_record / h["duration"]

    body = np.frombuffer(raw, dtype="<i2", offset=h["header_bytes"])
    n_records = h["n_records"] if h["n_records"] > 0 else len(body) // (per_record * h["ns"])
    body = body[: n_records * per_record * h["ns"]].reshape(n_records, h["ns"], per_record)

    labels = h["label"]
    wanted = list(range(h["ns"])) if channels is None else [labels.index(c) for c in channels]
    digital = body[:, wanted, :].transpose(1, 0, 2).reshape(len(wanted), -1).astype(np.float64)

    pmin = np.array([float(h["phys_min"][i]) for i in wanted])[:, None]
    pmax = np.array([float(h["phys_max"][i]) for i in wanted])[:, None]
    dmin = np.array([float(h["dig_min"][i]) for i in wanted])[:, None]
    dmax = np.array([float(h["dig_max"][i]) for i in wanted])[:, None]
    physical = (digital - dmin) * (pmax - pmin) / (dmax - dmin) + pmin
    return Recording([labels[i] for i in wanted], fs, physical, [h["unit"][i] for i in wanted])


def write_edf(path, data, fs, labels, phys_range=(-3200.0, 3200.0), unit="uV"):
    """Write a plain EDF file. Used by the tests to check the reader."""
    data = np.asarray(data, dtype=float)
    ns, n = data.shape
    per_record = int(fs)
    n_records = n // per_record
    pmin, pmax = phys_range
    dmin, dmax = -32768, 32767

    def field(value, width):
        return str(value)[:width].ljust(width).encode("latin-1")

    header = b"".join([
        field(0, 8), field("X X X X", 80), field("Startdate X X X X", 80),
        field("01.01.01", 8), field("00.00.00", 8), field(256 + 256 * ns, 8), field("", 44),
        field(n_records, 8), field(1, 8), field(ns, 4),
    ])
    columns = {
        "label": labels, "transducer": [""] * ns, "unit": [unit] * ns,
        "phys_min": [pmin] * ns, "phys_max": [pmax] * ns, "dig_min": [dmin] * ns, "dig_max": [dmax] * ns,
        "prefilter": [""] * ns, "samples": [per_record] * ns, "reserved": [""] * ns,
    }
    for name, width in SIGNAL_FIELDS:
        header += b"".join(field(v, width) for v in columns[name])

    digital = np.round((data[:, : n_records * per_record] - pmin) * (dmax - dmin) / (pmax - pmin) + dmin)
    digital = np.clip(digital, dmin, dmax).astype("<i2")
    body = digital.reshape(ns, n_records, per_record).transpose(1, 0, 2).tobytes()
    Path(path).write_bytes(header + body)
