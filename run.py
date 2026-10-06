"""Run the whole study: download, features, detectors, statistics, charts.

    python run.py

The first run downloads about 2.6 GB of EEG from PhysioNet and computes
features (cached in data/). Later runs reuse both.
"""

import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from seizure.dataset import edf_channels, load_patient, resolve_channels
from seizure.detect import DETECTORS, FA_BUDGET_PER_24H, evaluate_patient
from seizure.edf import read_edf
from seizure.events import PRE_ONSET_S, alarms, score_record, summarise
from seizure.features import MONTAGE, preprocess, welch_psd, windows
from seizure.records import PATIENTS, RAW, download
from seizure.stats import (
    bootstrap_median, clopper_pearson, cluster_bootstrap_auc, mcnemar_exact,
    poisson_rate_interval, poisson_rates_test, surrogate_test,
)

OUT = Path("results")
VIEWER = Path("docs") / "data"
NAMES = {"line_length": "Line-length rule", "logistic": "Logistic regression", "boosted_trees": "Boosted trees"}
COLORS = {"line_length": "#8a8f98", "logistic": "#3b7dd8", "boosted_trees": "#d9480f"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print(f"  saved {OUT / name}")


def describe(records):
    s = summarise(records)
    lo, hi = clopper_pearson(s["detected"], s["seizures"])
    flo, fhi = poisson_rate_interval(s["false_alarms"], s["interictal_hours"])
    med, (mlo, mhi) = bootstrap_median(s["latencies"]) if s["latencies"] else (np.nan, (np.nan, np.nan))
    return {
        "seizures": s["seizures"], "detected": s["detected"],
        "sensitivity": s["sensitivity"], "sensitivity_ci": [lo, hi],
        "false_alarms": s["false_alarms"], "interictal_hours": s["interictal_hours"],
        "fa_per_24h": s["fa_per_24h"], "fa_per_24h_ci": [flo, fhi],
        "median_latency_s": med, "median_latency_ci": [mlo, mhi],
        "latencies": s["latencies"],
    }


def holm(pvalues):
    """Holm's step-down correction for several tests at once."""
    order = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def compare(results, a, b):
    """Paired comparison of two detectors on the same seizures and hours."""
    det_a = [d for p in PATIENTS for r in results[a][p] for d in r["detected"]]
    det_b = [d for p in PATIENTS for r in results[b][p] for d in r["detected"]]
    a_only = sum(x and not y for x, y in zip(det_a, det_b))
    b_only = sum(y and not x for x, y in zip(det_a, det_b))
    fa_a = sum(r["false_alarms"] for p in PATIENTS for r in results[a][p])
    fa_b = sum(r["false_alarms"] for p in PATIENTS for r in results[b][p])
    return {"caught_only_by_first": a_only, "caught_only_by_second": b_only,
            "sensitivity_p": mcnemar_exact(a_only, b_only),
            "false_alarms": [fa_a, fa_b], "false_alarm_p": poisson_rates_test(fa_a, fa_b)}


def sweep(records, thresholds):
    points = []
    for thr in thresholds:
        res = [score_record(alarms(r["scores"], r["t"], thr), r["seizures"], r["duration"]) for r in records]
        s = summarise(res)
        points.append((s["fa_per_24h"], s["sensitivity"]))
    return np.array(points)


def example_seizure():
    """The first seizure of patient chb01, for the pictures."""
    return "chb01", "chb01_03.edf", 2996, 3036


def load_raw(patient, file):
    path = RAW / patient / file
    rec = read_edf(path, channels=resolve_channels(edf_channels(path)))
    return preprocess(rec.data, rec.fs), rec.fs


def chart_eeg(results):
    patient, file, start, end = example_seizure()
    x, fs = load_raw(patient, file)
    lo, hi = start - 30, start + 60
    seg = x[:, int(lo * fs): int(hi * fs)]
    t = np.arange(seg.shape[1]) / fs + lo - start
    rec = next(r for r in results["boosted_trees"][patient] if r["file"] == file)

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [5, 1]})
    spacing = 200
    for i, name in enumerate(MONTAGE):
        ax.plot(t, seg[i] - i * spacing, color="#1f2a36", lw=0.5)
        ax.text(t[0] - 1, -i * spacing, name, ha="right", va="center", fontsize=7)
    ax.axvspan(0, end - start, color="#ffd8a8", alpha=0.6, label="Seizure marked by the doctors")
    for a in rec["alarms"]:
        if lo <= a <= hi:
            ax.axvline(a - start, color="#d9480f", lw=1.5, label=f"Alarm, {a - start:.0f} s after onset")
    ax.set_yticks([])
    ax.set_title(f"Patient {patient}, recording {file}: 18 EEG channels, 200 uV between traces")
    ax.legend(loc="upper right", fontsize=8)
    mask = (rec["t"] >= lo) & (rec["t"] <= hi)
    bx.plot(rec["t"][mask] - start, rec["scores"][mask], color="#d9480f")
    bx.axhline(rec["threshold"], color="black", ls="--", lw=1, label="Alarm threshold")
    bx.set_ylabel("Score")
    bx.set_xlabel("Seconds from marked seizure onset")
    bx.legend(loc="upper left", fontsize=8)
    save(fig, "eeg_onset.png")

    # Spectrogram of one channel, from the same Welch estimate the features use.
    ch = MONTAGE.index("F7-T7")
    w = windows(x[ch:ch + 1, int((start - 120) * fs): int((start + 120) * fs)], fs)
    freqs, psd = welch_psd(w, fs)
    keep = freqs <= 40
    fig, ax = plt.subplots(figsize=(10, 4))
    times = np.arange(w.shape[0]) + 1 - 120
    ax.pcolormesh(times, freqs[keep], np.log10(psd[:, 0, keep].T + 1e-6), shading="auto", cmap="magma")
    ax.axvline(0, color="white", ls="--", lw=1)
    ax.axvline(end - start, color="white", ls="--", lw=1)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Seconds from marked seizure onset")
    ax.set_title("Channel F7-T7: power by frequency over time (log scale). The seizure is a strong rhythm below about 8 Hz.")
    save(fig, "spectrogram.png")


def chart_curves(results, summary):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in DETECTORS:
        records = [r for p in PATIENTS for r in results[name][p]]
        pooled = np.concatenate([r["scores"] for r in records])
        thresholds = np.unique(np.quantile(pooled, np.linspace(0.95, 1.0, 400)))
        pts = sweep(records, thresholds)
        # Best share caught at or below each false-alarm rate (the upper envelope).
        pts = pts[np.argsort(pts[:, 0], kind="stable")]
        best = np.maximum.accumulate(pts[:, 1])
        keep = pts[:, 0] <= 20
        ax.step(np.append(pts[keep, 0], 20), np.append(best[keep], best[keep][-1]),
                where="post", color=COLORS[name], label=NAMES[name])
        s = summary[name]["pooled"]
        ax.plot(s["fa_per_24h"], s["sensitivity"], "o", color=COLORS[name], ms=8, mec="black")
    ax.set_xlim(-0.3, 20)
    ax.set_xlabel("False alarms per 24 hours")
    ax.set_ylabel("Share of seizures detected")
    ax.set_title("Lines: the best each detector could do at each false-alarm rate, choosing the threshold\n"
                 "after seeing the test data. Dots: what it did with the threshold it chose beforehand.", fontsize=10)
    ax.axvline(FA_BUDGET_PER_24H, color="black", ls=":", lw=1)
    ax.legend(loc="lower right")
    save(fig, "tradeoff.png")


def chart_patients(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    rows = PATIENTS + ["All"]
    y = np.arange(len(rows))[::-1]
    for k, name in enumerate(DETECTORS):
        off = (k - 1) * 0.22
        for j, p in enumerate(rows):
            s = summary[name]["pooled"] if p == "All" else summary[name]["patients"][p]
            axes[0].errorbar(s["sensitivity"], y[j] + off, xerr=[[s["sensitivity"] - s["sensitivity_ci"][0]],
                             [s["sensitivity_ci"][1] - s["sensitivity"]]], fmt="o", color=COLORS[name],
                             label=NAMES[name] if j == 0 else None, capsize=2, ms=4)
            axes[1].errorbar(s["fa_per_24h"], y[j] + off, xerr=[[s["fa_per_24h"] - s["fa_per_24h_ci"][0]],
                             [s["fa_per_24h_ci"][1] - s["fa_per_24h"]]], fmt="o", color=COLORS[name], capsize=2, ms=4)
    axes[0].set_yticks(y, rows)
    axes[0].set_xlabel("Share of seizures detected, 95% exact interval")
    axes[1].set_xlabel("False alarms per 24 h, 95% exact interval")
    axes[1].axvline(FA_BUDGET_PER_24H, color="black", ls=":", lw=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=8)
    fig.suptitle("Results by patient, held-out recordings only", x=0.3)
    save(fig, "patients.png")


def chart_latency(summary):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for k, name in enumerate(DETECTORS):
        lat = summary[name]["pooled"]["latencies"]
        jitter = np.random.default_rng(k).uniform(-0.15, 0.15, len(lat))
        ax.plot(lat, k + jitter, "o", color=COLORS[name], alpha=0.7)
        ax.plot(np.median(lat), k, "|", color="black", ms=22, mew=2)
    ax.set_yticks(range(len(DETECTORS)), [NAMES[n] for n in DETECTORS])
    ax.set_xlabel("Seconds from marked onset to alarm (bar: median)")
    ax.set_title("How quickly each detected seizure raised an alarm")
    save(fig, "latency.png")


def export_viewer(results):
    """EEG excerpts and detector output for the web page in docs/."""
    VIEWER.mkdir(parents=True, exist_ok=True)
    index = []
    for patient in PATIENTS:
        rec = next(r for r in results["boosted_trees"][patient] if r["seizures"])
        start, end = rec["seizures"][0]
        x, fs = load_raw(patient, rec["file"])
        lo, hi = max(0, start - 60), min(rec["duration"], end + 60)
        seg = x[:, int(lo * fs): int(hi * fs): 2]  # 128 samples a second; the filter already removed >40 Hz
        scale = float(np.abs(seg).max() / 32000)
        (VIEWER / f"{patient}.bin").write_bytes(np.round(seg / scale).astype("<i2").tobytes())
        mask = (rec["t"] >= lo) & (rec["t"] <= hi)
        index.append({
            "patient": patient, "file": rec["file"], "fs": fs / 2, "channels": MONTAGE,
            "scale_uv": scale, "samples": int(seg.shape[1]), "offset_s": lo,
            "seizure": [start, end], "threshold": rec["threshold"],
            "alarms": [a for a in rec["alarms"] if lo <= a <= hi],
            "score_t": rec["t"][mask].tolist(), "score": np.round(rec["scores"][mask], 4).tolist(),
        })
    (VIEWER / "index.json").write_text(json.dumps(index))
    print(f"  saved {len(index)} excerpts to {VIEWER}")


def main():
    start = time.time()
    OUT.mkdir(exist_ok=True)

    print("Data")
    download()
    data = {p: load_patient(p) for p in PATIENTS}
    hours = sum(r["duration"] for recs in data.values() for r in recs) / 3600
    print(f"  {sum(len(v) for v in data.values())} recordings, {hours:.1f} hours")

    cache = Path("data") / "detector_outputs.pkl"
    if "--reuse" in sys.argv and cache.exists():
        print("Detectors: reusing saved outputs (run without --reuse to retrain)")
        results = pickle.loads(cache.read_bytes())
    else:
        print("Detectors, leave one recording out")
        results = {}
        for name in DETECTORS:
            results[name] = {}
            for p in PATIENTS:
                results[name][p] = evaluate_patient(data[p], name)
            print(f"  {NAMES[name]} done ({time.time() - start:.0f} s)")
        cache.write_bytes(pickle.dumps(results))

    print("Statistics")
    summary = {}
    for name in DETECTORS:
        pooled = [r for p in PATIENTS for r in results[name][p]]
        groups = np.concatenate([np.full(len(r["y"]), i) for i, r in enumerate(pooled)])
        auc, auc_ci = cluster_bootstrap_auc(groups, np.concatenate([r["y"] for r in pooled]),
                                            np.concatenate([r["scores"] for r in pooled]))
        summary[name] = {
            "pooled": describe(pooled),
            "patients": {p: describe(results[name][p]) for p in PATIENTS},
            "window_auc": auc, "window_auc_ci": auc_ci,
            "surrogate": surrogate_test([{"alarms": np.array(r["alarms"]), "seizures": r["seizures"],
                                          "duration": r["duration"]} for r in pooled]),
        }
        s = summary[name]["pooled"]
        print(f"  {NAMES[name]:<20} caught {s['detected']}/{s['seizures']} "
              f"({100 * s['sensitivity']:.0f}%, CI {100 * s['sensitivity_ci'][0]:.0f}-{100 * s['sensitivity_ci'][1]:.0f}%), "
              f"{s['false_alarms']} false alarms in {s['interictal_hours']:.1f} h = {s['fa_per_24h']:.2f}/24h "
              f"(CI {s['fa_per_24h_ci'][0]:.2f}-{s['fa_per_24h_ci'][1]:.2f}), median latency {s['median_latency_s']:.1f} s, "
              f"AUC {auc:.3f}, chance sensitivity {summary[name]['surrogate']['chance_mean']:.3f} "
              f"p={summary[name]['surrogate']['p_value']:.4f}")

    comparisons = {
        "boosted_trees_vs_logistic": compare(results, "boosted_trees", "logistic"),
        "boosted_trees_vs_line_length": compare(results, "boosted_trees", "line_length"),
    }
    raw_p = {f"{k}:{m}": v[f"{m}_p"] for k, v in comparisons.items() for m in ("sensitivity", "false_alarm")}
    adjusted = holm(raw_p)
    for key, value in comparisons.items():
        for m in ("sensitivity", "false_alarm"):
            value[f"{m}_p_holm"] = adjusted[f"{key}:{m}"]
        print(f"  {key}: {value}")

    print("Charts")
    chart_eeg(results)
    chart_curves(results, summary)
    chart_patients(summary)
    chart_latency(summary)
    export_viewer(results)

    per_record = {name: {p: [{k: r[k] for k in ("file", "seizures", "threshold", "alarms", "detected",
                                                "latencies", "false_alarms", "interictal_hours")}
                             for r in results[name][p]] for p in PATIENTS} for name in DETECTORS}
    (OUT / "metrics.json").write_text(json.dumps({
        "hours": hours, "fa_budget_per_24h": FA_BUDGET_PER_24H, "pre_onset_tolerance_s": PRE_ONSET_S,
        "summary": summary, "comparisons": comparisons, "per_record": per_record,
    }, indent=1, default=float))
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
