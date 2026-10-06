"""From window scores to alarms, and scoring alarms the way clinicians do.

A detector is judged on events, not windows: did it raise an alarm for each
seizure, how soon after onset, and how often did it raise one for nothing.
These rules are fixed in advance and are not tuned on the results.
"""

import numpy as np

SMOOTH_WINDOWS = 5  # average the last 5 window scores (5 s)
REFRACTORY_S = 60.0  # alarms closer than this count as one
PRE_ONSET_S = 10.0  # an alarm up to 10 s before the marked onset still counts
POST_SEIZURE_S = 60.0  # alarms in the minute after a seizure are neither hits nor false alarms


def smooth(scores, k=SMOOTH_WINDOWS):
    """Causal moving average: each value uses only itself and the k-1 before it."""
    scores = np.asarray(scores, dtype=float)
    csum = np.cumsum(np.insert(scores, 0, 0.0))
    out = np.empty_like(scores)
    for i in range(len(scores)):
        lo = max(0, i - k + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def alarms(scores, times, threshold, refractory=REFRACTORY_S):
    """Times at which the score first rises to the threshold, at least `refractory` s apart."""
    above = np.asarray(scores) >= threshold
    rising = np.flatnonzero(above & ~np.concatenate([[False], above[:-1]]))
    out = []
    for i in rising:
        t = times[i]
        if not out or t - out[-1] >= refractory:
            out.append(t)
    return np.array(out, dtype=float)


def score_record(alarm_times, seizures, duration, pre=PRE_ONSET_S, post=POST_SEIZURE_S):
    """Hits, latencies and false alarms for one recording.

    A seizure counts as detected if an alarm falls between `pre` seconds
    before its marked start and its marked end. Latency is the delay from the
    marked start to that first alarm (0 if the alarm came early). Any alarm
    outside every seizure's [start - pre, end + post] span is a false alarm.
    The time those spans cover is left out of the hours used for the
    false-alarm rate.
    """
    alarm_times = np.asarray(alarm_times, dtype=float)
    detected, latencies = [], []
    for start, end in seizures:
        hits = alarm_times[(alarm_times >= start - pre) & (alarm_times <= end)]
        detected.append(len(hits) > 0)
        latencies.append(max(0.0, hits.min() - start) if len(hits) else np.nan)

    near = np.zeros(len(alarm_times), dtype=bool)
    covered = 0.0
    for start, end in seizures:
        lo, hi = max(0.0, start - pre), min(duration, end + post)
        near |= (alarm_times >= lo) & (alarm_times <= hi)
        covered += hi - lo
    return {
        "detected": detected,
        "latencies": latencies,
        "false_alarms": int((~near).sum()),
        "interictal_hours": (duration - covered) / 3600,
    }


def summarise(results):
    """Pool per-recording scores into sensitivity, false alarms per 24 h and latencies."""
    detected = [d for r in results for d in r["detected"]]
    latencies = [l for r in results for l in r["latencies"] if not np.isnan(l)]
    fa = sum(r["false_alarms"] for r in results)
    hours = sum(r["interictal_hours"] for r in results)
    return {
        "seizures": len(detected),
        "detected": int(sum(detected)),
        "sensitivity": float(np.mean(detected)) if detected else float("nan"),
        "false_alarms": fa,
        "interictal_hours": hours,
        "fa_per_24h": 24 * fa / hours if hours else float("nan"),
        "median_latency_s": float(np.median(latencies)) if latencies else float("nan"),
        "latencies": latencies,
    }
