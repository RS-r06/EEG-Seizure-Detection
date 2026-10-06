"""Three detectors and an evaluation that never lets them see the test data.

Each patient gets their own detector, as in Shoeb and Guttag (2010):
seizures look very different from child to child, but quite alike within
one child.

Evaluation is leave-one-recording-out. For each recording of a patient, the
detector is trained on all their other recordings and then run on the one
left out, so every test hour is unseen. The alarm threshold is also chosen
without the test recording: the training recordings are split again three
ways, each third is scored by a model trained on the other two, and the
threshold is the one that catches the most seizures in those scores while
keeping false alarms within the budget.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .events import alarms, score_record, smooth, summarise
from .features import PER_CHANNEL

FA_BUDGET_PER_24H = 1.0
LINE_LENGTH = PER_CHANNEL.index("log_line_length")
N_FEATURES = len(PER_CHANNEL)


class LineLengthRule:
    """A classic baseline with no learning beyond a scale: the largest
    line-length z-score across channels, against the patient's normal EEG."""

    def fit(self, X, y):
        ll = X[:, LINE_LENGTH::N_FEATURES][y == 0]
        self.mean, self.sd = ll.mean(axis=0), ll.std(axis=0) + 1e-9
        return self

    def score(self, X):
        return ((X[:, LINE_LENGTH::N_FEATURES] - self.mean) / self.sd).max(axis=1)


class Learned:
    def __init__(self, kind):
        if kind == "logistic":
            self.model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=3000))
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=40,
                l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=0)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


DETECTORS = {
    "line_length": lambda: LineLengthRule(),
    "logistic": lambda: Learned("logistic"),
    "boosted_trees": lambda: Learned("trees"),
}


def stack(records):
    return np.vstack([r["X"] for r in records]), np.concatenate([r["y"] for r in records])


def run_detector(scores, record, threshold):
    smoothed = smooth(scores)
    times = alarms(smoothed, record["t"], threshold)
    return smoothed, times


def choose_threshold(scored, budget=FA_BUDGET_PER_24H):
    """Most seizures caught with false alarms at or under the budget.

    scored: list of (smoothed scores, record) from models that did not train
    on that record. Ties go to fewer false alarms, then to the lower
    threshold, which alarms sooner.
    """
    pooled = np.concatenate([s for s, _ in scored])
    candidates = np.unique(np.quantile(pooled, np.linspace(0.90, 1.0, 300)))
    best = None
    for thr in candidates:
        results = [score_record(alarms(s, r["t"], thr), r["seizures"], r["duration"]) for s, r in scored]
        summary = summarise(results)
        if summary["fa_per_24h"] > budget:
            continue
        key = (summary["detected"], -summary["false_alarms"], -thr)
        if best is None or key > best[0]:
            best = (key, thr)
    return float(best[1]) if best else float(candidates[-1])


def evaluate_patient(records, name):
    """Leave-one-recording-out results for one detector on one patient."""
    out = []
    for i, test in enumerate(records):
        train = records[:i] + records[i + 1:]

        # Inner, out-of-fold scores on the training recordings only.
        inner = []
        groups = np.arange(len(train))
        for fit_idx, val_idx in GroupKFold(n_splits=3).split(groups, groups=groups):
            fit_recs = [train[j] for j in fit_idx]
            X, y = stack(fit_recs)
            if y.max() == 0:
                continue
            model = DETECTORS[name]().fit(X, y)
            inner += [(smooth(model.score(train[j]["X"])), train[j]) for j in val_idx]
        threshold = choose_threshold(inner)

        X, y = stack(train)
        model = DETECTORS[name]().fit(X, y)
        raw = model.score(test["X"])
        smoothed, alarm_times = run_detector(raw, test, threshold)
        result = score_record(alarm_times, test["seizures"], test["duration"])
        out.append({
            "file": test["file"], "seizures": test["seizures"], "duration": test["duration"],
            "threshold": threshold, "alarms": alarm_times.tolist(), **result,
            "scores": smoothed, "y": test["y"], "t": test["t"],
        })
    return out
