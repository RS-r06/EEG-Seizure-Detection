import numpy as np

from seizure.detect import LINE_LENGTH, N_FEATURES, choose_threshold, evaluate_patient
from seizure.events import smooth
from seizure.features import window_labels, window_times

N_CH = 18


def fake_record(name, seizures, seconds=1800, seed=0):
    """Features where seizure windows have raised line length on a few channels."""
    rng = np.random.default_rng(seed)
    n = seconds - 1
    X = rng.normal(0, 1, size=(n, N_CH * N_FEATURES)).astype(np.float32)
    y = window_labels(n, seizures)
    cols = [c * N_FEATURES + LINE_LENGTH for c in range(4)]
    X[np.ix_(y == 1, cols)] += 4.0
    return {"file": name, "seizures": seizures, "X": X, "y": y, "t": window_times(n), "duration": float(seconds)}


def patient():
    return [
        fake_record("a.edf", [(600, 660)], seed=1),
        fake_record("b.edf", [(900, 950)], seed=2),
        fake_record("c.edf", [], seed=3),
        fake_record("d.edf", [(300, 370)], seed=4),
        fake_record("e.edf", [(1200, 1250)], seed=5),
        fake_record("f.edf", [], seed=6),
    ]


def test_every_detector_finds_a_planted_pattern_on_unseen_recordings():
    records = patient()
    for name in ["line_length", "logistic", "boosted_trees"]:
        out = evaluate_patient(records, name)
        assert [r["file"] for r in out] == [r["file"] for r in records]
        detected = [d for r in out for d in r["detected"]]
        assert sum(detected) >= 3, name
        assert sum(r["false_alarms"] for r in out) <= 3, name


def test_threshold_respects_the_false_alarm_budget():
    records = patient()
    scored = [(smooth(r["X"][:, LINE_LENGTH]), r) for r in records]
    thr = choose_threshold(scored, budget=1.0)
    from seizure.events import alarms, score_record, summarise
    s = summarise([score_record(alarms(sc, r["t"], thr), r["seizures"], r["duration"]) for sc, r in scored])
    assert s["fa_per_24h"] <= 1.0


class Spy:
    """Records which recordings each model trained on and which it scored."""

    log = []

    def fit(self, X, y):
        self.trained = set(np.unique(X[:, 0] // 1000).astype(int))
        return self

    def score(self, X):
        scored = set(np.unique(X[:, 0] // 1000).astype(int))
        Spy.log.append((self.trained, scored))
        return np.zeros(len(X))


def test_no_model_ever_scores_a_recording_it_trained_on(monkeypatch):
    import seizure.detect as detect

    records = patient()
    for k, r in enumerate(records):  # tag every window with its recording number
        r["X"] = r["X"].copy()
        r["X"][:, 0] = k * 1000 + 0.5
    monkeypatch.setitem(detect.DETECTORS, "spy", Spy)
    Spy.log = []
    evaluate_patient(records, "spy")
    # Every inner and outer model: scored recordings never among its training ones.
    assert len(Spy.log) == len(records) * (len(records) - 1) + len(records)
    for trained, scored in Spy.log:
        assert trained.isdisjoint(scored)
        assert len(scored) == 1
