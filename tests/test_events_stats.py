import numpy as np
import pytest
from scipy import stats

from seizure.events import alarms, score_record, smooth, summarise
from seizure.stats import (
    bootstrap_median, clopper_pearson, cluster_bootstrap_auc, mcnemar_exact,
    poisson_rate_interval, poisson_rates_test, surrogate_test,
)


def test_smoothing_is_a_causal_moving_average():
    out = smooth([0, 0, 0, 10, 10, 10, 10, 10], k=5)
    assert out[2] == 0  # nothing from the future leaks back
    assert out[3] == pytest.approx(10 / 4)
    assert out[7] == pytest.approx(10.0)


def test_alarms_fire_on_rising_edges_with_a_refractory_gap():
    times = np.arange(200.0)
    scores = np.zeros(200)
    scores[10:15] = 1  # first event
    scores[30:35] = 1  # 20 s later: merged into the first
    scores[100:105] = 1  # 90 s later: a new alarm
    assert alarms(scores, times, 0.5).tolist() == [10.0, 100.0]


def test_scoring_hits_misses_latency_and_false_alarms():
    seizures = [(1000, 1060), (2000, 2050)]
    result = score_record([995, 1500, 1090, 3000], seizures, duration=3600)
    # 995 is 5 s early: counts, latency 0. 1090 is in the minute after: ignored.
    # 1500 and 3000 are false alarms. The second seizure is missed.
    assert result["detected"] == [True, False]
    assert result["latencies"][0] == 0.0
    assert np.isnan(result["latencies"][1])
    assert result["false_alarms"] == 2
    covered = (1060 + 60 - 990) + (2050 + 60 - 1990)
    assert result["interictal_hours"] == pytest.approx((3600 - covered) / 3600)


def test_late_alarm_latency():
    result = score_record([1012], [(1000, 1060)], duration=3600)
    assert result["latencies"] == [12.0]


def test_summary_pools_recordings():
    a = score_record([1005], [(1000, 1060)], 3600)
    b = score_record([500, 900], [], 3600)
    s = summarise([a, b])
    assert s["seizures"] == 1 and s["detected"] == 1 and s["false_alarms"] == 2
    assert s["fa_per_24h"] == pytest.approx(24 * 2 / (a["interictal_hours"] + b["interictal_hours"]))


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** (1 / 10))  # closed form when k = 0
    lo, hi = clopper_pearson(10, 10)
    assert hi == 1 and lo == pytest.approx(0.025 ** (1 / 10))
    lo, hi = clopper_pearson(28, 31)
    assert lo < 28 / 31 < hi


def test_poisson_interval_known_values():
    # Garwood bounds for 0 events: upper is -ln(0.025), about 3.689.
    lo, hi = poisson_rate_interval(0, 24.0)
    assert lo == 0 and hi == pytest.approx(-np.log(0.025))
    lo, hi = poisson_rate_interval(5, 24.0)
    assert lo == pytest.approx(1.6235, abs=1e-3) and hi == pytest.approx(11.668, abs=1e-3)


def test_exact_tests():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(6, 0) == pytest.approx(2 * 0.5**6)
    assert poisson_rates_test(5, 5) == pytest.approx(1.0)
    assert poisson_rates_test(10, 0) == pytest.approx(stats.binomtest(10, 10, 0.5).pvalue)


def test_cluster_bootstrap_brackets_the_estimate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 100)
    y = (rng.random(2000) < 0.1).astype(int)
    scores = y + rng.normal(0, 1, 2000)
    auc, (lo, hi) = cluster_bootstrap_auc(groups, y, scores, n_boot=300)
    assert lo < auc < hi
    assert 0.6 < auc < 0.9


def test_surrogates_separate_a_real_detector_from_chance():
    rng = np.random.default_rng(3)
    records = []
    for _ in range(10):
        start = rng.uniform(500, 3000)
        records.append({"seizures": [(start, start + 60)], "duration": 3600.0,
                        "alarms": np.array([start + 5, rng.uniform(0, 3600)])})
    good = surrogate_test(records, n_surrogates=300)
    assert good["sensitivity"] == 1.0 and good["p_value"] < 0.01
    for r in records:  # alarms that ignore the seizures
        r["alarms"] = rng.uniform(0, 3600, 2)
    bad = surrogate_test(records, n_surrogates=300)
    assert bad["p_value"] > 0.05


def test_bootstrap_median():
    med, (lo, hi) = bootstrap_median([1, 2, 3, 4, 100])
    assert med == 3 and lo <= 3 <= hi
