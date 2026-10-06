"""Statistics for small, clustered medical data.

Thirty-odd seizures is a small sample, and EEG windows next to each other are
far from independent. So: exact intervals for counts, bootstrap by recording
rather than by window, and a surrogate test for "better than chance".
"""

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from .events import score_record


def clopper_pearson(k, n, confidence=0.95):
    """Exact binomial interval for a proportion k / n."""
    a = 1 - confidence
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def poisson_rate_interval(k, exposure, per=24.0, confidence=0.95):
    """Exact (Garwood) interval for an event rate: k events in `exposure` hours, per `per` hours."""
    a = 1 - confidence
    lo = stats.chi2.ppf(a / 2, 2 * k) / 2 if k > 0 else 0.0
    hi = stats.chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return float(lo * per / exposure), float(hi * per / exposure)


def mcnemar_exact(a_only, b_only):
    """Two-sided exact McNemar test from the discordant pairs.

    a_only: seizures detector A caught and B missed; b_only: the reverse.
    Under no difference each discordant seizure is a fair coin.
    """
    n = a_only + b_only
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(a_only, b_only), n, 0.5)))


def poisson_rates_test(k1, k2):
    """Exact test that two counts over equal exposure share one rate.

    Given the total k1 + k2, k1 is binomial with p = 0.5 under the null.
    """
    n = k1 + k2
    if n == 0:
        return 1.0
    return float(stats.binomtest(k1, n, 0.5).pvalue)


def cluster_bootstrap_auc(groups, y, scores, n_boot=2000, seed=0, confidence=0.95):
    """Window-level ROC AUC with a bootstrap over recordings, not windows.

    Resampling windows would pretend there are 200,000 independent data
    points. Resampling whole recordings keeps the dependence inside each one.
    """
    groups, y, scores = np.asarray(groups), np.asarray(y), np.asarray(scores)
    ids = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ids}
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        pick = np.concatenate([members[g] for g in rng.choice(ids, size=len(ids))])
        if y[pick].min() == y[pick].max():
            continue
        estimates.append(roc_auc_score(y[pick], scores[pick]))
    a = (1 - confidence) / 2
    return float(roc_auc_score(y, scores)), (float(np.quantile(estimates, a)), float(np.quantile(estimates, 1 - a)))


def surrogate_test(records, n_surrogates=1000, seed=0):
    """Is the detector better than chance at its own alarm rate?

    Keep every real alarm where it is, but move each seizure to a random place
    in its recording, keeping its length. Count how many moved seizures the
    real alarms "catch". Repeating this many times gives the sensitivity a
    detector with the same alarms would reach by luck. The p-value is the
    share of surrogates doing at least as well as the real result, counting
    the real result itself (so it can never be 0).

    records: list of dicts with "alarms", "seizures", "duration".
    """
    rng = np.random.default_rng(seed)
    real = sum(sum(score_record(r["alarms"], r["seizures"], r["duration"])["detected"]) for r in records)
    total = sum(len(r["seizures"]) for r in records)
    chance = np.empty(n_surrogates)
    for i in range(n_surrogates):
        hits = 0
        for r in records:
            moved = []
            for start, end in r["seizures"]:
                length = end - start
                new_start = rng.uniform(0, r["duration"] - length)
                moved.append((new_start, new_start + length))
            hits += sum(score_record(r["alarms"], moved, r["duration"])["detected"])
        chance[i] = hits / total
    p = (1 + np.sum(chance >= real / total)) / (1 + n_surrogates)
    return {"sensitivity": real / total, "chance_mean": float(chance.mean()),
            "chance_95th": float(np.quantile(chance, 0.95)), "p_value": float(p)}


def bootstrap_median(values, n_boot=5000, seed=0, confidence=0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(values, size=(n_boot, len(values))), axis=1)
    a = (1 - confidence) / 2
    return float(np.median(values)), (float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a)))
