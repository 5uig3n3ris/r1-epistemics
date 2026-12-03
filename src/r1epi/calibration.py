"""Calibration and error-detection metrics."""
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auroc_error_detection(uncertainty, correct) -> float:
    """AUROC of an uncertainty score (higher = less trustworthy) at detecting wrong answers."""
    correct = np.asarray(correct).astype(int)
    return float(roc_auc_score(1 - correct, np.asarray(uncertainty, float)))


def _finite_or_raise(v) -> float:
    """Metric value as float; non-finite -> ValueError. Older scikit-learn raises on a
    single-class AUROC, newer versions return nan with a warning; treat both the same."""
    v = float(v)
    if not np.isfinite(v):
        raise ValueError("metric undefined (non-finite)")
    return v


def _quiet(fn, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _finite_or_raise(fn(*args))


def _summarize(point, vals, alpha) -> dict:
    if not vals:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_boot_valid": 0}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_boot_valid": len(vals)}


def bootstrap_ci(metric, *arrays, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI for ``metric(*arrays)``, resampling examples with replacement.

    Resamples on which the metric is undefined (e.g. AUROC with a single class) are skipped;
    ``n_boot_valid`` reports how many were used. The point estimate is computed on the full
    data and raises ValueError if undefined, so bad input (NaNs, a single class in the full
    sample) fails loudly rather than producing a silent NaN.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = _finite_or_raise(metric(*arrays))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            vals.append(_quiet(metric, *[a[i] for a in arrays]))
        except ValueError:
            continue
    return _summarize(point, vals, alpha)


def paired_bootstrap_diff(metric, score_a, score_b, y, n_boot: int = 1000,
                          alpha: float = 0.05, seed: int = 0) -> dict:
    """Paired bootstrap CI for ``metric(score_a, y) - metric(score_b, y)``.

    Both scores are evaluated on the *same* resampled examples, so the CI reflects the
    difference between methods rather than the noise of each one separately. If the
    interval excludes 0, the gap is unlikely to be a sampling artifact.
    """
    a, b, y = np.asarray(score_a), np.asarray(score_b), np.asarray(y)
    n = len(y)
    point = _finite_or_raise(metric(a, y)) - _finite_or_raise(metric(b, y))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            vals.append(_quiet(metric, a[i], y[i]) - _quiet(metric, b[i], y[i]))
        except ValueError:
            continue
    return _summarize(point, vals, alpha)
