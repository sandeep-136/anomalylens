"""Three transparent anomaly detectors. Each returns a score per point; a point
is flagged when its score passes a threshold. Higher score = more unusual."""
import numpy as np
from sklearn.ensemble import IsolationForest

METHODS = {
    "rolling": "Rolling z-score",
    "seasonal": "Seasonal residual (robust z)",
    "iforest": "Isolation Forest",
}
MIN_POINTS = 30


def _rolling_scores(x, window=24):
    s = np.zeros(len(x))
    for i in range(len(x)):
        lo = max(0, i - window)
        past = x[lo:i]
        if len(past) < 8:
            continue
        sd = past.std()
        s[i] = abs(x[i] - past.mean()) / (sd if sd > 1e-9 else 1e-9)
    return s


def _seasonal_residual(x, period):
    """Subtract the per-phase median, then remove slow drift with a rolling median."""
    n = len(x)
    if period < 2 or n < period * 2:
        resid = x - np.median(x)
    else:
        prof = np.array([np.median(x[p::period]) for p in range(period)])
        resid = x - prof[np.arange(n) % period]
        k = max(period, 3)
        base = np.array([np.median(resid[max(0, i - k):i + k + 1]) for i in range(n)])
        resid = resid - base
    return resid


def _seasonal_scores(x, period):
    resid = _seasonal_residual(x, period)
    med = np.median(resid)
    mad = np.median(np.abs(resid - med)) * 1.4826
    return np.abs(resid - med) / (mad if mad > 1e-9 else 1e-9)


def _iforest_scores(x, period, seed=0):
    resid = _seasonal_residual(x, period)
    d1 = np.diff(resid, prepend=resid[0])
    feats = np.column_stack([resid, d1, np.abs(resid)])
    model = IsolationForest(n_estimators=200, random_state=seed).fit(feats)
    raw = -model.score_samples(feats)           # higher = more anomalous
    return raw


# Default thresholds, picked by a grid search on tuning seeds 101-110 (best F1
# on those series). The benchmark below uses different seeds, 1-10.
# Slider range per method (score units differ).
THRESHOLDS = {
    "rolling": {"default": 2.0, "min": 1.0, "max": 6.0, "step": 0.1},
    "seasonal": {"default": 3.0, "min": 2.0, "max": 10.0, "step": 0.1},
    "iforest": {"default": 0.55, "min": 0.45, "max": 0.8, "step": 0.01},
}


def score(values, method="seasonal", period=24):
    x = np.asarray(values, dtype=float)
    if len(x) < MIN_POINTS:
        raise ValueError(f"Need at least {MIN_POINTS} numbers.")
    if method == "rolling":
        return _rolling_scores(x)
    if method == "seasonal":
        return _seasonal_scores(x, period)
    if method == "iforest":
        return _iforest_scores(x, period)
    raise ValueError("Unknown method.")


def detect(values, method="seasonal", period=24, threshold=None):
    thr = THRESHOLDS[method]["default"] if threshold is None else float(threshold)
    sc = score(values, method, period)
    flags = (sc >= thr).astype(int)
    return {"scores": [round(float(v), 4) for v in sc], "flags": flags.tolist(),
            "threshold": thr, "n_flagged": int(flags.sum())}
