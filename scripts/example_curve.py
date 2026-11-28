"""Fit the two concentration components to a small simulated monitoring record."""
import numpy as np
from scipy.special import expit, logit, ndtr

from csdb import CHDBoost
from mtab import MTAB


def main():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(360, 3))
    concentration = np.exp(-0.8 + 0.5 * x[:, 0] + rng.normal(0, 0.7, size=len(x)))
    bound = rng.choice([0.05, 0.15, 0.4], size=len(x))
    censored = concentration < bound
    value = np.where(censored, bound, concentration)
    permits = rng.choice([1.0, 2.0], size=len(x))
    groups = np.repeat(np.arange(12), 30)
    n = 300
    dist = CHDBoost(n_estimators=18, n_jobs=1).fit(x[:n], np.log(value[:n]), censored[:n])
    comparisons = MTAB(n_estimators=18, n_jobs=1).fit(
        x[:n], value[:n], censored[:n], permits[:n], groups=groups[:n])
    mu, sigma = dist.predict_dist(x[n:])
    curve = []
    for threshold in (0.1, 0.3, 1.0, 2.0):
        targets = np.full(len(x) - n, threshold)
        pdist = 1 - ndtr((np.log(targets) - mu) / sigma)
        pcmp = comparisons.prob_exceed(x[n:], targets, permits[n:])
        logits = [logit(np.clip(p, 1e-6, 1 - 1e-6)) for p in (pdist, pcmp)]
        curve.append(expit(np.mean(logits, axis=0)))
    values = np.asarray(curve)
    assert np.isfinite(values).all() and np.all(np.diff(values, axis=0) <= 1e-10)
    print("Thresholds (mg/L): 0.1, 0.3, 1.0, 2.0")
    print("Example exceedance probabilities:", np.round(values[:, 0], 4))


if __name__ == "__main__":
    main()
