"""Logistic regression helpers behind ``genomic_testing.py``."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import expit

Z95 = stats.norm.ppf(.975)


# ---------------------------------------------------------------- logistic regression
def logistic(y, x, weights=None):
    """Unpenalized (weighted) logistic MLE by Newton steps: coefficients (intercept first), covariance, log-likelihood.

    ``y`` may be fractional. Returns None if the fit is separated, singular or does not converge.
    """
    y = np.asarray(y, float)
    a = np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    b = np.zeros(a.shape[1])
    loglik = lambda v: float(np.sum(w * (y * (a @ v) - np.logaddexp(0, a @ v))))  # noqa: E731
    current = loglik(b)
    for _ in range(100):
        prob = expit(a @ b)
        information = a.T @ (a * (w * prob * (1 - prob))[:, None])
        try:
            step = np.linalg.solve(information, a.T @ (w * (y - prob)))
        except np.linalg.LinAlgError:
            return None
        scale = 1.
        while loglik(b + scale * step) < current - 1e-10 and scale > 1e-6:
            scale /= 2
        b = b + scale * step
        current = loglik(b)
        if not np.isfinite(b).all() or np.abs(b).max() > 50:
            return None
        if np.abs(scale * step).max() < 1e-8:
            prob = expit(a @ b)
            cov = np.linalg.pinv(a.T @ (a * (w * prob * (1 - prob))[:, None]))
            return b, cov, current
    return None


def _design(d, columns):
    """Standardized columns; constant ones are dropped."""
    x = d[list(columns)].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Missing covariate values")
    x = x[:, x.std(axis=0) > 1e-12]
    return (x - x.mean(axis=0)) / x.std(axis=0) if x.shape[1] else x


def score_or(d, outcome, adjusters=(), *, min_events=5):
    """OR of ``outcome`` per SD of the score, adjusted for ``adjusters``; Wald CI, likelihood-ratio p."""
    y = d[outcome].to_numpy(float)
    out = dict(n=len(d), events=int(y.sum()), odds_ratio=np.nan, or_low=np.nan, or_high=np.nan, p=np.nan, note="")
    x = _design(d, adjusters) if len(d) else np.empty((0, 0))
    if min(y.sum(), len(y) - y.sum()) < max(min_events, 5 * (1 + x.shape[1]) if x.shape[1] else 0):
        return {**out, "note": "too few events or non-events"}
    full, reduced = logistic(y, np.column_stack([d.risk_z.to_numpy(float), x])), logistic(y, x)
    if full is None or reduced is None or abs(full[0][1]) > 15 or not 0 < full[1][1, 1] < 100:
        return {**out, "note": "separated or did not converge"}
    b, se = full[0][1], np.sqrt(full[1][1, 1])
    return {**out, "odds_ratio": np.exp(b), "or_low": np.exp(b - Z95 * se), "or_high": np.exp(b + Z95 * se),
            "p": stats.chi2.sf(max(0, 2 * (full[2] - reduced[2])), 1)}
