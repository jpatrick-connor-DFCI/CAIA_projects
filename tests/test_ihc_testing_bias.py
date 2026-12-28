"""Logistic regression helpers: synthetic score data only."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from COMPASS.text_interpretability import figure6 as f6
from COMPASS.text_interpretability import ihc_testing_bias as b


def world(*, testing, signal, n):
    """Score z, P(tested) = expit(-1 + testing*z), P(positive | tested) = expit(-1.2 + signal*z)."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal(n)
    tested = rng.random(n) < expit(-1 + testing * z)
    return pd.DataFrame(dict(risk_z=z, ne_tested=tested, ne_ihc_positive=tested & (rng.random(n) < expit(-1.2 + signal * z))))


def test_logistic_matches_figure6_and_weights_act_as_counts():
    p = world(testing=.5, signal=.3, n=800)
    ours, theirs = b.score_or(p, "ne_ihc_positive"), f6.fit_continuous(p.ne_ihc_positive, p.risk_z)
    for k, k6 in (("odds_ratio", "odds_ratio"), ("or_low", "or_low"), ("or_high", "or_high"), ("p", "p_lrt")):
        assert ours[k] == pytest.approx(theirs[k6], rel=1e-3)
    w = np.random.default_rng(0).integers(1, 4, len(p))
    weighted = b.logistic(p.ne_ihc_positive, p.risk_z, w)[0]
    repeated = p.loc[p.index.repeat(w)]
    assert weighted == pytest.approx(b.logistic(repeated.ne_ihc_positive, repeated.risk_z)[0], abs=1e-6)
    z = np.arange(20.)
    assert b.logistic(z > 9, z) is None                              # separated


def test_small_counts_are_not_estimated():
    p = world(testing=.5, signal=0., n=60)
    p["ne_ihc_positive"] = p.ne_tested & (p.ne_tested.cumsum() <= 3)
    r = b.score_or(p[p.ne_tested], "ne_ihc_positive")
    assert r["events"] == 3 and "too few" in r["note"] and np.isnan(r["odds_ratio"])
