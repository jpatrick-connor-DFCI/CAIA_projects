import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from COMPASS.text_interpretability import lineage_vs_ar as v


def test_firth_two_by_two_is_haldane_and_finite_when_separated():
    # Saturated 2x2: Firth's estimate is the OR with 1/2 added to every cell.
    def table(a, b, c, d):
        return np.repeat([1, 0, 1, 0], [a, b, c, d]), np.repeat([1, 1, 0, 0], [a, b, c, d])[:, None]
    y, x = table(12, 5, 7, 20)
    r = v.firth(y, x)[0]
    assert r["odds_ratio"] == pytest.approx(12.5 * 20.5 / (5.5 * 7.5), rel=1e-4)
    assert r["or_low"] < r["odds_ratio"] < r["or_high"] and (r["p"] < .05) == (r["or_low"] > 1)
    y, x = table(8, 0, 5, 20)
    r = v.firth(y, x)[0]
    assert r["odds_ratio"] == pytest.approx(8.5 * 20.5 / (.5 * 5.5), rel=1e-4) and r["or_low"] > 1


def frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    stage = rng.random(n) < .5
    z = rng.standard_normal(n) + 1.5 * stage
    z = (z - z.mean()) / z.std()
    return pd.DataFrame(dict(risk_z=z, late=stage.astype(float), noise=rng.standard_normal(n),
                             AR=(rng.random(n) < expit(-2.5 + 2 * stage)).astype(float),
                             LOSS=(rng.random(n) < expit(-2 + .9 * z)).astype(float),
                             ne=(rng.random(n) < expit(-2 + .7 * z))))


def test_shrinkage_separates_stage_driven_from_direct():
    d = frame()
    t = v.shrinkage(d, ["AR", "LOSS"], {"base": [], "noise": ["noise"], "stage": ["late"]}, n_boot=100).set_index(["outcome", "model"])
    ar, loss = t.loc[("AR", "stage")], t.loc[("LOSS", "stage")]
    assert t.loc[("AR", "base")].or_low > 1 and ar.or_low < 1 < ar.or_high and ar.shrink > .7 and ar.change_low > 0
    assert loss.or_low > 1 and abs(loss.shrink) < .3
    assert t.loc[("AR", "noise")].change_low <= 0 + .02
    assert "no longer clear" in v.reading_ar_stage(t.loc[("AR", "base")], ar)
    assert t.n.nunique() == 1


def test_shrinkage_too_few_events():
    d = frame(60)
    d["AR"] = [1.] * 3 + [0.] * 57
    t = v.shrinkage(d, ["AR"], {"base": [], "stage": ["late"]}, n_boot=10)
    assert t.odds_ratio.isna().all() and t.note.str.contains("too few").all()


def test_ne_models_same_patients_and_flags():
    d = frame()
    d["constant"] = 0.
    d.loc[:99, "AR"] = np.nan
    t = v.ne_models(d, "ne", {"score": [], "all": ["AR", "LOSS", "constant"]})
    assert set(t.n) == {len(d) - 100} and set(t[t.model.eq("all")].term) == {"score", "AR", "LOSS"}
    assert t[t.model.eq("all")].note.str.contains("constant").all() and not t.few_events.any()
    few = d.iloc[100:].assign(ne=lambda g: np.arange(len(g)) < 5)
    assert v.ne_models(few, "ne", {"score": []}).odds_ratio.isna().all()


def test_stage_and_readings():
    s = pd.DataFrame([("yes", "yes"), ("yes", "no"), ("no", "no"), ("no", "yes"), ("date unknown", "no"), ("yes", "missing")])
    got = v.disease_stage(s[0], s[1])
    assert got[:4].tolist() == [v.STAGES[2], v.STAGES[1], v.STAGES[0], v.STAGES[2]] and got[4:].isna().all()
    r = lambda low, sparse=False: dict(odds_ratio=1.5, or_low=low, few_events=sparse)  # noqa: E731
    assert v.reading_ne_given_ar(r(1.1), r(1.1)).startswith("holds")
    assert "no longer" in v.reading_ne_given_ar(r(1.1), r(.9)) and "sparse" in v.reading_ne_given_ar(r(1.1), r(1.2, True))
    assert v.reading_ne_given_ar(r(.9), r(.9)).startswith("inconclusive")


def test_shrinkage_interval_survives_an_adjuster_level_with_one_event():
    rng = np.random.default_rng(8)
    z, late = rng.standard_normal((2, 900))
    d = pd.DataFrame(dict(risk_z=z, late=late, level_x=1. * (np.arange(900) < 60), y=1. * (rng.random(900) < expit(-1 + .5 * z + .5 * late))))
    d.loc[:59, "y"] = 0.
    d.loc[0, "y"] = 1.
    r = v.shrinkage(d, ["y"], {"level": ["level_x"], "+ late": ["level_x", "late"]}, n_boot=100).iloc[1]
    assert r.draws == 100 and r.change_low < r.change < r.change_high
