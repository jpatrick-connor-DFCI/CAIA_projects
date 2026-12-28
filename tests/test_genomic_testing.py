"""Genomic specificity checks: synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from COMPASS.text_interpretability import genomic_testing as g
from COMPASS.text_interpretability import ihc_testing_bias as b


def test_genomic_calls_stay_missing_unless_unread_genes_cannot_matter():
    nan = np.nan
    d = g.genomic_outcomes(pd.DataFrame(dict(TP53_ANY=[1, 1, 0, nan, 1], RB1_ANY=[1, nan, nan, nan, 0], PTEN_ANY=[nan, 1, 0, 1, nan])))
    np.testing.assert_array_equal(d.tp53_rb1, [1, nan, 0, nan, 0])
    np.testing.assert_array_equal(d.two_of_three, [1, 1, 0, nan, nan])


def test_patients_in_an_adjuster_level_without_events_are_left_out_and_reported():
    rng = np.random.default_rng(5)
    d = pd.DataFrame(dict(risk_z=rng.standard_normal(400), level_x=np.r_[np.ones(40), np.zeros(360)]))
    d["y"] = 1. * ((rng.random(400) < .3) & d.level_x.eq(0))
    r = g.adjusted_or(d, "y", ["level_x"])
    assert r["n"] == 360 and "40 patients left out" in r["note"]
    assert r["odds_ratio"] == pytest.approx(b.score_or(d[d.level_x.eq(0)], "y")["odds_ratio"])


@pytest.mark.parametrize("specific", [0., .7])
def test_burden_adjustment_separates_a_specific_signal_from_instability(specific):
    rng = np.random.default_rng(9)
    burden = rng.standard_normal(5000)
    z = .6 * burden + .8 * rng.standard_normal(5000)
    d = pd.DataFrame(dict(risk_z=z, burden=burden, gene=1. * (rng.random(5000) < expit(-1 + burden + specific * z))))
    adjusted, given = g.adjusted_or(d, "gene"), g.adjusted_or(d, "gene", ["burden"])
    assert adjusted["or_low"] > 1
    assert given["or_low"] > 1.5 if specific else given["or_low"] < 1 < given["or_high"]
