"""Testing-rate checks for the IHC associations: synthetic pathology and score data only."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from COMPASS.text_interpretability import figure6 as f6
from COMPASS.text_interpretability import ihc_testing_bias as b

NE_POS = "Prostatic carcinoma. Synaptophysin is positive."
NE_NEG = "Prostatic carcinoma. Synaptophysin is negative."


def world(*, testing, signal, n=6000, seed=0, covariate=0.):
    """Score z, P(tested) = expit(-1 + testing*z + covariate*x), P(positive | tested) = expit(-1.2 + signal*z + covariate*x)."""
    rng = np.random.default_rng(seed)
    z, x = rng.standard_normal(n), rng.standard_normal(n)
    z = (z - z.mean()) / z.std()
    tested = rng.random(n) < expit(-1 + testing * z + covariate * x)
    positive = tested & (rng.random(n) < expit(-1.2 + signal * z + covariate * x))
    pct = pd.Series(z).rank(pct=True)
    day = np.where(tested, rng.integers(1, 1500, n), np.nan)
    return pd.DataFrame(dict(
        DFCI_MRN=np.arange(n), landmark_days=0, risk_score=z, risk_z=z, x=x, ne_tested=tested, ne_ihc_positive=positive,
        first_ne_ihc_positive_day=day, first_ne_ihc_positive_positive=positive,
        n_tests=np.where(tested, 1 + (z > 0), 0),
        risk_group=np.where(pct > .8, "top", np.where(pct <= .2, "bottom", "middle"))))


def followup(p):
    start = pd.Timestamp("2015-01-01")
    return pd.DataFrame(dict(DFCI_MRN=p.DFCI_MRN, anchor_date=start, death_date=pd.NaT,
                             last_contact_date=start + np.timedelta64(2000, "D")))


def test_every_check_calls_a_testing_only_world_testing():
    p = world(testing=.8, signal=0.)
    assert b.score_or(p, "ne_ihc_positive")["or_low"] > 1.3          # Figure 6 style association is there
    tested = b.score_or(p[p.ne_tested], "ne_ihc_positive")
    assert tested["or_low"] < 1 < tested["or_high"]
    null = b.testing_only_null(p, "ne_ihc_positive", n_perm=500, n_boot=200)
    assert null["auc_all_scored"] > .6 and null["auc_testing_only"] > .6
    assert null["difference_low"] < 0 < null["difference_high"] and null["p_permutation"] > .05
    q = b.quintile_decomposition(p, "ne_ihc_positive", n_boot=200)
    assert q["rr_testing_low"] > 1.5 and q["rr_positive_if_tested_low"] < 1 < q["rr_positive_if_tested_high"]
    c = b.cause_specific(p, followup(p), "ne_ihc_positive")
    assert c["hr_positive_low"] > 1 and c["hr_negative_low"] > 1 and c["hr_ratio_low"] < 1 < c["hr_ratio_high"]


def test_every_check_finds_a_signal_beyond_testing():
    p = world(testing=.8, signal=.6)
    assert b.score_or(p[p.ne_tested], "ne_ihc_positive")["or_low"] > 1.4
    null = b.testing_only_null(p, "ne_ihc_positive", n_perm=500, n_boot=200)
    assert null["difference_low"] > 0 and null["p_permutation"] < .01
    assert b.quintile_decomposition(p, "ne_ihc_positive", n_boot=200)["rr_positive_if_tested_low"] > 1
    assert b.cause_specific(p, followup(p), "ne_ihc_positive")["hr_ratio_low"] > 1


def test_decomposition_is_exact_and_null_mean_matches_permutations():
    p = world(testing=.5, signal=.3, n=1500)
    q = b.quintile_decomposition(p, "ne_ihc_positive", n_boot=20)
    assert q["rr_testing"] * q["rr_positive_if_tested"] == pytest.approx(q["rr_total"])
    top, bottom = p[p.risk_group.eq("top")], p[p.risk_group.eq("bottom")]
    assert q["rr_total"] == pytest.approx(top.ne_ihc_positive.mean() / bottom.ne_ihc_positive.mean())
    for strata in (None, "n_tests"):
        r = b.testing_only_null(p, "ne_ihc_positive", strata=strata, n_perm=4000, n_boot=0)
        assert (r["null_low"] + r["null_high"]) / 2 == pytest.approx(r["auc_testing_only"], abs=.004)
        from sklearn.metrics import roc_auc_score
        assert r["auc_all_scored"] == pytest.approx(roc_auc_score(p.ne_ihc_positive, p.risk_score))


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


def test_ipw_removes_selection_on_a_measured_covariate():
    # Testing and positivity share x, so among tested patients the unweighted slope is biased downwards.
    big = dict(testing=1.2, signal=0., covariate=1.2, n=40000)
    p = world(**big)
    naive = b.score_or(p[p.ne_tested], "ne_ihc_positive")
    weighted = b.ipw_or(p, "ne_ihc_positive", ["x"], n_boot=0, truncate=.001)
    assert naive["or_high"] < .9
    assert abs(np.log(weighted["odds_ratio"])) < abs(np.log(naive["odds_ratio"])) / 2
    assert 0 < weighted["effective_n"] < weighted["n"]
    ci = b.ipw_or(world(testing=.5, signal=.5), "ne_ihc_positive", ["x"], n_boot=60)
    assert 1 < ci["or_low"] < ci["odds_ratio"] < ci["or_high"]


def test_sensitivity_grid_starts_at_figure6():
    p = world(testing=.8, signal=0.)
    g = b.untested_sensitivity(p, "ne_ihc_positive")
    assert g.overall_or.iloc[0] == pytest.approx(b.score_or(p, "ne_ihc_positive")["odds_ratio"])
    same = g[g.relative_odds.eq(1) & g.untested_or.eq(1)].overall_or.item()
    assert same == pytest.approx(1, abs=.1)                          # equal positivity in the untested removes it


def test_columns_from_reports_use_first_test_and_window():
    scores, _ = f6.prepare_scores(pd.DataFrame([dict(
        person_id=100001 + i, landmark_days=lm, risk_score=float(i), endpoint="platinum", model_family="xgboost_cox",
        config="both") for lm in (0, 180) for i in range(20)]))
    note = lambda pid, day, text, rid: dict(DFCI_MRN=pid, RPT_ID=rid, PROC_DESC="Surgical pathology", RPT_TEXT=text,  # noqa: E731
                                            EVENT_DATE=pd.Timestamp("2020-01-01") + pd.Timedelta(days=day))
    notes = pd.DataFrame([
        note(100001, 100, NE_NEG, "a"), note(100001, 300, NE_POS, "b"),
        note(100002, 200, "Prostatic carcinoma. CDX2 is negative.", "c"),
        note(100003, 250, "Prostatic carcinoma.", "d"),
        note(100004, 220, "Prostatic carcinoma. AR is negative. Decalcification may affect immunoreactivity.", "e"),
        note(100005, 220, "Prostatic carcinoma. AR is negative.", "f")])
    anchors = pd.Series(pd.Timestamp("2020-01-01"), index=scores.DFCI_MRN.unique())
    reports, parts = f6.classify_reports(notes, anchors)
    p = b.add_testing_columns(f6.build_patient_frame(scores, reports), reports, parts).set_index(["landmark_days", "DFCI_MRN"])
    assert len(p) == 40
    first = p.loc[(0, 100001)]
    assert first.ne_ihc_positive and first.n_ne_tested == 2
    assert first.first_ne_ihc_positive_day == 100 and not first.first_ne_ihc_positive_positive
    later = p.loc[(180, 100001)]
    assert later.first_ne_ihc_positive_day == 300 and later.first_ne_ihc_positive_positive
    assert later.log_prior_tumor_reports == pytest.approx(np.log(2))
    assert p.loc[(0, 100002)].other_ihc and not p.loc[(0, 100002)].ihc_tested
    assert p.loc[(0, 100003)].tumor_report and not p.loc[(0, 100003)].other_ihc
    assert p.loc[(0, 100004)].ihc_tested and not p.loc[(0, 100004)].ar_assessable     # loss could not be called
    assert p.loc[(0, 100005)].ar_assessable and p.loc[(0, 100005)].ar_loss


def test_small_counts_are_not_estimated():
    p = world(testing=.5, signal=0., n=60)
    p["ne_ihc_positive"] = p.ne_tested & (p.ne_tested.cumsum() <= 3)
    for r in (b.score_or(p[p.ne_tested], "ne_ihc_positive"), b.testing_only_null(p, "ne_ihc_positive"),
              b.ipw_or(p, "ne_ihc_positive", ["x"])):
        assert r["events"] == 3 and "too few" in r["note"]
    r = b.score_or(p[p.ne_tested], "ne_ihc_positive")
    assert b.reading(r, r) == "not estimable"


@pytest.mark.parametrize("signal", [0., .6])
def test_conditioning_on_number_of_tests_removes_only_the_repeat_testing_effect(signal):
    # Higher scores bring more tests; each test is positive with probability expit(-1.5 + signal*z).
    rng = np.random.default_rng(1)
    z = rng.standard_normal(8000)
    n = 1 + rng.poisson(np.exp(-1 + .7 * z)).clip(max=4)
    p = pd.DataFrame(dict(risk_z=z, ne_tested=True, n_ne_tested=n,
                          ne_ihc_positive=rng.random(len(z)) < 1 - (1 - expit(-1.5 + signal * z)) ** n))
    r = b.given_number_of_tests(p, "ne_ihc_positive").set_index("estimate")
    one, two = r.loc["Exactly 1 test"], r.loc["2 or more tests"]
    assert one.n + two.n == r.loc["Not conditioned"].n == len(p)
    assert r.loc["Not conditioned"].or_low > 1.1
    adjusted = r.loc["Adjusted for number of tests (1, 2, 3+)"]
    assert adjusted.odds_ratio < r.loc["Not conditioned"].odds_ratio
    if signal:
        assert adjusted.or_low > 1.4 and one.or_low > 1.4
    else:
        assert adjusted.odds_ratio == pytest.approx(1, abs=.1) and one.or_low < 1 < one.or_high


def test_a_test_count_with_only_positives_is_dropped_not_fatal():
    p = world(testing=.5, signal=.6, n=1500)
    p = p[p.ne_tested].reset_index(drop=True)
    p["n_ne_tested"] = 1 + (np.arange(len(p)) % 2)
    p.loc[p.index[p.ne_ihc_positive][:6], "n_ne_tested"] = 3         # all six are positive
    r = b.given_number_of_tests(p, "ne_ihc_positive").set_index("estimate").loc["Adjusted for number of tests (1, 2, 3+)"]
    assert r.n == len(p) - 6 and "3+ tests: 6/6 positive" in r.note
    d = p.assign(two=p.n_ne_tested.eq(2))[p.n_ne_tested.lt(3)]
    fit = b.logistic(d.ne_ihc_positive, d[["risk_z", "two"]].to_numpy(float))
    assert np.log(r.odds_ratio) == pytest.approx(fit[0][1], abs=1e-6)


def test_emergence_removes_earlier_undated_and_clinically_known_ne_disease():
    ids = 100001 + np.arange(8)
    start = pd.Timestamp("2020-01-01")
    p = pd.DataFrame(dict(DFCI_MRN=ids, landmark_days=0, anchor_date=start, risk_z=0.))
    note = lambda i, day, text: dict(DFCI_MRN=ids[i], RPT_ID=f"{i}-{day}", PROC_DESC="Surgical pathology", RPT_TEXT=text,  # noqa: E731
                                     EVENT_DATE=pd.NaT if day is None else start + pd.Timedelta(days=day))
    notes = pd.DataFrame([
        note(0, -50, "Prostatic carcinoma."), note(0, 500, NE_POS),   # adenocarcinoma, then late positive
        note(1, -50, NE_POS), note(1, 500, NE_POS),                    # NE before the landmark
        note(2, 100, NE_POS), note(2, 500, NE_POS),                    # early positive
        note(3, None, NE_POS), note(3, 500, NE_POS),                   # undated NE
        note(4, 500, NE_POS), note(5, 500, NE_POS),                    # clinical NEPC: dated before, undated
        note(6, 100, "Prostatic small cell carcinoma."), note(6, 500, NE_NEG),   # morphology counts as NE
        note(7, 500, NE_NEG)])
    reports, parts = f6.classify_reports(notes, pd.Series(start, index=ids))
    clinical = pd.Series([start - pd.Timedelta(days=5), pd.NaT], index=ids[4:6])
    frames, counts = b.emergence_populations(p, reports, parts, clinical_ne=clinical, lags=(0, 180))
    assert frames[0].DFCI_MRN.tolist() == [ids[0], ids[2], ids[6], ids[7]]
    assert frames[0].emergent.tolist() == [True, True, False, False]
    assert frames[0].prior_adenocarcinoma.tolist() == [True, False, False, False]
    assert frames[180].DFCI_MRN.tolist() == [ids[0], ids[7]] and frames[180].emergent.tolist() == [True, False]
    c = counts.set_index("lag_days")
    assert c.ne_stained_after.tolist() == [8, 8] and c.excluded_undated_ne.tolist() == [2, 2]
    assert (c.excluded_earlier_ne + c.excluded_undated_ne + c.kept).eq(c.ne_stained_after).all()
    without, _ = b.emergence_populations(p, reports, parts, lags=(0,))
    assert {ids[4], ids[5]} <= set(without[0].DFCI_MRN)


def test_genomic_calls_stay_missing_unless_unread_genes_cannot_matter():
    nan = np.nan
    d = b.genomic_outcomes(pd.DataFrame(dict(TP53_ANY=[1, 1, 0, nan, 1], RB1_ANY=[1, nan, nan, nan, 0], PTEN_ANY=[nan, 1, 0, 1, nan])))
    np.testing.assert_array_equal(d.tp53_rb1, [1, nan, 0, nan, 0])
    np.testing.assert_array_equal(d.two_of_three, [1, 1, 0, nan, nan])


def test_slope_comparison_matches_a_patient_bootstrap_and_finds_a_specific_signal():
    rng = np.random.default_rng(2)
    z, x, shared = rng.standard_normal((3, 3000))
    d = pd.DataFrame(dict(risk_z=z, x=x, target=1. * (rng.random(3000) < expit(-2 + .6 * z + shared)),
                          same=1. * (rng.random(3000) < expit(-2 + .6 * z + shared)),
                          control=1. * (rng.random(3000) < expit(-2 + shared))))
    r = b.compare_slopes(d, "target", "control", ["x"])
    assert r["ratio_low"] > 1
    equal = b.compare_slopes(d, "target", "same", ["x"])
    assert equal["ratio_low"] < 1 < equal["ratio_high"]
    draws = []
    for _ in range(300):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        draws.append(np.log(b.score_or(s, "target", ["x"])["odds_ratio"] / b.score_or(s, "control", ["x"])["odds_ratio"]))
    assert np.log(r["ratio_high"] / r["ratio_low"]) / (2 * b.Z95) == pytest.approx(np.std(draws), rel=.15)
    d.loc[:9, "control"] = np.nan
    assert b.compare_slopes(d, "target", "control")["n"] == 2990
