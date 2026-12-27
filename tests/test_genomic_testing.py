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


def test_slope_comparison_matches_a_patient_bootstrap_and_finds_a_specific_signal():
    rng = np.random.default_rng(2)
    z, x, shared = rng.standard_normal((3, 3000))
    d = pd.DataFrame(dict(risk_z=z, x=x, target=1. * (rng.random(3000) < expit(-2 + .6 * z + shared)),
                          same=1. * (rng.random(3000) < expit(-2 + .6 * z + shared)),
                          control=1. * (rng.random(3000) < expit(-2 + shared))))
    r = g.compare_slopes(d, "target", "control", ["x"])
    assert r["ratio_low"] > 1
    equal = g.compare_slopes(d, "target", "same", ["x"])
    assert equal["ratio_low"] < 1 < equal["ratio_high"]
    draws = []
    for _ in range(300):
        s = d.iloc[rng.integers(0, len(d), len(d))]
        draws.append(np.log(b.score_or(s, "target", ["x"])["odds_ratio"] / b.score_or(s, "control", ["x"])["odds_ratio"]))
    assert np.log(r["ratio_high"] / r["ratio_low"]) / (2 * b.Z95) == pytest.approx(np.std(draws), rel=.15)
    d.loc[:9, "control"] = np.nan
    assert g.compare_slopes(d, "target", "control")["n"] == 2990


def test_specimen_rows_keep_every_row_of_the_selected_report_only():
    m = pd.DataFrame(dict(DFCI_MRN=[1, 1, 1, 2, 3], SAMPLE_ACCESSION_NBR=list("abcde"),
                          REPORT_DT=["2020-01-01", "2020-01-01", "2021-01-01", "2020-05-01", "2020-06-01"]))
    date = pd.Series(pd.to_datetime(["2020-01-01", "2020-05-01", "2020-06-01"]), index=[1, 2, 3])
    assert g.specimen_rows(m, date).SAMPLE_ACCESSION_NBR.tolist() == ["a", "b", "d", "e"]   # both same-day rows, not the later one
    with pytest.raises(ValueError, match="not found"):
        g.specimen_rows(m, pd.Series(pd.to_datetime(["2020-01-02"]), index=[1]))


def test_head_to_head_drops_overlap_and_finds_which_group_scores_higher():
    rng = np.random.default_rng(0)
    z = rng.standard_normal(3000)
    d = pd.DataFrame(dict(risk_z=z, a=1. * (rng.random(3000) < expit(-1 + .8 * z)), c=1. * (rng.random(3000) < expit(-1 + .1 * z))))
    only, both = g.head_to_head(d, "a", "c")
    assert len(only) == (d.a != d.c).sum() and both == (d.a * d.c).sum()
    assert "TP53 + RB1 than" in g.reading_head_to_head(g.adjusted_or(only, "first_only"))
    flipped, _ = g.head_to_head(d, "c", "a")
    assert "AR amplification than" in g.reading_head_to_head(g.adjusted_or(flipped, "first_only"))


@pytest.mark.parametrize("direct", [0., .8])
def test_score_beyond_genotype_separates_a_direct_effect_from_one_through_the_genotype(direct):
    rng = np.random.default_rng(4)
    z = rng.standard_normal(6000)
    gene = 1. * (rng.random(6000) < expit(-1 + z))
    d = pd.DataFrame(dict(risk_z=z, gene=gene, ne=rng.random(6000) < expit(-2 + 2 * gene + direct * z)))
    r = g.score_beyond_genotype(d, "ne", ["gene"]).set_index(["model", "term"])
    assert r.loc[("score alone", "score")].or_low > 1.2 and r.loc[("both", "gene")].or_low > 4
    both = r.loc[("both", "score")]
    assert both.or_low > 1.5 if direct else both.odds_ratio == pytest.approx(1, abs=.12)
    assert ("adds" in g.reading_beyond_genotype(both)) == bool(direct)
    assert np.isnan(g.score_beyond_genotype(d.head(20), "ne", ["gene"]).odds_ratio).all()


def test_patients_in_an_adjuster_level_without_events_are_left_out_and_reported():
    rng = np.random.default_rng(5)
    d = pd.DataFrame(dict(risk_z=rng.standard_normal(400), level_x=np.r_[np.ones(40), np.zeros(360)]))
    d["y"] = 1. * ((rng.random(400) < .3) & d.level_x.eq(0))
    r = g.adjusted_or(d, "y", ["level_x"])
    assert r["n"] == 360 and "40 patients left out" in r["note"]
    assert r["odds_ratio"] == pytest.approx(b.score_or(d[d.level_x.eq(0)], "y")["odds_ratio"])


def test_scan_and_pairs_recover_the_specific_gene_pair():
    rng = np.random.default_rng(6)
    n = 1500
    z = rng.standard_normal(n)
    genes = [f"G{i}_ANY" for i in range(14)]
    d = pd.DataFrame({f: 1. * (rng.random(n) < expit(-.8 + (1.2 * z if i < 2 else 0))) for i, f in enumerate(genes)})
    d["risk_z"], d["total"] = z, d[genes].sum(axis=1)
    scan = g.gene_scan(d, genes, [])
    assert set(scan.feature.head(2)) == set(genes[:2]) and scan.q.head(2).max() < .001
    target, pairs, available = g.similar_pairs(d, genes, tuple(genes[:2]), [], total="total", tolerance=.5)
    assert len(pairs) == available > 10 and not {genes[0], genes[1]} & (set(pairs["first"]) | set(pairs["second"]))
    assert (pairs.odds_ratio < target["odds_ratio"]).all()
    assert len(g.similar_pairs(d, genes, tuple(genes[:2]), [], tolerance=.5, max_pairs=7)[1]) == 7
    np.testing.assert_allclose(g.benjamini_hochberg([.01, .04, np.nan, .03]), [.03, .04, np.nan, .04])


def test_ratio_of_independent_ors():
    r = dict(odds_ratio=2., or_low=1., or_high=4.)
    c = g.compare_groups(r, r)
    assert c["or_ratio"] == 1 and np.log(c["ratio_high"]) == pytest.approx(np.log(2) * np.sqrt(2))


@pytest.mark.parametrize("specific", [0., .7])
def test_burden_adjustment_separates_a_specific_signal_from_instability(specific):
    rng = np.random.default_rng(9)
    burden = rng.standard_normal(5000)
    z = .6 * burden + .8 * rng.standard_normal(5000)
    d = pd.DataFrame(dict(risk_z=z, burden=burden, gene=1. * (rng.random(5000) < expit(-1 + burden + specific * z))))
    adjusted, given = g.adjusted_or(d, "gene"), g.adjusted_or(d, "gene", ["burden"])
    assert adjusted["or_low"] > 1
    assert g.reading_beyond_burden(adjusted, given) == (
        "associated beyond the number of altered genes" if specific else "associated, but not shown beyond the number of altered genes")
