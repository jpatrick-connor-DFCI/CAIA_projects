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


def matrix():
    rows = pd.DataFrame(dict(DFCI_MRN=[1, 1, 1, 2, 3, 4], SAMPLE_ACCESSION_NBR=list("abcdef"), TEST_TYPE="PANEL",
                             REPORT_DT=["2020-01-01", "2020-01-01", "2021-01-01", "2020-05-01", "2020-06-01", "2020-07-01"]))
    for gene in ("TP53", "RB1", "PTEN", "AR"):
        for k in ("SNV", "DEL", "AMP"):
            rows[f"{gene}_{k}"] = 0
    return rows


def test_copy_number_uses_only_the_selected_report_and_must_match_the_matrix():
    m = matrix()
    m.loc[[1, 2, 3], "RB1_DEL"] = 1
    m.loc[4, "AR_AMP"] = 1
    date = pd.Series(pd.to_datetime(["2020-01-01", "2020-05-01", "2020-06-01", "2020-07-01"]), index=[1, 2, 3, 4])
    rows = g.specimen_rows(m, date)
    assert rows.SAMPLE_ACCESSION_NBR.tolist() == ["a", "b", "d", "e", "f"]           # both same-day rows, not the later one
    cnv = pd.DataFrame([(1, "b", "RB1", "1DEL"), (1, "c", "RB1", "2DEL"), (2, "d", " rb1", "2del "), (3, "e", "AR", "HA")],
                       columns=["DFCI_MRN", "SAMPLE_ACCESSION_NBR", "GENE", "CNV_TYPE_CD"]).assign(TEST_TYPE="PANEL")
    genes = ["TP53", "RB1", "PTEN", "AR"]
    c = g.copy_number_calls(cnv, rows, genes)
    assert c.RB1_DEL1.tolist() == [1, 0, 0, 0] and c.RB1_DEL2.tolist() == [0, 1, 0, 0] and c.AR_HIGH_AMP.tolist() == [0, 0, 1, 0]
    assert g.copy_state(c, "RB1").tolist() == [1, 2, 0, 0]
    with pytest.raises(ValueError, match="disagree"):
        g.copy_number_calls(cnv[cnv.CNV_TYPE_CD.ne("1DEL")], rows, genes)
    with pytest.raises(ValueError, match="Unmapped"):
        g.copy_number_calls(cnv.replace("1DEL", "WEIRD"), rows, genes)
    with pytest.raises(ValueError, match="not found"):
        g.specimen_rows(m, pd.Series(pd.to_datetime(["2020-01-02"]), index=[1]))


def test_strict_calls_need_both_copies_except_a_tp53_mutation():
    names = ["one copy", "two copies", "mutation", "mutation + one copy", "unspecified", "none"]
    d = pd.DataFrame(0., index=names, columns=[f"{x}_{k}" for x in ("TP53", "RB1", "PTEN", "AR") for k in ("SNV", "SV", *g.CNV_CODES)])
    for x in ("TP53", "RB1"):
        d.loc[["one copy", "mutation + one copy"], f"{x}_DEL1"] = 1
        d.loc["two copies", f"{x}_DEL2"] = 1
        d.loc[["mutation", "mutation + one copy"], f"{x}_SNV"] = 1
        d.loc["unspecified", f"{x}_DEL_UNSPECIFIED"] = 1
    d.loc["one copy", "AR_LOW_AMP"] = d.loc["none", "AR_HIGH_AMP"] = 1
    d.loc["one copy", ["RB1_DEL_UNSPECIFIED", "AR_AMP_UNSPECIFIED"]] = 1       # the report's other row names the level
    np.testing.assert_array_equal(g.copy_state(d, "RB1"), [1, 2, 0, 1, np.nan, 0])
    s = g.strict_calls(d)
    np.testing.assert_array_equal(s.RB1_two_hit, [0, 1, 0, 1, np.nan, 0])
    np.testing.assert_array_equal(s.TP53_strict, [0, 1, 1, 1, np.nan, 0])
    np.testing.assert_array_equal(s.tp53_rb1_strict, [0, 1, 0, 1, np.nan, 0])
    np.testing.assert_array_equal(s.AR_high, [0, 0, 0, 0, 0, 1])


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
    d = pd.DataFrame(dict(risk_z=rng.standard_normal(400), panel_x=np.r_[np.ones(40), np.zeros(360)]))
    d["y"] = 1. * ((rng.random(400) < .3) & d.panel_x.eq(0))
    r = g.adjusted_or(d, "y", ["panel_x"])
    assert r["n"] == 360 and "40 patients left out" in r["note"]
    assert r["odds_ratio"] == pytest.approx(b.score_or(d[d.panel_x.eq(0)], "y")["odds_ratio"])
    v = pd.Series(["3"] * 100 + ["2"] * 60 + ["1"] * 5 + [None] * 3)
    assert g.panel_dummies(v).sum().to_dict() == {"panel_2": 60}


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
