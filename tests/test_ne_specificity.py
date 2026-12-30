"""Alternative Figure 6 odds ratios (text_interpretability/ne_specificity.py): synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from COMPASS.text_interpretability import ne_specificity as ns


def inputs(n=300):
    rng = np.random.default_rng(3)
    ids = np.arange(1, n + 1)
    calls = pd.DataFrame({g: (rng.random(n) < p).astype(float) for g, p in zip(ns.GENES, (.4, .2, .3))}, index=ids)
    calls.loc[1:20, "RB1_ANY"] = np.nan
    others = pd.DataFrame((rng.random((n, 12)) < .3).astype(float), index=ids).add_prefix("OTHER")
    km = pd.concat([pd.DataFrame({"person_id": ids, "landmark_days": lm, "risk_score": rng.normal(size=n), "clock": "sequencing",
                                  "endpoint": "platinum", "model_family": "xgboost_cox", **calls.fillna(0).to_dict("list")})
                    for lm in (0, 180)])
    calls = calls.join(others)
    return pd.concat([km, km.assign(clock="adt"), km.assign(endpoint="avpc")]), calls


def test_unread_genes_are_left_out_only_where_they_could_change_the_call():
    km, calls = inputs()
    table = ns.genomic_associations(ns.genomic_patients(km, calls)).query("landmark_days == 0").set_index("outcome")
    assert table.n["TP53_ANY"] == 300 and table.n["RB1_ANY"] == 280
    unread = calls.loc[1:20, ["TP53_ANY", "PTEN_ANY"]].sum(axis=1)
    assert table.n["two_of_three"] == 280 + (unread != 1).sum()
    assert np.isfinite(table.odds_ratio).all() and table.high_N["TP53_ANY"] == 60


def test_alteration_odds_ratios_are_adjusted_for_other_altered_genes():
    """Score and gene alteration both follow overall instability, and nothing else links them."""
    rng = np.random.default_rng(5)
    n = 3000
    ids, instability = np.arange(1, n + 1), rng.normal(size=n)
    calls = pd.DataFrame({g: rng.random(n) < 1 / (1 + np.exp(-(instability - 1))) for g in ns.GENES}, index=ids).astype(float)
    for i in range(300):
        calls[f"OTHER{i}"] = (rng.random(n) < 1 / (1 + np.exp(-(instability - 2)))).astype(float)
    km = pd.DataFrame({"person_id": ids, "landmark_days": 0, "risk_score": instability + rng.normal(size=n), "clock": "sequencing",
                       "endpoint": "platinum", "model_family": "xgboost_cox", **calls[list(ns.GENES)].to_dict("list")})
    patients = ns.genomic_patients(km, calls, landmarks=(0,))
    assert patients[ns.ADJUSTER].iloc[0] == np.log1p(calls.loc[patients.DFCI_MRN.iloc[0]].iloc[3:].sum())
    table = ns.genomic_associations(patients).set_index("outcome")
    assert table.adjusted_for.eq(ns.ADJUSTED_FOR).all()
    for gene in ns.GENES:
        assert ns.f6.fit_continuous(patients[gene], patients.risk_z)["or_low"] > 1.4
        assert .8 < table.odds_ratio[gene] < 1.25      # a log count follows instability only roughly
    with pytest.raises(ValueError, match="No genes other than"):
        ns.genomic_patients(km, calls[list(ns.GENES)], landmarks=(0,))


def test_calls_that_differ_from_notebook_04_are_an_error():
    km, calls = inputs()
    with pytest.raises(ValueError, match="no sequencing report"):
        ns.genomic_patients(km, calls.drop(index=5))
    calls.loc[50, "TP53_ANY"] = 1 - calls.loc[50, "TP53_ANY"]
    with pytest.raises(ValueError, match="TP53_ANY: 2 rows disagree"):
        ns.genomic_patients(km, calls)
