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
    km = pd.concat([pd.DataFrame({"person_id": ids, "landmark_days": lm, "risk_score": rng.normal(size=n), "clock": "sequencing",
                                  "endpoint": "platinum", "model_family": "xgboost_cox", **calls.fillna(0).to_dict("list")})
                    for lm in (0, 180)])
    return pd.concat([km, km.assign(clock="adt"), km.assign(endpoint="avpc")]), calls


def test_unread_genes_are_left_out_only_where_they_could_change_the_call():
    km, calls = inputs()
    table = ns.genomic_associations(ns.genomic_patients(km, calls)).query("landmark_days == 0").set_index("outcome")
    assert table.n["TP53_ANY"] == 300 and table.n["RB1_ANY"] == 280
    unread = calls.loc[1:20, ["TP53_ANY", "PTEN_ANY"]].sum(axis=1)
    assert table.n["two_of_three"] == 280 + (unread != 1).sum()
    assert np.isfinite(table.odds_ratio).all() and table.high_N["TP53_ANY"] == 60


def test_calls_that_differ_from_notebook_04_are_an_error():
    km, calls = inputs()
    with pytest.raises(ValueError, match="no sequencing report"):
        ns.genomic_patients(km, calls.drop(index=5))
    calls.loc[50, "TP53_ANY"] = 1 - calls.loc[50, "TP53_ANY"]
    with pytest.raises(ValueError, match="TP53_ANY: 2 rows disagree"):
        ns.genomic_patients(km, calls)
