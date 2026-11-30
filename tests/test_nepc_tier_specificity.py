import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from COMPASS.federated_models import nepc_tier_specificity as nts
from COMPASS.multivariable_models.ihc_survival import load_followup

ANCHOR = pd.Timestamp("2020-01-01")


def fixture():
    # Tier-1 patients may have had an earlier lower-tier diagnosis: still excluded.
    labels = [(1, 1, 1, 1, 300), (1, 0, 1, 1, 250), (1, 0, 0, 1, 240),
              (0, 0, 0, 0, 5000), (1, 0, 0, 0, None), (None, 0, 0, 0, None),
              (1, 0, 0, 1, None), (1, 0, 0, 1, 100), (1, 1, 1, 1, 100),
              (1, 0, 0, 1, 200), (1, 0, 0, 1, 3651), (0, 0, 0, 0, None)]
    local = pd.DataFrame(labels, columns=[*nts.FLAGS, "NEPC_T1_T2_T3_DATE"])
    local["DFCI_MRN"] = np.arange(1, len(local)+1)
    local["NEPC_T1_T2_T3_DATE"] = ANCHOR+pd.to_timedelta(local.NEPC_T1_T2_T3_DATE, unit="D")
    local["TREATMENT_ANCHOR_DATE"] = ANCHOR
    local["LAST_CONTACT_DATE"] = ANCHOR+pd.Timedelta(days=5000)
    local["DEATH"] = 0
    local["t_death"] = np.nan
    local.loc[local.DFCI_MRN.eq(10), ["DEATH", "t_death"]] = [1, 120]
    local.loc[local.DFCI_MRN.eq(12), "LAST_CONTACT_DATE"] = pd.NaT
    scores = pd.MultiIndex.from_product([local.DFCI_MRN, [0, 180]],names=["person_id", "landmark_days"]).to_frame(index=False)
    scores = scores.assign(endpoint=nts.SCORE_ENDPOINT, model_family="xgboost_cox", config="both",
                           risk_score=np.random.default_rng(4).normal(size=len(scores)))
    return scores, local


def test_exact_contrasts_and_full_history_exclusions():
    scores, local = fixture()
    audit = nts.build_audit(scores, local, load_followup(local))
    a = audit.query("landmark_days == 0 and outcome == 't2_t3_no_t1'").set_index("person_id")
    b = audit.query("landmark_days == 0 and outcome == 't3_no_t1_t2'").set_index("person_id")
    assert a.loc[2, "event"] == a.loc[3, "event"] == b.loc[3, "event"] == 1
    assert b.loc[2, "exclusion_reason"] == "higher_tier"
    for frame in (a, b):
        assert frame.loc[[1, 9], "exclusion_reason"].eq("higher_tier").all()
        assert frame.loc[4, "eligible"] and frame.loc[4, "non_nepc_control"]
        assert frame.loc[4, "event"] == 0  # a non-event's backfilled date is ignored
        assert frame.loc[5, "exclusion_reason"] == "untiered_nepc"
        assert frame.loc[6, "exclusion_reason"] == "missing_labels"
        assert frame.loc[7, "exclusion_reason"] == "undated_event"
        assert frame.loc[10, "duration_days"] == 120 and frame.loc[10, "event"] == 0
        assert frame.loc[10, "event_after_censor"] and not frame.loc[10, "non_nepc_control"]
        assert frame.loc[11, "duration_days"] == 3650 and frame.loc[11, "event"] == 0
        assert frame.loc[12, "exclusion_reason"] == "missing_followup"
    later = audit.query("landmark_days == 180 and person_id == 8")
    assert later.exclusion_reason.eq("prior_event").all()
    local.loc[local.DFCI_MRN.eq(10), "t_death"] = 200
    tied = nts.build_audit(scores, local, load_followup(local)).query("person_id == 10")
    assert tied.event.eq(1).all()  # event wins the same-day death/censor tie
    assert audit.loc[~audit.eligible, "duration_days"].isna().all()


def test_rejects_conflicts_duplicates_and_non_nested_tiers():
    scores, local = fixture()
    changed = local.iloc[[0]].copy()
    changed["NEPC_T1"] = 0
    with pytest.raises(ValueError, match="Conflicting"):
        nts.patient_labels(pd.concat([local, changed]))
    bad = local.copy()
    bad.loc[0, "NEPC_T1_T2"] = 0
    with pytest.raises(ValueError, match="not nested"):
        nts.patient_labels(bad)
    with pytest.raises(ValueError, match="Duplicate"):
        nts.build_audit(pd.concat([scores, scores.iloc[[0]]]), local, load_followup(local))
    with pytest.raises(ValueError, match="Missing frozen"):
        nts.build_audit(scores.query("landmark_days == 0"), local, load_followup(local))


def simulated():
    rng = np.random.default_rng(32)
    n = 350
    risk = rng.normal(size=n)
    event_time = rng.exponential(1100*np.exp(-.8*risk))+200
    observed_label = event_time < 4000
    tier = np.where(observed_label, rng.choice([1, 2, 3], n, p=[.15, .35, .5]), 0)
    local = pd.DataFrame({"DFCI_MRN": np.arange(n), "NEPC": (tier>0).astype(int),
        "NEPC_T1": (tier==1).astype(int), "NEPC_T1_T2": np.isin(tier,[1,2]).astype(int),
        "NEPC_T1_T2_T3": (tier>0).astype(int),
        "NEPC_T1_T2_T3_DATE": ANCHOR+pd.to_timedelta(event_time, unit="D"),
        "TREATMENT_ANCHOR_DATE": ANCHOR, "LAST_CONTACT_DATE": ANCHOR+pd.to_timedelta(rng.uniform(600,4000,n),unit="D"), "DEATH": 0})
    scores = pd.DataFrame({"person_id": np.repeat(np.arange(n),2), "landmark_days": np.tile([0,180],n),
        "risk_score": np.repeat(risk,2), "endpoint": nts.SCORE_ENDPOINT,"model_family":"xgboost_cox","config":"both"})
    return scores, local


def test_raw_auc_and_full_population_cox_match_direct_estimates():
    from lifelines import CoxPHFitter
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    scores, local = simulated()
    result = nts.run(scores, local, load_followup(local), n_bootstrap=12)
    a = result["patient_audit"].query("eligible and landmark_days == 0 and outcome == 't3_no_t1_t2'")
    design = a[["duration_days", "event"]].assign(risk_z=(a.risk_score-a.risk_score.mean())/a.risk_score.std(ddof=0))
    expected = CoxPHFitter().fit(design,"duration_days","event").summary.loc["risk_z"]
    row = result["summary"].query("landmark_days == 0 and outcome == 't3_no_t1_t2'").iloc[0]
    assert row.n == len(a) and row.hr_per_sd == pytest.approx(expected["exp(coef)"])
    assert row.p_wald == pytest.approx(expected["p"])
    y = Surv.from_arrays(a.event.astype(bool), a.duration_days)
    auc = cumulative_dynamic_auc(y,y,a.risk_score,np.array([365.,730.,1095.,1825.]))[0]
    got = result["auc"].query("landmark_days == 0 and outcome == 't3_no_t1_t2'")
    np.testing.assert_allclose(got.raw_auc,auc)
    assert got.auc_bootstrap_valid.ge(10).all()
    counts = result["counts"]
    exclusions = counts.filter(regex="^excluded_").sum(axis=1)
    assert (counts.n+exclusions).equals(counts.n_scored)
    assert (counts.n_case_history+counts.n_non_nepc_controls).equals(counts.n)
    assert not any(c.startswith("raw_c") for c in result["summary"])


def test_notebook_section_executes_and_exports_only_aggregates_in_manifest(tmp_path):
    scores, local = simulated()
    data_path = tmp_path / "local.csv"
    local.to_csv(data_path,index=False)
    scores.to_csv(tmp_path / "transfer_scores.csv",index=False)
    notebook = json.loads((Path(__file__).resolve().parents[1]/"COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    code = next("".join(c["source"]) for c in notebook["cells"] if c.get("id")=="nepc_tier_run")
    import os
    ns = dict(Path=Path,os=os,OUTPUT_DIR=tmp_path,ALL_MODELS_DIR=tmp_path,DATA_PATH=data_path,
              reviewer_scores=scores,local=local,LANDMARKS=(0,180),N_BOOTSTRAP=0,SEED=0,display=lambda *_:None)
    exec(compile(code,"nepc_tier_run","exec"),ns)
    output = tmp_path / "nepc_tier_specificity"
    manifest = json.loads((output / "figure_manifest.json").read_text())
    assert manifest["landmarks"] == [0,180]
    assert set(manifest["contrasts"]) == set(nts.CONTRASTS)
    assert set(x["name"] for x in manifest["files"]) == {"summary.csv","auc.csv","counts.csv"}
    for item in manifest["files"]:
        assert item["md5"] == hashlib.md5((output/item["name"]).read_bytes()).hexdigest()
    assert (output/"patient_audit.parquet").exists()
