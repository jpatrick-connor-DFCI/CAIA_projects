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
    local["nepc_t1"] = local.NEPC_T1
    local["nepc_t2"] = (local.NEPC_T1_T2.eq(1) & local.NEPC_T1.eq(0)).astype(int)
    local["nepc_t3"] = (local.NEPC_T1_T2_T3.eq(1) & local.NEPC_T1_T2.eq(0)).astype(int)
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
    assert b.loc[2, "exclusion_reason"] == "other_tier"
    for frame in (a, b):
        assert frame.loc[[1, 9], "exclusion_reason"].eq("other_tier").all()
        assert frame.loc[4, "eligible"] and frame.loc[4, "non_nepc_control"]
        assert frame.loc[4, "event"] == 0  # a non-event's backfilled date is ignored
        assert frame.loc[5, "exclusion_reason"] == "untiered_nepc"
        assert frame.loc[6, "exclusion_reason"] == "missing_labels"
        assert frame.loc[7, "exclusion_reason"] == "undated_event"
        # Figure 5b rules: follow-up ends at the last-alive date, so a separate
        # death date never censors a dated event.
        assert frame.loc[10, "duration_days"] == 200 and frame.loc[10, "event"] == 1
        assert not frame.loc[10, "event_after_censor"] and not frame.loc[10, "non_nepc_control"]
        assert frame.loc[11, "duration_days"] == 3650 and frame.loc[11, "event"] == 0
        assert frame.loc[11, "event_after_censor"]
        assert frame.loc[12, "exclusion_reason"] == "missing_followup"
    later = audit.query("landmark_days == 180 and person_id == 8")
    assert later.loc[later.case_history, "exclusion_reason"].eq("prior_event").all()
    assert later.loc[~later.case_history, "exclusion_reason"].eq("other_tier").all()
    # The 3,650-day cap runs from the landmark, as in make_outcome.
    capped = audit.query("landmark_days == 180 and person_id == 11 and outcome == 't1_t2_t3'").iloc[0]
    assert capped.event == 1 and capped.duration_days == 3651 - 180
    control = audit.query("landmark_days == 180 and person_id == 4 and outcome == 't1_t2_t3'").iloc[0]
    assert control.event == 0 and control.duration_days == 3650
    assert audit.loc[~audit.eligible, "duration_days"].isna().all()


def test_tiers_1_3_population_matches_transfer_except_controls():
    """With the controls restricted the same way, S8 (NEPC tiers) and Figure 5b agree exactly."""
    from survival_common import federated_scoring as fs
    scores, local = simulated()
    for col in ("NEPC_T1_T2_T3_DATE", "LAST_CONTACT_DATE"):  # real dates carry no time
        local[col] = local[col].dt.floor("D")
    audit = nts.build_audit(scores, local, load_followup(local))
    for lm in (0, 180):
        a = audit.query("eligible and outcome == 't1_t2_t3' and landmark_days == @lm").set_index("person_id")
        long = local.rename(columns=nts.fet.LOCAL_COLUMNS)
        event = local.NEPC_T1_T2_T3.eq(1)
        long[fs.PLATINUM_DATE_COL] = local.NEPC_T1_T2_T3_DATE.where(event)
        static = fs.derive_analysis_columns(long[[fs.ID_COL, fs.ANCHOR_DATE_COL, fs.PLATINUM_DATE_COL,
                                                  fs.LAST_FOLLOWUP_DATE_COL]])
        ref, _ = fs.make_outcome(static, lm)
        ref = ref.set_index(fs.ID_COL).loc[a.index]
        np.testing.assert_allclose(a.duration_days, ref[fs.DURATION_COL])
        np.testing.assert_array_equal(a.event, ref[fs.EVENT_COL])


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


def test_individual_tiers_exclude_mixed_histories_not_just_higher_tiers():
    scores, local = fixture()
    local.loc[local.DFCI_MRN.eq(1), "nepc_t2"] = 1  # t1+t2, union columns unchanged
    local.loc[local.DFCI_MRN.eq(2), "nepc_t3"] = 1  # t2+t3, union columns unchanged
    audit = nts.build_audit(scores, local, load_followup(local)).query("landmark_days == 0")
    cases = lambda outcome: set(audit.query("outcome == @outcome and event == 1").person_id)
    assert {1, 2, 3, 9} <= cases("t1_t2_t3")
    assert {2, 3} <= cases("t2_t3_no_t1") and 1 not in cases("t2_t3_no_t1")
    assert cases("t1_only") == {9}  # patient 1 cannot be inferred to be pure t1 from cumulative flags
    assert not cases("t2_only")      # patient 2 must be excluded despite having no t1
    assert 3 in cases("t3_no_t1_t2") and 2 not in cases("t3_no_t1_t2")
    # S6a mirror: tiers 1+2 without tier 3 keeps the t1+t2 history, drops the t2+t3 one.
    assert {1, 9} <= cases("t1_t2_no_t3") and not {2, 3} & cases("t1_t2_no_t3")
    assert audit.query("person_id == 4").eligible.all()
    with pytest.raises(ValueError, match="Individual tier flags are required"):
        nts.patient_labels(local.drop(columns=nts.TIER_FLAGS))
    mismatched = local[["DFCI_MRN", *nts.TIER_FLAGS]].copy()
    mismatched.loc[mismatched.DFCI_MRN.eq(4), "nepc_t2"] = 1
    with pytest.raises(ValueError, match="disagree with Stage-2"):
        nts.patient_labels(local, mismatched)
    local.loc[local.DFCI_MRN.eq(4), "nepc_t2"] = np.nan
    missing = nts.build_audit(scores, local, load_followup(local)).query("person_id == 4")
    assert missing.exclusion_reason.eq("missing_labels").all()


def test_no_events_and_empty_cohorts_keep_unavailable_mean_auc_rows():
    scores, local = fixture()
    for col in nts.FLAGS + nts.TIER_FLAGS:
        local[col] = 0
    result = nts.run(scores, local, load_followup(local), n_bootstrap=2)
    assert len(result["auc"]) == 12
    assert result["auc"].mean_auc.isna().all()
    assert result["auc"].auc_bootstrap_valid.eq(0).all()
    local["nepc_t2"] = np.nan
    result = nts.run(scores, local, load_followup(local), n_bootstrap=0)
    assert result["summary"].n.eq(0).all() and result["auc"].mean_auc.isna().all()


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
    for t in (1, 2, 3):
        local[f"nepc_t{t}"] = (tier == t).astype(int)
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
    fet = nts.fet
    grid = fet.auc_horizon_grid(a.duration_days, a.event)
    valid = fet.valid_horizons(a.duration_days, grid)
    y = Surv.from_arrays(a.event.astype(bool), fet.to_auc_units(a.duration_days))
    expected_auc = cumulative_dynamic_auc(y,y,a.risk_score,valid)[1]
    got = result["auc"].query("landmark_days == 0 and outcome == 't3_no_t1_t2'").iloc[0]
    assert got.mean_auc == pytest.approx(expected_auc)
    assert got.auc_bootstrap_valid >= 10
    draws = fet.bootstrap_mean_auc(a.duration_days, a.event, {"raw": a.risk_score}, grid, 12, 0)["raw"]
    np.testing.assert_allclose([got.mean_auc_lo, got.mean_auc_hi], fet._ci(draws))
    assert got.auc_start_days == valid.min()*7 and got.auc_end_days == valid.max()*7
    assert len(result["auc"]) == 12 and "horizon_days" not in result["auc"]
    counts = result["counts"]
    exclusions = counts.filter(regex="^excluded_").sum(axis=1)
    assert (counts.n+exclusions).equals(counts.n_scored)
    assert (counts.n_case_history+counts.n_non_nepc_controls).equals(counts.n)
    assert not any(c.startswith("raw_c") for c in result["summary"])


def test_notebook_section_executes_and_exports_only_aggregates_in_manifest(tmp_path, monkeypatch):
    scores, local = simulated()
    tier_path = tmp_path / "primary_subtype_labels.parquet"
    local[["DFCI_MRN", *nts.TIER_FLAGS]].to_parquet(tier_path, index=False)
    monkeypatch.setenv("COMPASS_PRIMARY_SUBTYPE_LABELS", str(tier_path))
    data_path = tmp_path / "local.csv"
    local.to_csv(data_path,index=False)
    scores.to_csv(tmp_path / "transfer_scores.csv",index=False)
    notebook = json.loads((Path(__file__).resolve().parents[1]/"COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    code = next("".join(c["source"]) for c in notebook["cells"] if c.get("id")=="nepc_tier_run")
    import os
    ns = dict(RUN={"s8_nepc_tiers":True,"transfer_scores":True},pd=pd,Path=Path,os=os,OUTPUT_DIR=tmp_path,ALL_MODELS_DIR=tmp_path,DATA_PATH=data_path,
              reviewer_scores=scores,local=local,LANDMARKS=(0,180),N_BOOTSTRAP=0,SEED=0,display=lambda *_:None)
    exec(compile(code,"nepc_tier_run","exec"),ns)
    output = tmp_path / "nepc_tier_specificity"
    manifest = json.loads((output / "figure_manifest.json").read_text())
    assert manifest["schema_version"] == 2
    assert manifest["landmarks"] == [0,180]
    assert set(manifest["contrasts"]) == set(nts.CONTRASTS)
    assert set(x["name"] for x in manifest["files"]) == {"summary.csv","auc.csv","counts.csv"}
    for item in manifest["files"]:
        assert item["md5"] == hashlib.md5((output/item["name"]).read_bytes()).hexdigest()
    assert (output/"patient_audit.parquet").exists()
