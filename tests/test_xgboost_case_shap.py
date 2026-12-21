"""Run the case SHAP notebook against a synthetic transfer with no protected inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from survival_common import federated_endpoint_transfer as fet, federated_scoring as fs
from survival_common.federated_inference import predict_risk

NOTEBOOK = Path(__file__).resolve().parents[1] / "COMPASS/notebooks/testing/xgboost_case_shap.ipynb"


@pytest.mark.parametrize("overlap", [True, False])
def test_case_shap_notebook(tmp_path, monkeypatch, overlap):
    xgb = pytest.importorskip("xgboost")
    pytest.importorskip("IPython")
    monkeypatch.setenv("COMPASS_FEDERATED_TRANSFER_NO_DFCI", str(tmp_path))
    monkeypatch.setenv("COMPASS_FIG_ROOT", str(tmp_path))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("COMPASS_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LLM_ANNOTATIONS_DATA_PATH", str(tmp_path / "llm"))
    i = np.arange(240)
    nepc = i % 2 == 0
    avpc = (i % 3 != 0) if overlap else ~nepc
    onset = (pd.Timestamp("2018-09-01") + pd.to_timedelta(3 * i, unit="D")).strftime("%Y-%m-%d")   # spread for AUC(t)
    local = pd.DataFrame({
        "DFCI_MRN": 1000 + i, "AGE_AT_TREATMENTSTART": 50 + i % 30,
        "DIAGNOSIS_DATE": "2017-01-01", "TREATMENT_ANCHOR_DATE": "2018-01-01",
        "LAST_CONTACT_DATE": "2022-01-01", "LAB_DATE": "2018-02-01",
        "LAB_NAME": "PSA", "LAB_VALUE": 9 + i / 40,
        "NEPC_T1_T2_T3": nepc.astype(int), "NEPC_T1_T2_T3_DATE": onset,
        "NEPC": (nepc | (i % 16 == 1)).astype(int),          # 15 broad NEPC labels without a pathology tier
        "AVPC": avpc.astype(int), "AVPC_DATE": "2020-01-01",
        "PLATINUM": (i % 4 == 1).astype(int), "PLATINUM_DATE": "2019-06-01",
        "NEPC_T1": (i % 6 == 0).astype(int), "NEPC_T1_DATE": onset,
        "NEPC_T1_T2": (i % 4 == 0).astype(int), "NEPC_T1_T2_DATE": onset,
    })
    nepc_dates = ["NEPC_T1_T2_T3_DATE", "NEPC_T1_T2_DATE", "NEPC_T1_DATE"]
    local.loc[0, nepc_dates] = "2018-01-05"  # ineligible only for NEPC
    local.loc[1, "LAB_DATE"] = "2018-10-01"  # after the landmark, so both lab inputs are imputed
    local.to_csv(tmp_path / "local.csv", index=False)
    features = ["Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__mean", "Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__last", "age"]
    train = xgb.DMatrix(local[["LAB_VALUE", "LAB_VALUE", "AGE_AT_TREATMENTSTART"]].to_numpy(),
                        label=300 - i, feature_names=features)
    booster = xgb.train({"objective": "survival:cox", "max_depth": 3, "nthread": 1}, train, 10)
    model = {"config": "both", "landmark_days": 180, "n_trees_used": 7,
             "preprocessing": {"covariate_cols": features}, "feature_names": features,
             "model_json": booster.save_raw("json").decode()}
    bundle = {"format": "caia-federated-model-bundle", "format_version": 1,
              "model_family": "xgboost_cox", "endpoint": "platinum", "models": [model]}
    (tmp_path / "bundle.json").write_text(json.dumps(bundle))
    run = {"data": str(tmp_path / "local.csv"), "exclusion": "none",
           "bundles": {"demo": {"paths": [str(tmp_path / "bundle.json")]}}}
    (tmp_path / "transfer_run.json").write_text(json.dumps(run))
    blocks = []
    for ep in ("nepc_t1_t2_t3", "avpc", "platinum", "nepc_t1_t2", "nepc_t1"):
        long, _ = fet.to_federated_long(local, ep, fet.load_lab_mapping())
        wide, _ = fs.build_landmark_frame(long, 180)
        blocks.append(pd.DataFrame({
            "person_id": wide[fs.ID_COL], "duration_days": wide[fs.DURATION_COL], "event": wide[fs.EVENT_COL],
            "risk_score": predict_risk(wide, bundle, model, age_col=fs.AGE_COL), "endpoint": ep,
            "model_family": "xgboost_cox", "bundle": "demo", "landmark_days": 180, "config": "both",
        }))
    # Supplementary Figure S7's metastatic cohorts; the second parametrization lacks the ADT-intent list.
    (tmp_path / "mrn_lists").mkdir()
    pd.DataFrame({"DFCI_MRN": 1000 + i[i % 3 != 2]}).to_csv(tmp_path / "mrn_lists/adt_metastatic_llm_mrns.csv", index=False)
    if overlap:
        pd.DataFrame({"DFCI_MRN": 1000 + i[:120]}).to_csv(tmp_path / "mrn_lists/adt_metastatic_adt_mrns.csv", index=False)
    met = i % 5 == 0
    for folder in ("LLM_disease_course", "LLM_avpc"):
        (tmp_path / "llm" / folder).mkdir(parents=True)
    pd.DataFrame({"DFCI_MRN": 1000 + i, "is_mcrpc": False, "mcrpc_date": pd.NaT,
                  "met_date": pd.to_datetime(np.where(met, "2018-03-01", None))}).to_parquet(
        tmp_path / "llm/LLM_disease_course/mcrpc_labels.parquet")
    pd.DataFrame({"DFCI_MRN": 1000 + i, "is_metastatic": met}).to_parquet(tmp_path / "llm/LLM_avpc/avpc_labels.parquet")
    if overlap:   # notebook 04's S8 counts for the same risk set
        (tmp_path / "nepc_tier_specificity").mkdir()
        pd.DataFrame([{"landmark_days": 180, "outcome": "t1_t2_t3", "n_scored": 239, "n": 224, "events": 119,
                       "excluded_untiered_nepc": 15, "excluded_missing_labels": 0}]).to_csv(
            tmp_path / "nepc_tier_specificity/counts.csv", index=False)
    (tmp_path / "all_models").mkdir()
    pd.concat(blocks).sample(frac=1, random_state=0).to_csv(tmp_path / "all_models/transfer_scores.csv", index=False)

    env = {}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), env)
    counts = pd.read_csv(env["DATA"] / "case_counts.csv").set_index("endpoint")
    assert counts.eligible.to_dict() == {"nepc_t1_t2_t3": 239, "avpc": 240, "platinum": 240, "both": 239}
    flagged = [set(d.loc[d.event.eq(1) & d.risk_score.ge(d.risk_score.quantile(.8)), "person_id"].astype(str))
               for d in blocks]
    assert set(env["groups"]["both"]["Flagged cases"]) == flagged[0] & flagged[1]
    drivers = pd.read_csv(env["DATA"] / "shap_drivers.csv")
    assert "person_id" not in drivers and set(drivers.level) == {"feature", "lab"}
    assert {"nepc_t1_t2_t3", "avpc", "platinum"} <= set(drivers.endpoint)
    for name in ("shap_drivers", "shap_endpoint_comparison", "shap_beeswarm", "shap_dependence"):
        assert (env["FIG"] / f"{name}.pdf").stat().st_size > 1000
    bins = pd.read_csv(env["DATA"] / "shap_dependence.csv")
    assert "person_id" not in bins and bins.n.min() >= env["MIN_N"]
    assert set(bins.endpoint) == {"nepc_t1_t2_t3", "avpc", "platinum"} and bins.measured.all()
    # One platinum-eligible patient has no pre-landmark lab: a single imputed input is suppressed, not binned.
    assert bins[(bins.endpoint == "platinum") & (bins.feature == features[0])].n.sum() == 239
    measured = drivers[(drivers.endpoint == "avpc") & (drivers.group == "All cases") &
                       (drivers.feature == features[0])].iloc[0]
    assert measured.pct_observed == pytest.approx(100 * (1 - 1 / avpc.sum()))
    # Score gap: per-lab differences add up to the gap in mean saved score, with intervals around each.
    gap = pd.read_csv(env["DATA"] / "miss_score_gap.csv")
    assert "person_id" not in gap and (env["FIG"] / "miss_score_gap.pdf").stat().st_size > 1000
    nepc_scores = blocks[0].assign(person_id=blocks[0].person_id.astype(str)).set_index("person_id")
    cases = nepc_scores.event.eq(1)
    for contrast, block in gap.groupby("contrast"):
        total = block[block.row_type == "total"].iloc[0]
        assert block[block.row_type != "total"].difference.sum() == pytest.approx(total.difference, abs=1e-4)
        assert (block.ci_lo <= block.difference + 1e-9).all() and (block.difference <= block.ci_hi + 1e-9).all()
    total = gap[(gap.group_a == "All cases") & (gap.row_type == "total")].iloc[0]
    assert total.difference == pytest.approx(
        nepc_scores.risk_score[cases].mean() - nepc_scores.risk_score[~cases].mean(), abs=1e-4)
    assert (total.n_a, total.n_b) == (cases.sum(), (~cases).sum())
    assert set(gap.group_a) == {"All cases", "Missed cases", "Caught cases"}
    profile = pd.read_csv(env["DATA"] / "miss_group_profile.csv").set_index("group")
    assert profile.n["Caught cases"] == len(flagged[0]) and profile.n.sum() == 239
    capture = pd.read_csv(env["DATA"] / "miss_capture.csv")
    assert "person_id" not in capture and capture.groupby("factor").cases.sum().eq(cases.sum()).all()
    tier = capture[capture.factor == "Pathology tier"].set_index("level").cases
    assert tier.to_dict() == {"reaches tier 1": 39, "tier 2 at most": 40, "tier 3 only": 40}
    assert capture.groupby("factor").caught.sum().eq(len(flagged[0])).all()
    # Draft S10 a: per-lab differences add up to each group's gap in mean saved score against event-free patients.
    assert (env["FIG"] / "S10_draft_score_drivers.pdf").stat().st_size > 1000
    s10 = pd.read_csv(env["DATA"] / "s10_score_gap.csv")
    assert set(s10.endpoint) == {"nepc_t1_t2_t3", "avpc", "platinum"} and "person_id" not in s10
    for block, flagged_ids, (ep, part) in zip(blocks, flagged, s10.groupby("endpoint", sort=False)):
        assert block.endpoint.iat[0] == ep
        score = block.set_index(block.person_id.astype(str)).risk_score
        case = block.set_index(block.person_id.astype(str)).event.eq(1)
        top = score.index.isin(list(score.index[score.ge(score.quantile(.8))]))
        members = {"All cases": case, "Caught cases": case & top, "Missed cases": case & ~top,
                   "Flagged without event": ~case & top}
        assert (case & top).sum() == len(flagged_ids)
        for group, rows in part.groupby("group"):
            total = rows[rows.row_type == "total"].iloc[0]
            assert rows[rows.row_type != "total"].difference.sum() == pytest.approx(total.difference, abs=1e-4)
            assert total.difference == pytest.approx(score[members[group]].mean() - score[~case].mean(), abs=1e-4)
            assert (total.n_group, total.n_event_free) == (members[group].sum(), (~case).sum())
            assert (rows.ci_lo <= rows.difference + 1e-9).all() and (rows.difference <= rows.ci_hi + 1e-9).all()
        assert set(part.group) >= {"All cases", "Caught cases", "Missed cases"}
        assert part.groupby("group").lab.apply(list).map(tuple).nunique() == 1    # same rows in every group
    # Draft S10 a: mean |SHAP| among flagged cases, the same inputs ranked once for every endpoint.
    magnitude = pd.read_csv(env["DATA"] / "s10_magnitude.csv")
    assert "person_id" not in magnitude and set(magnitude.endpoint) <= {"nepc_t1_t2_t3", "avpc", "platinum"}
    assert magnitude.groupby("endpoint").feature.apply(tuple).nunique() == 1
    for block, flagged_ids in zip(blocks, flagged):
        part = magnitude[magnitude.endpoint == block.endpoint.iat[0]]
        if len(flagged_ids) >= 5:
            assert part.n_flagged_cases.eq(len(flagged_ids)).all() and part.n_cases.eq(block.event.sum()).all()
            assert (part.mean_abs_shap >= part.mean_shap.abs() - 1e-12).all()
    for name in ("s10_capture", "s10_dependence", "s10_group_values"):   # panels b–e were dropped
        assert not (env["DATA"] / f"{name}.csv").exists()
    # Draft S11: lab trajectories by case group and controls, aggregate bins only.
    assert (env["FIG"] / "S11_draft_lab_trajectories.pdf").stat().st_size > 1000
    curves = pd.read_csv(env["DATA"] / "s11_lab_trajectories.csv")
    assert "person_id" not in curves and set(curves.lab) == {"PSA"} and curves.n_patients.min() >= env["MIN_N"]
    people = [set(b.person_id.astype(str)) for b in blocks[:3]]
    events = [set(b.person_id[b.event.eq(1)].astype(str)) for b in blocks[:3]]
    sizes = curves.drop_duplicates("group").set_index("group").n_group
    controls = len(set.intersection(*people) - set.union(*events))   # none when every patient has NEPC or AVPC
    assert controls == (20 if overlap else 0) and sizes.get("Controls", 0) == controls
    assert sizes["NEPC (t1–t3) cases"] == cases.sum() and sizes["Platinum cases"] == len(events[2])
    first = curves[curves.group == "NEPC (t1–t3) cases"]
    assert first.bin_start_days.tolist() == [0] and first.n_patients.tolist() == [cases.sum()]
    psa = local[(local.DFCI_MRN - 1000) % 2 == 0].iloc[1:].LAB_VALUE          # NEPC cases; row 0 is ineligible
    assert first.mean_log10p.iat[0] == pytest.approx(np.log10(1 + psa).mean())    # federated log10(1 + x) scale
    assert first.ci_lo.iat[0] < first.mean_log10p.iat[0] < first.ci_hi.iat[0]
    # Section 11: the synthetic model has no alkaline phosphatase input, so both named baselines are reported as
    # unavailable; the same code is exercised with a PSA baseline.
    table = pd.read_csv(env["DATA"] / "alp_baseline_auc.csv")
    assert "person_id" not in table and (env["FIG"] / "alp_baseline_auc.pdf").stat().st_size > 500
    assert set(table.note[table.model != "COMPASS XGBoost"].dropna()) == {"input not in the model"}
    full = table[(table.cohort == "Full") & (table.model == "COMPASS XGBoost")].iloc[0]
    assert (full.n, full.events) == (239, cases.sum()) and 0 <= full.lower <= full.mean_auc <= full.upper <= 1
    sizes = table.drop_duplicates("cohort").set_index("cohort").n
    assert sizes["Metastatic (LLM)"] == 159 and sizes["Metastatic at landmark"] == 47   # patient 0 is ineligible
    if overlap:
        assert sizes["Metastatic (ADT intent)"] == 119
    else:
        assert "cohort not loaded" in table.set_index("cohort").note["Metastatic (ADT intent)"]
    psa_only = env["baseline_table"]({"PSA": ("PSA",)})
    row = psa_only[(psa_only.cohort == "Full") & (psa_only.model == "PSA")].iloc[0]
    assert row.pct_inputs_measured == pytest.approx(100 * 238 / 239)      # one patient has no pre-landmark PSA
    assert 0 <= row.lower <= row.mean_auc <= row.upper <= 1
    assert row.delta == pytest.approx(full.mean_auc - row.mean_auc) and row.delta_lower <= row.delta <= row.delta_upper
    # The full-score rows must reproduce Supplementary Figure S7's export; a stale export is reported, not hidden.
    assert env["s7_check"] is None
    s7 = table[table.model == "COMPASS XGBoost"].dropna(subset=["mean_auc"]).assign(model_family="xgboost_cox")
    (tmp_path / "metastatic_transfer").mkdir()          # notebook 04 exports S7 next to the transfer outputs
    s7.to_csv(tmp_path / "metastatic_transfer/metastatic_mean_auc.csv", index=False)
    check = env["compare_with_s7"](env["baselines"])
    assert len(check) == len(s7) and check.same_auc.all() and check.same_patients.all()
    s7.assign(mean_auc=s7.mean_auc - .05).to_csv(
        tmp_path / "metastatic_transfer/metastatic_mean_auc.csv", index=False)
    check = env["compare_with_s7"](env["baselines"])
    assert check.same_patients.all() and not check.same_auc.any()
    # Section 12: the 15 untiered broad-NEPC patients separate this risk set from Supplementary Figure S8's.
    recon = pd.read_csv(env["DATA"] / "nepc_risk_set_reconciliation.csv")
    assert recon.n.tolist()[:4] == [239, 15, 0, 224] and recon.events.tolist()[:4] == [119, 0, 0, 119]
    if overlap:
        assert recon.n[4] == 20 and recon.n[5] <= 15 and recon.n.iat[-1] == 224   # controls, then the S8 export
    if not overlap:
        assert counts.loc["both", "cases"] == 0
        assert drivers[(drivers.endpoint == "both") & (drivers.group == "Flagged cases")].empty
        return
    assert len(flagged[0] & flagged[1]) >= 5
    detail = env["explain_case"]("both", top=1)
    expected = blocks[0].loc[blocks[0].person_id.astype(str).isin(flagged[0] & flagged[1]), "risk_score"]
    assert detail.running_score.iloc[-1] == pytest.approx(expected.max(), abs=1e-4)
    env["scores"].loc[env["scores"].endpoint.eq("avpc"), "risk_score"] += 1
    with pytest.raises(ValueError, match="SHAP does not reproduce"):
        env["explain_endpoint"]("avpc")
