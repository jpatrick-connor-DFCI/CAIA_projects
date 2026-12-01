import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from COMPASS.multivariable_models import ihc_lr as il
from COMPASS.multivariable_models import ihc_survival as its

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = pd.Timestamp("2020-01-01")


def day(value):
    return pd.NaT if value is None else ANCHOR + pd.Timedelta(days=value)


def followup(n=12):
    return pd.DataFrame({"DFCI_MRN": np.arange(1, n + 1),
                         "TREATMENT_ANCHOR_DATE": ANCHOR,
                         "LAST_CONTACT_DATE": day(5000), "DEATH": 0, "t_death": 5000.})


def specimen_rows(specs):
    return pd.DataFrame([
        {"DFCI_MRN": pid, "UNIQUE_SAMPLE_ID": str(i), "specimen_date": day(d),
         "collection_date": day(d), "path_matched": True, "ihc_any": True,
         "ne_marker_pos": kind in ("ne", "nepc"), "ne_pos_ar_neg": kind == "nepc",
         "ar_marker_neg": kind in ("arlow", "nepc")}
        for i, (pid, d, kind) in enumerate(specs)])


def test_ar_marker_neg_excludes_ne_pos_ar_neg_before_ar_marker_neg():
    scores = pd.DataFrame({"person_id": range(1, 9), "landmark_days": 90, "risk_score": np.arange(8.)})
    specs = [(1, 120, "nepc"),                      # NE+/AR- is the first AR marker-negative specimen
             (2, 120, "arlow"), (2, 300, "nepc"),   # pure AR marker-negative first -> event at 120
             (3, 120, "arlow"),
             (4, 30, "nepc"),                       # prior
             (5, None, "nepc"),                     # undated
             (6, 200, "arlow"), (6, 200, "nepc"),   # same-date tie -> NE+/AR- first
             (7, 150, "arlow"), (7, 5000, "nepc")]  # NE+/AR- beyond the window is ignored
    audit = its.build_survival_frame(scores, specimen_rows(specs), its.load_followup(followup(8)), (90,))
    ar = audit.query("outcome == 'ar_marker_neg'").set_index("person_id")
    assert ar["exclusion_reason"].to_dict() == {1: "ne_pos_ar_neg_before_ar_marker_neg", 2: "", 3: "", 4: "prior_event",
                                                5: "undated_event", 6: "ne_pos_ar_neg_before_ar_marker_neg", 7: "", 8: ""}
    assert ar.loc[2, "event"] == 1 and ar.loc[2, "duration_days"] == 30
    assert ar.loc[[3, 7], "event"].eq(1).all() and ar.loc[8, "event"] == 0
    ne = audit.query("outcome == 'ne_marker_pos'").set_index("person_id")
    assert ne.loc[[1, 2, 3, 6, 7, 8], "eligible"].all() and ne.loc[1, "event"] == 1
    assert not audit.query("outcome != 'ar_marker_neg'")["exclusion_reason"].eq("ne_pos_ar_neg_before_ar_marker_neg").any()
    # ne_marker_pos without the NE+/AR- group: first NE marker-positive specimen NE+/AR- (1, 2, 6) is excluded; undated NEPC (5)
    # reports as undated_event, 4 is prior, 7's NE+/AR- is beyond the window.
    excl = audit.query("outcome == 'ne_marker_pos_wo_ne_pos_ar_neg'").set_index("person_id")
    assert excl["exclusion_reason"].to_dict() == {1: "ne_pos_ar_neg_before_ne_marker_pos", 2: "ne_pos_ar_neg_before_ne_marker_pos", 3: "",
                                                  4: "prior_event", 5: "undated_event",
                                                  6: "ne_pos_ar_neg_before_ne_marker_pos", 7: "", 8: ""}
    assert not audit.query("outcome != 'ne_marker_pos_wo_ne_pos_ar_neg'")["exclusion_reason"].eq("ne_pos_ar_neg_before_ne_marker_pos").any()
    _, _, counts = its.run_survival(audit, {"all": None}, n_bootstrap=0)
    c = counts.set_index("outcome")
    assert c.loc["ar_marker_neg", "excluded_ne_pos_ar_neg_before_ar_marker_neg"] == 2 and c.loc["ar_marker_neg", "n"] == 4
    assert c.loc["ne_marker_pos", "excluded_ne_pos_ar_neg_before_ar_marker_neg"] == 0


def test_event_dates_censoring_exclusions_and_strict_nepc():
    f = followup()
    f.loc[f.DFCI_MRN.eq(3), "LAST_CONTACT_DATE"] = day(110)
    f.loc[f.DFCI_MRN.eq(4), ["DEATH", "t_death"]] = [1, 115]
    f.loc[f.DFCI_MRN.eq(5), "LAST_CONTACT_DATE"] = day(120)
    f.loc[f.DFCI_MRN.eq(8), "LAST_CONTACT_DATE"] = pd.NaT
    f.loc[f.DFCI_MRN.eq(9), "LAST_CONTACT_DATE"] = day(90)
    scores = pd.DataFrame({"person_id": range(1, 13), "landmark_days": 90, "risk_score": np.arange(12.)})
    scores.loc[scores.person_id.eq(10), "risk_score"] = np.nan
    specs = [(1, 90, "ne"), (1, 120, "nepc"), (2, 160, "ne"), (2, 120, "ne"),
             (3, 120, "ne"), (4, 120, "ne"), (5, 120, "ne"), (6, 3651, "ne"),
             (7, None, "ne"), (7, 120, "ne"), (8, 120, "ne"), (12, 3650, "ne")]
    audit = its.build_survival_frame(scores, specimen_rows(specs), its.load_followup(f), (90,))
    ne = audit.query("outcome == 'ne_marker_pos'").set_index("person_id")
    assert ne.loc[1, "exclusion_reason"] == "prior_event"
    assert audit.query("person_id == 1 and outcome == 'ihc_any'").iloc[0].duration_days == 30
    assert ne.loc[2, "duration_days"] == 30 and ne.loc[2, "event"] == 1  # earliest, not row order
    assert ne.loc[3, "duration_days"] == 20 and ne.loc[3, "event"] == 0
    assert ne.loc[3, "event_after_censor"]
    assert ne.loc[4, "duration_days"] == 25 and ne.loc[4, "censor_reason"] == "death"
    assert ne.loc[5, "event"] == 1  # censor-date event included
    assert ne.loc[6, "event"] == 0 and ne.loc[6, "duration_days"] == 3560  # cap from ADT
    assert ne.loc[7, "exclusion_reason"] == "undated_event"
    assert ne.loc[8, "exclusion_reason"] == "missing_followup"
    assert ne.loc[9, "exclusion_reason"] == "no_followup_after_landmark"
    assert ne.loc[10, "exclusion_reason"] == "missing_score"
    assert ne.loc[11, "event"] == 0 and ne.loc[11, "eligible"]  # no specimen, still followed
    assert ne.loc[12, "event"] == 1 and ne.loc[12, "duration_days"] == 3560
    assert ne.loc[~ne.eligible, "duration_days"].isna().all()
    # ne_pos_ar_neg is strict: only patient 1's NE+/AR- specimen is an event; NE marker-positive-only patients are not.
    strict = audit.query("outcome == 'ne_pos_ar_neg'").set_index("person_id")
    assert strict.loc[1, "event"] == 1 and strict.loc[1, "duration_days"] == 30 and strict.loc[1, "eligible"]
    assert strict.loc[[2, 3, 5, 12], "event"].eq(0).all()


def test_followup_validation_death_sources_and_missing_anchor():
    f = followup(3)
    f.loc[0, ["DEATH", "t_death"]] = [1, 100]
    f.loc[1, ["DEATH", "t_death"]] = [1, np.nan]
    got = its.load_followup(pd.concat([f, f]))
    assert got.death_date.tolist()[:2] == [day(100), day(5000)]
    assert pd.isna(got.loc[2, "death_date"])  # living t_death is a censoring duration
    assert got.death_date_source.tolist() == ["t_death", "last_contact_fallback", "none"]
    f["DEATH_DATE"] = [day(95), pd.NaT, pd.NaT]
    assert its.load_followup(f).loc[0, "death_date"] == day(95)
    changed = f.copy()
    changed.loc[0, "LAST_CONTACT_DATE"] = day(1000)
    with pytest.raises(ValueError, match="Conflicting"):
        its.load_followup(pd.concat([f, changed]))
    with pytest.raises(ValueError, match="lacks"):
        its.load_followup(f.drop(columns="LAST_CONTACT_DATE"))
    scores = pd.DataFrame({"person_id": [99], "landmark_days": 0, "risk_score": 1.})
    with pytest.raises(ValueError, match="lack an ADT anchor"):
        its.build_survival_frame(scores, specimen_rows([(1, 100, "ne")]), got, (0,))


def simulated_audit(n=350):
    rng = np.random.default_rng(11)
    score = rng.normal(size=n)
    failure = rng.exponential(700 * np.exp(-.8 * score)) + 1
    censor = rng.uniform(400, 2200, n)
    return pd.DataFrame({"person_id": np.arange(n), "landmark_days": 0, "outcome": "ihc_any",
                         "risk_score": score, "duration_days": np.minimum(failure, censor),
                         "event": (failure <= censor).astype(int), "eligible": True,
                         "event_after_censor": False, "exclusion_reason": "", "censor_reason": "last_contact"})


def test_raw_metrics_and_cox_use_full_population():
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    pop = simulated_audit()
    summary, aucs, counts = its.run_survival(pop, {"all": None}, horizons_days=(365, 730, 5000), n_bootstrap=12)
    row = summary.iloc[0]
    design = pop[["duration_days", "event"]].copy()
    design["risk_z"] = (pop.risk_score - pop.risk_score.mean()) / pop.risk_score.std(ddof=0)
    full = CoxPHFitter().fit(design, "duration_days", "event").summary.loc["risk_z"]
    assert row.n == len(pop) == counts.iloc[0].n
    assert row.hr_per_sd == pytest.approx(full["exp(coef)"])
    assert row.p_wald == pytest.approx(full["p"])
    assert row.significant and row.hr_lo > 1 and row.cox_converged
    assert row.raw_c == pytest.approx(concordance_index(pop.duration_days, -pop.risk_score, pop.event))
    assert row.raw_c > .65 and row.raw_c_lo <= row.raw_c_hi
    y = Surv.from_arrays(pop.event.astype(bool), pop.duration_days)
    expected = cumulative_dynamic_auc(y, y, pop.risk_score, np.array([365., 730.]))[0]
    np.testing.assert_allclose(aucs.raw_auc[:2], expected)
    assert pd.isna(aucs.iloc[2].raw_auc) and aucs.iloc[2].note
    assert aucs.iloc[0].auc_bootstrap_valid == 12


def test_sparse_constant_and_empty_populations_report_unavailable_estimates():
    pop = simulated_audit(30)
    pop["risk_score"] = 1.
    summary, aucs, counts = its.run_survival(pop, {"all": None, "empty": {999}}, n_bootstrap=0)
    row = summary.query("cohort == 'all'").iloc[0]
    assert row.raw_c == .5 and pd.isna(row.hr_per_sd) and pd.isna(row.significant)
    assert row.cox_note == "constant risk score"
    assert counts.query("cohort == 'empty'").iloc[0].n == 0
    pop["event"] = 0
    summary, _, _ = its.run_survival(pop, {"all": None}, n_bootstrap=0)
    assert pd.isna(summary.iloc[0].raw_c) and pd.isna(summary.iloc[0].significant)


def test_notebook_survival_cells_execute_and_export(tmp_path):
    """Execute the actual extension with small temporary inputs; no clinical data."""
    import nbformat
    n = 30
    local = followup(n)
    data_path = tmp_path / "longitudinal.csv"
    local.to_csv(data_path, index=False)
    scores = pd.DataFrame({"person_id": range(1, n + 1), "landmark_days": 0,
                           "risk_score": np.random.default_rng(5).normal(size=n)})
    spec = specimen_rows([(pid, 100 + pid * 40, "ne" if pid % 2 else "arlow") for pid in range(1, 22)])
    ns = dict(il=il, pd=pd, json=json, Path=Path, DATA_PATH=data_path, SCORES_PATH=data_path,
              SPECIMEN_PATH=data_path, LONG_PATH=data_path, OUT_DIR=tmp_path / "out", scores=scores,
              specimens=spec, LANDMARKS=(0,), COHORTS=("all",), members={"all": None},
              MIN_EVENTS=1, N_BOOTSTRAP=0, SEED=0, ONCOPANEL_ONLY=False)
    nb = nbformat.read(ROOT / "COMPASS/notebooks/manuscript/05_LR_for_IHC.ipynb", as_version=4)
    nbformat.validate(nb)
    ns["display"] = lambda *_: None
    # fmt is an existing helper defined in the LR results cell.
    helper = next(c.source for c in nb.cells if c.get("id") == "c11").split("idx = ")[0]
    exec(compile(helper, "fmt", "exec"), ns)
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
            if cell.id.startswith("tte_"):
                exec(compile(cell.source, cell.id, "exec"), ns)
    summary = pd.read_csv(ns["OUT_DIR"] / "tte_summary.csv")
    assert set(summary.outcome) == set(il.OUTCOMES)
    assert {"hr_per_sd", "p_wald", "significant", "raw_c"} <= set(summary)
    assert (ns["OUT_DIR"] / "tte_patient_audit.parquet").exists()
    meta = json.loads((ns["OUT_DIR"] / "tte_meta.json").read_text())
    assert "no split or CV" in meta["cox"]
    assert meta["oncopanel_only"] is False and meta["min_events"] == 1
    # The manuscript export must reject stale files, then publish aggregate checksums.
    ns["models"] = pd.DataFrame({"cohort": ["all"], "auc": [.7]})
    ns["meta"] = {"population": "every scored patient"}
    ns["models"].to_csv(ns["OUT_DIR"] / "lr_models.csv", index=False)
    (ns["OUT_DIR"] / "run_meta.json").write_text(json.dumps(ns["meta"]))
    export = next(c.source for c in nb.cells if c.id == "figure_export")
    exec(compile(export, "figure_export", "exec"), ns)
    manifest = json.loads((ns["OUT_DIR"] / "figure_manifest.json").read_text())
    assert len(manifest["files"]) == 7 and manifest["status"] == "complete"
    assert manifest["schema_version"] == 2
    assert "tte_mean_auc.csv" in {x["name"] for x in manifest["files"]}
    mean_auc = pd.read_csv(ns["OUT_DIR"] / "tte_mean_auc.csv")
    assert {"mean_auc", "mean_auc_lo", "mean_auc_hi", "note"} <= set(mean_auc)
    assert mean_auc[["outcome", "landmark_days", "n", "events"]].merge(
        summary[["outcome", "landmark_days", "n", "events"]], how="left", indicator=True)._merge.eq("both").all()
    assert all("patient" not in x["name"] and "predictions" not in x["name"] for x in manifest["files"])
    (ns["OUT_DIR"] / "lr_models.csv").write_text("stale\n")
    with pytest.raises(RuntimeError, match="differs from this kernel"):
        exec(compile(export, "figure_export", "exec"), ns)
