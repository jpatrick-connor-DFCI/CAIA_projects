"""Candidate Figure 6: synthetic pathology and score data only."""
import json
import os
from pathlib import Path
import sys
import types

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy import stats
from sklearn.metrics import roc_auc_score

from COMPASS.text_interpretability import figure6 as f
from COMPASS.text_interpretability import figure6_survival as fs

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "COMPASS/notebooks/manuscript/05_NE_specificity.ipynb"


def raw_scores(n=20, landmarks=(0, 180)):
    return pd.DataFrame([dict(person_id=100001 + i, landmark_days=lm, risk_score=float(i),
                              endpoint="platinum", model_family="xgboost_cox", config="both")
                         for lm in landmarks for i in range(n)])


def note(patient, day, text, rid="report", proc="Surgical pathology"):
    date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=day) if day is not None else pd.NaT
    return dict(DFCI_MRN=patient, RPT_ID=rid, EVENT_DATE=date, PROC_DESC=proc, RPT_TEXT=text)


def parse(text):
    return f.part_findings(text, text)


def test_cohort_uses_all_scores_and_fixed_quintile_cutoffs():
    raw = raw_scores()
    # Same frozen scores can have different endpoint populations; never concatenate them.
    extra = raw.assign(endpoint="nepc", risk_score=999.)
    scores, counts = f.prepare_scores(pd.concat([raw, extra], ignore_index=True))
    assert len(scores) == 40
    assert counts.n_scored.tolist() == [20, 20]
    assert counts.n_top.tolist() == counts.n_bottom.tolist() == [4, 4]
    assert scores.groupby("landmark_days").risk_z.std(ddof=0).to_numpy() == pytest.approx([1., 1.])
    assert scores.groupby("landmark_days").risk_z.mean().abs().max() < 1e-10
    assert set(scores.risk_group) == {"top", "bottom", "middle"}
    with pytest.raises(ValueError, match="Duplicate"):
        f.prepare_scores(pd.concat([raw, raw.iloc[[0]]]))
    raw.loc[0, "risk_score"] = np.nan
    s, c = f.prepare_scores(raw)
    assert c.n_invalid_score.tolist() == [1, 0]
    assert len(s) == 39
    s, c = f.prepare_scores(raw_scores().assign(risk_score=1.))
    assert s.risk_group.eq("middle").all()
    assert c.tail_note.str.contains("coincide").all()


def test_marker_rules_and_desktop_regressions():
    x = parse("Prostatic adenocarcinoma. AR is negative. NKX3.1 is positive.")
    assert x["ar_neg"] and not x["pr_neg"] and x["ihc_tested"]
    x = parse("Prostatic carcinoma. AR is weakly positive. NKX3.1 is negative. Synaptophysin is focally positive.")
    assert x["ar_weak"] and x["pr_neg"] and x["full_panel"] and x["ne_ihc_and_loss_same_part"]
    assert x["ne_stain_focal"] and not x["ne_stain_pos"]
    x = parse("Prostatic carcinoma. The tumor cells stain negatively for synaptophysin, chromogranin and INSM1. "
              "The previous biopsy showed positivity for INSM1.")
    assert x["ne_tested"] and not x["ne_stain_pos"] and not x["ne_stain_focal"]
    assert not x["m_insm1"]
    x = parse("Prostatic carcinoma with neuroendocrine features. Small cell carcinoma NOT present. Synaptophysin is positive.")
    assert not x["ne_morph"] and not x["ne_stain_pos"] and x["ne_stain_focal"]
    x = parse("Prostatic carcinoma. Equivocal: AR, NKX3.1, synaptophysin.")
    assert not x["ihc_tested"] and not x["ar_weak"] and not x["ne_stain_focal"]
    x = parse("Prostatic carcinoma. CD56 is positive. NSE is positive.")
    assert not x["ne_tested"] and not x["ihc_tested"]
    x = parse("Prostatic carcinoma. NKX3.1 is negative. PSA is positive.")
    assert x["pr_discordant"] and not x["pr_neg"] and not x["pr_weak"]


def test_origin_technical_and_part_safeguards():
    assert parse("Metastatic urothelial carcinoma. GATA3 is positive. NKX3.1 is negative.") is None
    assert parse("Benign tissue. No carcinoma identified. NKX3.1 is negative.") is None
    x = parse("Prostatic carcinoma. AR is negative. NKX3.1 is negative. Synaptophysin is positive. "
              "Decalcification may affect immunoreactivity.")
    assert x["ihc_tested"] and x["ne_stain_pos"]
    assert not x["ar_neg"] and not x["pr_neg"] and not x["m_nkx_neg"]
    assert x["m_nkx_neg_tested"]
    text = ("A. PROSTATE BIOPSY:\nProstatic carcinoma. AR is negative. NKX3.1 is negative.\n"
            "B. LYMPH NODE:\nProstatic small cell carcinoma. Synaptophysin is positive.")
    anchors = pd.Series({100001: pd.Timestamp("2020-01-01")})
    reports, parts = f.classify_reports(pd.DataFrame([note(100001, 200, text)]), anchors)
    assert len(parts) == 2
    assert not reports.full_panel.any() and not reports.ne_ihc_and_loss_same_part.any()
    assert reports.ne_stain_pos.all() and reports.ar_neg.all()
    # Other-primary text elsewhere must not suppress a distinct prostate part.
    text += "\nC. COLON BIOPSY:\nInvasive neuroendocrine carcinoma of colonic origin."
    reports, parts = f.classify_reports(pd.DataFrame([note(100001, 200, text)]), anchors)
    assert reports.ne_stain_pos.all()


def test_shared_window_and_nested_outcomes_include_patients_without_reports():
    scores, _ = f.prepare_scores(raw_scores())
    anchors = pd.Series(pd.Timestamp("2020-01-01"), index=scores.DFCI_MRN.unique())
    ne = "Prostatic carcinoma. Synaptophysin is focally positive."
    notes = pd.DataFrame([
        note(100001, 0, ne, "day0"),
        note(100002, 180, ne, "day180"),
        note(100003, 181, ne, "day181"),
        note(100004, None, ne, "undated"),
        note(100005, 3650, ne, "cap"),
        note(100006, 3651, ne, "past-cap"),
        note(100007, 200, "Prostatic small cell carcinoma.", "morph"),
        note(100008, 200, ne, "genomics", "OncoPanel"),
        note(100009, 200, "Prostatic carcinoma. Synaptophysin is negative.", "negative"),
        note(100010, 200, "Prostatic carcinoma. Ki-67 is 90%.", "ki67"),
    ])
    reports, _ = f.classify_reports(pd.concat([notes, notes.iloc[[2]]]), anchors)
    assert len(reports) == len(notes)  # exact duplicate reports are not counted twice
    p = f.build_patient_frame(scores, reports)
    assert len(p) == 40
    d0 = p[p.landmark_days.eq(0)].set_index("DFCI_MRN")
    d180 = p[p.landmark_days.eq(180)].set_index("DFCI_MRN")
    assert not d0.loc[100001, "ne_ihc_positive"] and d0.loc[100001, "prior_ne_ihc_positive"]
    assert d0.loc[100002, "ne_ihc_positive"] and not d180.loc[100002, "ne_ihc_positive"]
    assert d180.loc[100002, "prior_ne_ihc_positive"]
    assert d180.loc[100003, "ne_ihc_positive"] and d180.loc[100005, "ne_ihc_positive"]
    assert d180.loc[100004, "undated_ne_ihc_positive"] and not d180.loc[100004, "ne_ihc_positive"]
    assert not d180.loc[100006, "ihc_tested"] and not d180.loc[100008, "ihc_tested"]
    assert d180.loc[100007, "ne_morph_only"] and not d180.loc[100007, "ne_ihc_positive"]
    assert d180.loc[100009, "ihc_tested"] and not d180.loc[100009, "ne_ihc_positive"]
    assert not d180.loc[100010, "ihc_tested"]  # standardized lineage-panel definition
    assert not d180.loc[100020, "ihc_tested"] and d180.loc[100020, "n_reports_in_window"] == 0
    assert (p.ne_ihc_positive <= p.ne_tested).all() and (p.ne_tested <= p.ihc_tested).all()


def test_manual_morphology_never_fabricates_positive_ihc(tmp_path):
    anchors = pd.Series({100001: pd.Timestamp("2020-01-01")})
    notes = pd.DataFrame([note(100001, 200, "Prostatic carcinoma.", "a"),
                          note(100001, 210, "Prostatic carcinoma. Synaptophysin is positive.", "b")])
    path = tmp_path / "overrides.csv"
    pd.DataFrame([dict(note_rpt_id="a", manual_status="lt", manual_lt_type="nepc"),
                  dict(note_rpt_id="b", manual_status="nlt", manual_lt_type="")]).to_csv(path, index=False)
    reports, parts = f.classify_reports(notes, anchors, overrides=f.load_overrides(path))
    assert reports.ne_morph.sum() == 1 and reports.ne_stain_pos.sum() == reports.ihc_tested.sum() == 0
    assert reports.excluded_reason.eq("reviewer_excluded_report").sum() == 1
    with pytest.raises(FileNotFoundError):
        f.load_overrides(tmp_path / "missing.csv")


def test_no_report_input_and_anchor_validation():
    scores, _ = f.prepare_scores(raw_scores())
    ids = scores.DFCI_MRN.unique()
    local = pd.DataFrame({"DFCI_MRN": ids, "TREATMENT_ANCHOR_DATE": "2020-01-01"})
    anchors = f.load_anchors(local, ids)
    empty = pd.DataFrame(columns=["DFCI_MRN", "EVENT_DATE", "RPT_TEXT"])
    reports, parts = f.classify_reports(empty, anchors)
    p = f.build_patient_frame(scores, reports)
    assert len(p) == 40 and not p.ihc_tested.any() and not p.ne_ihc_positive.any()
    assert parts.empty
    with pytest.raises(ValueError, match="lack a valid"):
        f.load_anchors(local.iloc[:-1], ids)
    with pytest.raises(ValueError, match="Conflicting"):
        f.load_anchors(pd.concat([local, local.iloc[[0]].assign(TREATMENT_ANCHOR_DATE="2020-02-01")]), ids)


def test_continuous_or_matches_known_binomial_model_and_sparse_results():
    # Exact counts from logit(p)=log(2)*z: p=(-1: 1/3, 0: 1/2, 1: 2/3).
    z = np.repeat([-1., 0., 1.], 60)
    y = np.r_[np.ones(20), np.zeros(40), np.ones(30), np.zeros(30), np.ones(40), np.zeros(20)]
    fit = f.fit_continuous(y, z)
    assert fit["converged"] and fit["odds_ratio"] == pytest.approx(2., rel=1e-6)
    se = np.sqrt(1 / (120 * 2 / 9))
    assert fit["se"] == pytest.approx(se, rel=1e-6)
    assert fit["or_low"] == pytest.approx(np.exp(np.log(2) - stats.norm.ppf(.975) * se))
    assert fit["p_lrt"] < .001
    for yy, zz in [(np.zeros(20), np.arange(20)), (np.r_[np.zeros(10), np.ones(10)], np.arange(20)),
                   (y, np.ones(len(y)))]:
        x = f.fit_continuous(yy, zz)
        assert not x["converged"] and np.isnan(x["odds_ratio"]) and x["fit_note"]


def test_associations_and_prediction_share_population_flags_and_cutoffs():
    raw = raw_scores(100, (0,))
    scores, _ = f.prepare_scores(raw, landmarks=(0,))
    anchors = pd.Series(pd.Timestamp("2020-01-01"), index=scores.DFCI_MRN)
    rng = np.random.default_rng(71)
    notes = []
    for r in scores.itertuples():
        if rng.random() < expit(r.risk_z):
            result = "positive" if rng.random() < expit(r.risk_z - 1) else "negative"
            pr = "negative" if rng.random() < expit(r.risk_z - .5) else "positive"
            ar = "weakly positive" if rng.random() < expit(r.risk_z - 1) else "positive"
            notes.append(note(r.DFCI_MRN, 200,
                              f"Prostatic carcinoma. Synaptophysin is {result}. NKX3.1 is {pr}. AR is {ar}.",
                              str(r.DFCI_MRN)))
    reports, _ = f.classify_reports(pd.DataFrame(notes), anchors)
    p = f.build_patient_frame(scores, reports)
    a = f.association_table(p)
    pred, curves, oof = f.prediction_tables(p, n_bootstrap=20, return_predictions=True)
    main = a[a.population.eq("all_scored")].set_index("outcome")
    assert main.n.eq(100).all() and main.high_N.eq(20).all() and main.low_N.eq(20).all()
    assert set(pred.outcome) == set(f.ROC_OUTCOMES) and set(curves.outcome) == set(f.ROC_OUTCOMES)
    for r in pred.itertuples():
        g = p if r.population == "all_scored" else p[p.ne_tested]
        matched = a[a.population.eq(r.population) & a.outcome.eq(r.outcome)].iloc[0]
        assert r.n == matched.n == len(g) and r.events == matched.events
        lp, fold, cv_note = f.oof_logistic(g[r.outcome].to_numpy(int), g.risk_z.to_numpy(float))
        assert not cv_note and r.n_folds == fold.max() + 1 == 5
        assert r.auc == pytest.approx(roc_auc_score(g[r.outcome], lp))
        assert 0 <= r.auc_low <= r.auc_high <= 1
        rows = oof[oof.population.eq(r.population) & oof.outcome.eq(r.outcome)]
        assert rows.DFCI_MRN.tolist() == g.DFCI_MRN.tolist()
        assert roc_auc_score(rows.event, rows.oof_probability) == pytest.approx(r.auc)
    conditioned = a[a.population.eq("ne_tested") & a.outcome.eq("ne_ihc_positive")].iloc[0]
    assert conditioned.high_N == (p.ne_tested & p.risk_group.eq("top")).sum()
    assert conditioned.odds_ratio == pytest.approx(f.fit_continuous(p[p.ne_tested].ne_ihc_positive, p[p.ne_tested].risk_z)["odds_ratio"])
    assert not curves.empty
    compiled = f.compiled_figure_data(a, pred, landmarks=(0,))
    assert len(compiled) == 4 and compiled.population.eq("all_scored").all()
    assert set(compiled.outcome) == set(f.PREDICTION_OUTCOMES)
    roc = compiled.outcome.isin(f.ROC_OUTCOMES)
    assert compiled.auc[roc].notna().all() and compiled.auc[~roc].isna().all()
    assert compiled.high_N.eq(20).all() and compiled.low_N.eq(20).all()
    bad = pred.copy()
    bad.loc[bad.population.eq("all_scored"), "events"] += 1
    with pytest.raises(ValueError, match="populations/events disagree"):
        f.compiled_figure_data(a, bad, landmarks=(0,))
    with pytest.raises(ValueError, match="Missing or duplicate"):
        f.compiled_figure_data(a, pred.iloc[1:], landmarks=(0,))


def test_tested_subset_restricts_cohort_keeps_score_scale_and_cutoffs():
    raw = raw_scores(300, (0,))
    scores, _ = f.prepare_scores(raw, landmarks=(0,))
    anchors = pd.Series(pd.Timestamp("2020-01-01"), index=scores.DFCI_MRN)
    rng = np.random.default_rng(5)
    notes = []
    for r in scores.itertuples():
        if rng.random() < expit(r.risk_z):          # higher scores are tested more often
            ne = "positive" if rng.random() < expit(.8 * r.risk_z - 1) else "negative"
            pr = "negative" if rng.random() < expit(.8 * r.risk_z - 1) else "positive"
            ar = "weakly positive" if rng.random() < expit(.8 * r.risk_z - 1) else "positive"
            # Every third tested patient has an NE stain only: tested, but not full panel.
            text = (f"Prostatic carcinoma. Synaptophysin is {ne}." if r.DFCI_MRN % 3 == 0 else
                    f"Prostatic carcinoma. Synaptophysin is {ne}. NKX3.1 is {pr}. AR is {ar}.")
            notes.append(note(r.DFCI_MRN, 200, text, str(r.DFCI_MRN)))
    reports, _ = f.classify_reports(pd.DataFrame(notes), anchors)
    p = f.build_patient_frame(scores, reports)
    a = f.association_table(p)
    assert 0 < p.full_panel.sum() < p.ihc_tested.sum() < len(p)
    for population in f.TESTED_POPULATIONS:
        g = p[p[population]]
        pred, curves, oof = f.prediction_tables(p, outcomes=f.TESTED_OUTCOMES, population=population,
                                                n_bootstrap=20, return_predictions=True)
        assert set(pred.population) == set(curves.population) == set(oof.population) == {population}
        assert pred.outcome.tolist() == list(f.TESTED_OUTCOMES)
        assert set(oof.DFCI_MRN) == set(g.DFCI_MRN)          # untested patients never enter the model
        compiled = f.compiled_figure_data(a, pred, landmarks=(0,), population=population,
                                          outcomes=f.TESTED_OUTCOMES, roc_outcomes=f.TESTED_OUTCOMES)
        assert compiled.outcome.tolist() == list(f.TESTED_OUTCOMES) and compiled.population.eq(population).all()
        assert compiled.auc.notna().all()
        for r in compiled.itertuples():
            assert r.n == len(g) and r.events == g[r.outcome].sum()
            # OR per SD of ALL scored patients; quintile cutoffs are the all-scored ones.
            assert r.odds_ratio == pytest.approx(f.fit_continuous(g[r.outcome], g.risk_z)["odds_ratio"])
            assert r.high_N == (g.risk_group.eq("top")).sum() and r.low_N == (g.risk_group.eq("bottom")).sum()
            assert r.high_n == (g.risk_group.eq("top") & g[r.outcome]).sum()
            lp, _, cv_note = f.oof_logistic(g[r.outcome].to_numpy(int), g.risk_z.to_numpy(float))
            assert not cv_note and r.auc == pytest.approx(roc_auc_score(g[r.outcome], lp))
    assert p.risk_z.std(ddof=0) == pytest.approx(1) and p[p.ihc_tested].risk_z.std(ddof=0) != pytest.approx(1)
    # The default call is unchanged, and a tested table cannot stand in for the all-scored figure.
    default, _ = f.prediction_tables(p, n_bootstrap=5)
    assert set(default.population) == {"all_scored", "ne_tested"} and set(default.outcome) == set(f.ROC_OUTCOMES)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        f.compiled_figure_data(a, pred, landmarks=(0,))
    with pytest.raises(ValueError, match="Unknown tested population"):
        f.prediction_tables(p, population="all_scored")
    caption = f.tested_figure_caption(population="full_panel")
    assert "among patients with a full lineage panel" in caption and "condition on testing" in caption
    assert "(B) NE-positive IHC, (C) prostate-lineage loss and (D) AR loss" in caption
    fig = f.plot_compiled_figure(a, pred, curves, landmarks=(0,), population="full_panel",
                                 outcomes=f.TESTED_OUTCOMES, roc_outcomes=f.TESTED_OUTCOMES)
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert {"B  Documented NE-positive IHC", "C  Prostate-lineage loss", "D  AR loss"} <= set(titles)
    assert not any("IHC testing" in t for t in titles)
    matplotlib.pyplot.close(fig)


def test_oof_logistic_folds_are_stratified_and_held_out():
    rng = np.random.default_rng(3)
    z = rng.normal(size=200)
    y = (rng.random(200) < expit(z - 1)).astype(int)
    lp, fold, note = f.oof_logistic(y, z, n_folds=5, seed=0)
    assert not note and np.isfinite(lp).all() and set(fold) == set(range(5))
    per_fold = pd.Series(y).groupby(fold).sum()
    assert per_fold.max() - per_fold.min() <= 1  # stratified by event status
    for k in range(5):  # each prediction comes from the fit without its own fold
        train = fold != k
        fit = f.fit_continuous(y[train], z[train], min_events=1)
        slope = np.log(fit["odds_ratio"])
        test = np.flatnonzero(fold == k)
        assert np.diff(lp[test])[0] / np.diff(z[test])[0] == pytest.approx(slope, rel=1e-4)
    # Same seed, same folds; separated training data suppresses every prediction.
    assert np.array_equal(f.oof_logistic(y, z, seed=0)[1], fold)
    sep = np.r_[np.zeros(20), np.ones(20)].astype(int)
    lp, _, note = f.oof_logistic(sep, np.arange(40.))
    assert np.isnan(lp).all() and "separated" in note
    lp, fold, note = f.oof_logistic(np.r_[1, np.zeros(9)].astype(int), np.arange(10.))
    assert np.isnan(lp).all() and (fold == -1).all() and "fewer than 2" in note


def test_notebook_executes_and_exports_candidate_without_phi_in_aggregates(tmp_path, monkeypatch):
    import nbformat
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    cp = types.SimpleNamespace(PROJECT_ROOT=ROOT, _PROFILE_OUTPUT_ROOT=str(tmp_path), _PROFILE_DATA_ROOT=str(tmp_path))
    monkeypatch.setitem(sys.modules, "compass_pipeline", cp)
    monkeypatch.delenv("COMPASS_RHINO_ROOT", raising=False)
    monkeypatch.delenv("PROFILE_PATHOLOGY_NOTES", raising=False)
    monkeypatch.delenv("PROFILE_CLINICAL_NOTES", raising=False)
    scores_dir = tmp_path / "rhino_data_v3/federated_transfer_adt_no_DFCI/all_models"
    scores_dir.mkdir(parents=True)
    raw_scores(40).to_csv(scores_dir / "transfer_scores.csv", index=False)
    pd.DataFrame({"DFCI_MRN": range(100001, 100041), "TREATMENT_ANCHOR_DATE": "2020-01-01",
                  "LAST_CONTACT_DATE": "2023-01-01", "DEATH": 0}).to_csv(tmp_path / "longitudinal_prediction_data_adt.csv", index=False)
    notes_dir = tmp_path / "CLINICAL_NOTES"
    notes_dir.mkdir()
    # Reports go to a permuted set of patients so testing is not separated by score (OOF LR needs overlap).
    notes = [note(100001 + (7 * i) % 40, 200,
                  "Prostatic carcinoma. Synaptophysin is " + ("positive." if i % 3 == 0 else "negative.")
                  + " NKX3.1 is " + ("negative." if i % 4 == 0 else "positive.")
                  + " AR is " + ("weakly positive." if i % 5 == 0 else "positive."), str(i)) for i in range(30)]
    pd.DataFrame(notes).to_parquet(notes_dir / "PATHOLOGY_NOTES.parquet", index=False)
    # Alterations: one OncoPanel report per patient, and notebook 04's sequencing-clock scores with the same calls.
    monkeypatch.syspath_prepend(str(ROOT / "COMPASS/federated_models"))
    import federated_clinical_comparison as fcc
    ids = np.arange(100001, 100041)
    calls = {g: np.isin(np.arange(40) % 7, hits).astype(int) for g, hits in (("TP53", (0, 3)), ("RB1", (0, 5)), ("PTEN", (3, 6)))}
    other = {f"OTHER{k}": (np.arange(40) % k == 0).astype(int) for k in (2, 3, 5)}   # counted in the adjustment
    pd.DataFrame({"DFCI_MRN": ids, "TEST_TYPE": "ONCOPANEL_CLINICAL", "REPORT_DT": "2020-02-01", "PANEL_VERSION": "3",
                  "SAMPLE_COLLECTION_DT": "2020-01-15", "SAMPLE_ACCESSION_NBR": [f"S{i}" for i in ids],
                  **{g + "_SNV": v for g, v in {**calls, **other}.items()}}).to_parquet(tmp_path / "somatic.parquet", index=False)
    pd.DataFrame({"FEATURE": [g + "_SNV" for g in [*calls, *other]]}).to_csv(tmp_path / "manifest.csv", index=False)
    monkeypatch.setattr(fcc.sg, "DEFAULT_SOMATIC_PATH", tmp_path / "somatic.parquet")
    monkeypatch.setattr(fcc.sg, "DEFAULT_SOMATIC_MANIFEST_PATH", tmp_path / "manifest.csv")
    km = raw_scores(40).drop(columns="config").assign(clock="sequencing")
    for g, v in calls.items():
        km[g + "_ANY"] = np.tile(v, 2)
    pd.concat([km, km.assign(clock="adt", TP53_ANY=np.nan)]).to_csv(scores_dir.parent / fcc.KM_PATIENTS_FILE, index=False)
    local = pd.read_csv(tmp_path / "longitudinal_prediction_data_adt.csv").assign(AGE_AT_TREATMENTSTART=70)
    local.to_csv(tmp_path / "longitudinal_prediction_data_adt.csv", index=False)
    env = {}
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        exec(compile(c.source, f"{NOTEBOOK}:{c.id}", "exec"), env)
        if c.id == "config":
            env["N_BOOTSTRAP"] = 10
            env["display"] = lambda *args: None
    out = env["OUTPUT_DIR"]
    assert (out / "figure6_compiled.pdf").exists()
    assert (out / "figure6_compiled.svg").exists()
    assert (out / "figure6_compiled.png").exists()
    assert len(list(out.glob("*.pdf"))) == 1
    compiled = pd.read_csv(out / "figure6_compiled_data.csv")
    assert len(compiled) == 8 and compiled.population.eq("all_scored").all()
    assert compiled.outcome.tolist() == ["ihc_tested"] * 2 + ["ne_ihc_positive"] * 2 + ["pr_loss"] * 2 + ["ar_loss"] * 2
    assert compiled.loc[compiled.outcome.eq("pr_loss"), "events"].tolist() == [8, 8]
    assert compiled.loc[compiled.outcome.eq("ar_loss"), "events"].tolist() == [6, 6]
    roc = compiled.outcome.isin(f.ROC_OUTCOMES)
    assert compiled.auc[roc].notna().all() and compiled.auc[~roc].isna().all()
    texts = [t.get_text() for ax in env["compiled_figure"].axes for t in ax.texts]
    assert {"OR (95% CI)", "P (LRT)", "Top 20% of scores", "Bottom 20%"} <= set(texts)
    titles = [ax.get_title(loc="left") for ax in env["compiled_figure"].axes]
    assert "B  Lineage-panel IHC testing" in titles and "C  Documented NE-positive IHC" in titles
    assert not any(t[:1] in "DEF" and t[1:3] == "  " for t in titles)
    assert not any(c.startswith("tte_") for c in compiled)
    assert not (out / "time_to_event_summary.csv").exists()
    oof = pd.read_parquet(out / "private/oof_predictions.parquet")
    assert set(oof.outcome) == set(f.ROC_OUTCOMES) and oof.cv_fold.ge(0).all()
    assert "independent of testing" in (out / "figure6_compiled_caption.txt").read_text()
    for path in out.glob("*.csv"):
        table = pd.read_csv(path)
        assert not {"DFCI_MRN", "person_id", "RPT_TEXT", "part_text", "marker_evidence"} & set(table)
    assert len(pd.read_parquet(out / "private/patients.parquet")) == 80
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["review_mode"] == "automatic-only" and meta["score_endpoint_population"] == "platinum"
    assert meta["analysis_sha256"] == f.sha256(f.__file__)
    assert meta["n_folds"] == 5 and meta["prediction_outcomes"] == list(f.ROC_OUTCOMES)
    assert "survival_sha256" not in meta and "time_to_event" not in meta
    assert not (out.parent / "lexicon_note_review").exists()
    # Figure 6 v2 (R group ihc_validation_v2): checksummed aggregate inputs, manifest written last.
    import hashlib
    manifest = json.loads((out / "figure_manifest.json").read_text())
    assert manifest["figure"] == "06_ihc_validation" and manifest["status"] == "complete"
    assert manifest["landmarks"] == [0, 180] and manifest["config"] == "both"
    assert "independent of testing" in manifest["caption"]
    assert [x["name"] for x in manifest["files"]] == list(f.FIGURE_V2_FILES)
    for x in manifest["files"]:
        assert x["md5"] == hashlib.md5((out / x["name"]).read_bytes()).hexdigest()
    # Alternate figure (R group ihc_validation_tested): tested patients only, in its own directory.
    tested_dir = out / "tested_subset"
    tested = pd.read_csv(tested_dir / "figure6_compiled_data.csv")
    assert len(tested) == 6 and tested.population.eq("ihc_tested").all() and tested.n.eq(30).all()
    assert tested.outcome.tolist() == ["ne_ihc_positive"] * 2 + ["pr_loss"] * 2 + ["ar_loss"] * 2
    assert tested.events.tolist() == [10, 10, 8, 8, 6, 6]
    assert tested.events.tolist() == compiled.set_index("outcome").loc[list(f.TESTED_OUTCOMES), "events"].tolist()
    tested_roc = pd.read_csv(tested_dir / "roc_points.csv")
    assert set(tested_roc.population) == {"ihc_tested"} and set(tested_roc.outcome) <= set(f.TESTED_OUTCOMES)
    assert [x.name for x in tested_dir.glob("*.pdf")] == ["figure6_tested.pdf"]
    assert not list(tested_dir.glob("*.png")) and not list(tested_dir.glob("*.svg"))
    tested_manifest = json.loads((tested_dir / "figure_manifest.json").read_text())
    assert tested_manifest["figure"] == f.TESTED_FIGURE == "06_ihc_validation_tested"
    assert tested_manifest["population"] == "ihc_tested" and tested_manifest["outcomes"] == list(f.TESTED_OUTCOMES)
    assert tested_manifest["landmarks"] == [0, 180] and tested_manifest["config"] == "both"
    assert "condition on testing" in tested_manifest["caption"]
    for x in tested_manifest["files"]:
        assert x["md5"] == hashlib.md5((tested_dir / x["name"]).read_bytes()).hexdigest()
    for path in tested_dir.glob("*.csv"):
        assert not {"DFCI_MRN", "person_id", "RPT_TEXT", "part_text", "marker_evidence"} & set(pd.read_csv(path))
    tested_oof = pd.read_parquet(tested_dir / "private/oof_predictions.parquet")
    assert set(tested_oof.population) == {"ihc_tested"} and tested_oof.DFCI_MRN.nunique() == 30
    # Alternative Figure 6 rows: tested-only NE positivity and alterations, aggregate only.
    from COMPASS.text_interpretability import ne_specificity as ns
    specificity = pd.read_csv(out / "ne_specificity" / ns.TABLE_FILE)
    assert specificity.columns.tolist() == ns.COLUMNS and len(specificity) == 20
    assert list(dict.fromkeys(zip(specificity.population, specificity.outcome))) == [
        *ns.IHC_ROWS, *(("sequenced", o) for o in ns.GENOMIC_ROWS)]
    ne = specificity[specificity.outcome.eq("ne_ihc_positive")].set_index("population")
    assert ne.n.loc["all_scored"].eq(40).all() and ne.n.loc[["ihc_tested", "ne_tested"]].eq(30).all()
    assert ne.events.eq(10).all()
    genes = specificity[specificity.clock.eq("sequencing") & specificity.landmark_days.eq(180)].set_index("outcome")
    both = sum(calls.values())
    assert genes.events.to_dict() == {**{g + "_ANY": v.sum() for g, v in calls.items()}, "two_of_three": (both >= 2).sum()}
    z = (np.arange(40) - 19.5) / np.arange(40).std()
    from COMPASS.text_interpretability.ihc_testing_bias import score_or
    direct = score_or(pd.DataFrame({"y": calls["TP53"], "risk_z": z, "other": np.log1p(sum(other.values()))}), "y", ["other"])
    assert genes.odds_ratio["TP53_ANY"] == pytest.approx(direct["odds_ratio"])
    assert genes.odds_ratio["TP53_ANY"] != pytest.approx(f.fit_continuous(calls["TP53"], z)["odds_ratio"])
    assert genes.adjusted_for.eq(ns.ADJUSTED_FOR).all() and specificity[specificity.clock.eq("adt")].adjusted_for.eq("none").all()
    saved = json.loads((out / "ne_specificity" / "figure_manifest.json").read_text())
    assert saved["figure"] == ns.FIGURE and saved["status"] == "complete"
    # The main figure's exports are untouched by the later sections.
    assert set(pd.read_csv(out / "roc_points.csv").population) <= {"all_scored", "ne_tested"}
    if os.environ.get("COMPASS_KEEP_FIGURE6_FIXTURE"):
        import shutil
        shutil.copytree(out, os.environ["COMPASS_KEEP_FIGURE6_FIXTURE"], ignore=shutil.ignore_patterns("private"), dirs_exist_ok=True)


def test_survival_clock_censoring_and_retained_prior_positives():
    scores, _ = f.prepare_scores(raw_scores())
    ids = scores.DFCI_MRN.unique()
    anchor = pd.Timestamp("2020-01-01")
    day = lambda d: anchor + pd.Timedelta(days=d)
    anchors = pd.Series(anchor, index=ids)
    ne = "Prostatic carcinoma. Synaptophysin is positive. NKX3.1 is negative. AR is weakly positive."
    notes = [note(pid, d, ne, f"r{i}") for i, (pid, d) in enumerate([
        (100001, 180), (100001, 190), (100002, 190), (100003, 188), (100004, 190),
        (100005, 200), (100006, 200), (100007, None), (100007, 200),
        (100009, 100), (100009, 200), (100010, 3651)])]
    reports, _ = f.classify_reports(pd.DataFrame(notes), anchors)
    patients = f.build_patient_frame(scores, reports)
    follow = pd.DataFrame({"DFCI_MRN": ids, "TREATMENT_ANCHOR_DATE": anchor,
                           "LAST_CONTACT_DATE": day(4000), "DEATH": 0, "t_death": np.nan, "DEATH_DATE": pd.NaT})
    follow.loc[follow.DFCI_MRN.eq(100002), "LAST_CONTACT_DATE"] = day(185)
    follow.loc[follow.DFCI_MRN.eq(100003), ["DEATH", "t_death", "DEATH_DATE"]] = [1, 190, day(185)]
    follow.loc[follow.DFCI_MRN.eq(100004), "LAST_CONTACT_DATE"] = day(190)
    follow.loc[follow.DFCI_MRN.eq(100005), "LAST_CONTACT_DATE"] = pd.NaT
    follow.loc[follow.DFCI_MRN.eq(100006), "LAST_CONTACT_DATE"] = day(180)
    followup = fs.load_followup(follow)
    audit = fs.build_survival_frame(patients, followup)
    for outcome in f.PREDICTION_OUTCOMES:
        p = audit[audit.landmark_days.eq(180) & audit.outcome.eq(outcome)].set_index("DFCI_MRN")
        assert len(p) == len(ids)
        assert p.loc[100001, "prior_event"] and p.loc[100001, "eligible"]
        assert p.loc[100001, "event"] == 1 and p.loc[100001, "duration_days"] == 10
        assert p.loc[100002, "event"] == 0 and p.loc[100002, "duration_days"] == 5 and p.loc[100002, "event_after_censor"]
        assert p.loc[100003, "censor_reason"] == "death" and p.loc[100003, "death_date_source"] == "DEATH_DATE"
        assert p.loc[100003, "event"] == 0 and p.loc[100003, "duration_days"] == 5
        assert p.loc[100004, "event"] == 1  # event wins censor-day tie
        assert p.loc[100005, "exclusion_reason"] == "missing_followup"
        assert p.loc[100006, "exclusion_reason"] == "no_followup_after_landmark"
        assert p.loc[100007, "exclusion_reason"] == "undated_event"
        assert p.loc[100008, "eligible"] and p.loc[100008, "event"] == 0
        assert p.loc[100008, "duration_days"] == 3470  # cap is ADT +3650, not landmark +3650
        assert p.loc[100009, "prior_event"] and p.loc[100009, "event"] == 1
        assert p.loc[100010, "event"] == 0


def test_loss_event_dates_are_outcome_specific_and_include_weak_staining():
    scores, _ = f.prepare_scores(raw_scores())
    anchor = pd.Timestamp("2020-01-01")
    anchors = pd.Series(anchor, index=scores.DFCI_MRN.unique())
    notes = [
        note(100001, 180, "Prostatic carcinoma. NKX3.1 is negative. AR is positive.", "prior-pr"),
        note(100001, 190, "Prostatic carcinoma. NKX3.1 is positive. AR is weakly positive.", "future-ar"),
        note(100001, 210, "Prostatic carcinoma. NKX3.1 is weakly positive. AR is positive.", "future-pr"),
        note(100001, 220, "Prostatic carcinoma. NKX3.1 is negative. AR is negative.", "later-loss"),
        note(100002, None, "Prostatic carcinoma. NKX3.1 is negative. AR is positive.", "undated-pr"),
    ]
    reports, _ = f.classify_reports(pd.DataFrame(notes), anchors)
    patients = f.build_patient_frame(scores, reports)
    follow = fs.load_followup(pd.DataFrame({"DFCI_MRN": anchors.index, "TREATMENT_ANCHOR_DATE": anchor,
                                          "LAST_CONTACT_DATE": anchor + pd.Timedelta(days=500), "DEATH": 0}))
    audit = fs.build_survival_frame(patients, follow)
    p = audit[audit.landmark_days.eq(180)].set_index(["DFCI_MRN", "outcome"])
    assert p.loc[(100001, "pr_loss"), "prior_event"]
    assert not p.loc[(100001, "ar_loss"), "prior_event"]
    assert p.loc[(100001, "pr_loss"), "duration_days"] == 30
    assert p.loc[(100001, "ar_loss"), "duration_days"] == 10
    assert p.loc[(100002, "pr_loss"), "exclusion_reason"] == "undated_event"
    assert p.loc[(100002, "ar_loss"), "eligible"] and p.loc[(100002, "ar_loss"), "event"] == 0


def test_followup_death_sources_and_invalid_data():
    raw = pd.DataFrame({"DFCI_MRN": [1, 2, 3], "TREATMENT_ANCHOR_DATE": "2020-01-01",
                        "LAST_CONTACT_DATE": "2021-01-01", "DEATH": [1, 1, 0], "t_death": [100., np.nan, 50.]})
    fup = fs.load_followup(raw).set_index("DFCI_MRN")
    assert fup.loc[1, "death_date_source"] == "t_death"
    assert fup.loc[2, "death_date_source"] == "last_contact_fallback"
    assert pd.isna(fup.loc[3, "death_date"])
    with pytest.raises(ValueError, match="Conflicting"):
        fs.load_followup(pd.concat([raw, raw.iloc[[0]].assign(LAST_CONTACT_DATE="2022-01-01")]))
    with pytest.raises(ValueError, match="Unparseable"):
        fs.load_followup(raw.assign(LAST_CONTACT_DATE="not a date"))
    with pytest.raises(ValueError, match="DEATH indicator"):
        fs.load_followup(raw.assign(DEATH=np.nan))


def test_survival_recovers_score_association_and_raw_score_discrimination():
    rng = np.random.default_rng(74)
    score = rng.normal(size=700)
    z = (score - score.mean()) / score.std()
    event_time = rng.exponential(300 / np.exp(.7 * z))
    censor = rng.uniform(100, 900, len(z))
    audit = pd.DataFrame({"landmark_days": 0, "outcome": "ihc_tested", "eligible": True,
                          "duration_days": np.minimum(event_time, censor), "event": (event_time <= censor).astype(int),
                          "risk_score": score, "risk_z": z, "prior_event": False, "event_after_censor": False,
                          "censor_reason": "last_contact", "exclusion_reason": ""})
    result = fs.survival_summary(audit, n_bootstrap=20).iloc[0]
    assert result.cox_converged and 1.6 < result.hr_per_sd < 2.5
    assert result.hr_low < np.exp(.7) < result.hr_high and result.p_lrt < .001
    assert .6 < result.c_index < .8 and result.c_low <= result.c_index <= result.c_high
    assert result.n_bootstrap_valid == 20
    sparse = fs.survival_summary(audit.assign(event=0), n_bootstrap=0).iloc[0]
    assert not sparse.cox_converged and np.isnan(sparse.c_index)
    constant = fs.survival_summary(audit.assign(risk_score=0., risk_z=0.), n_bootstrap=0).iloc[0]
    assert not constant.cox_converged and constant.c_index == .5
