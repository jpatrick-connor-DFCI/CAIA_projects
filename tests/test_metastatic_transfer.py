"""Supplementary Figure S7 export (federated_models/metastatic_transfer.py), on synthetic inputs."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "COMPASS" / "federated_models", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("xgboost")
import metastatic_transfer as mt  # noqa: E402
import reviewer_v3 as v3  # noqa: E402
from survival_common import federated_endpoint_transfer as fet  # noqa: E402
from test_reviewer_v3 import _deephit_fixture  # noqa: E402


def _inputs():
    tf, local, bundle = _deephit_fixture()
    dynamic = fet.keep_training_arm(bundle, "dynamic")
    res = fet.evaluate_transfer(local, {"dh": dynamic}, endpoints=("nepc",), lab_mapping=tf.MAPPING,
                                horizons_days=(1000,), n_bootstrap=0, verbose=False)
    scores = res["scores"][res["scores"].config.eq("both")]
    # Two score families on the same frame: notebook 04's res["scores"] carries integer person ids.
    scores = pd.concat([scores.assign(model_family=f, risk_score=scores.risk_score * k)
                        for f, k in zip(mt.SCORE_FAMILIES, (1.0, -1.0))], ignore_index=True)
    ids = sorted(scores.person_id.astype(int).unique())
    members = {"Metastatic (LLM)": {str(i) for i in ids[:60]}, "Metastatic (ADT intent)": {str(i) for i in ids[::2]},
               mt.AT_LANDMARK: {0: {str(i) for i in ids[:4]}}}
    return tf, local, dynamic, res, scores, members


def test_run_reproduces_the_transfer_metrics_and_subsets_each_cohort():
    tf, local, dynamic, res, scores, members = _inputs()
    table = mt.run(scores, local, tf.MAPPING, dynamic, members, endpoints=("nepc",), landmarks=(0,),
                   min_events=3, n_bootstrap=20, seed=0)
    assert list(table.columns) == mt.COLUMNS and "person_id" not in table
    assert len(table) == len(mt.FAMILIES) * len(mt.COHORTS)
    assert set(table.model_family) == set(mt.FAMILIES) and list(table.cohort.unique()) == list(mt.COHORTS)
    full = table[table.cohort.eq(mt.FULL)].set_index("model_family")
    assert full.n.nunique() == 1 and full.n.iat[0] == scores.person_id.nunique()
    # The Full DeepHit row is notebook 04's Figure 5a estimate; the check finds it in the transfer metrics.
    check = mt.full_cohort_check(table, res["metrics"])
    assert check.model_family.tolist() == [mt.DEEPHIT_FAMILY] and check.agrees.all()
    assert not mt.full_cohort_check(table.assign(mean_auc=table.mean_auc - .1), res["metrics"]).agrees.any()
    # A cohort is a row subset with its own grid: the same as scoring that subset alone.
    frame = mt._score_frame(scores, "nepc", "xgboost_cox", 0)
    for cohort in ("Metastatic (LLM)", "Metastatic (ADT intent)"):
        row = table[table.cohort.eq(cohort) & table.model_family.eq("xgboost_cox")].iloc[0]
        expected, _ = v3.auc_curve(frame[frame.person_id.isin(members[cohort])])
        assert (row.n, row.events) == (expected["n"], expected["events"])
        assert row.mean_auc == pytest.approx(expected["mean_auc"], nan_ok=True)
    # Reversing a score reverses its discrimination.
    en = table[table.model_family.eq("elastic_net_cox")].set_index("cohort").mean_auc
    xgb = table[table.model_family.eq("xgboost_cox")].set_index("cohort").mean_auc
    assert en[mt.FULL] + xgb[mt.FULL] == pytest.approx(1.0, abs=1e-6)
    # Under the event floor a cell keeps counts only.
    small = table[table.cohort.eq(mt.AT_LANDMARK)]
    assert (small.n == 4).all() and small.mean_auc.isna().all()
    # Without a DeepHit bundle only the score families are evaluated.
    assert set(mt.run(scores, local, tf.MAPPING, None, members, endpoints=("nepc",), landmarks=(0,),
                      n_bootstrap=0).model_family) == set(mt.SCORE_FAMILIES)
    with pytest.raises(ValueError, match="Several"):
        mt.run(pd.concat([scores, scores]), local, tf.MAPPING, None, members, endpoints=("nepc",), landmarks=(0,))
    with pytest.raises(ValueError, match="No xgboost_cox"):
        mt.run(scores[scores.model_family.ne("xgboost_cox")], local, tf.MAPPING, None, members,
               endpoints=("nepc",), landmarks=(0,))


def test_cohort_members_reads_the_lists_and_dates_metastasis_at_each_landmark(tmp_path):
    ids = 1000 + np.arange(12)
    (tmp_path / "mrn_lists").mkdir()
    pd.DataFrame({"DFCI_MRN": ids[:5]}).to_csv(tmp_path / "mrn_lists/adt_metastatic_llm_mrns.csv", index=False)
    pd.DataFrame({"DFCI_MRN": ids[3:9]}).to_csv(tmp_path / "mrn_lists/adt_metastatic_adt_mrns.csv", index=False)
    local = pd.DataFrame({"DFCI_MRN": np.repeat(ids, 2), "TREATMENT_ANCHOR_DATE": "2018-01-01"})
    met = pd.to_datetime(np.where(ids < 1003, "2017-06-01", np.where(ids < 1006, "2018-03-01", None)))
    mcrpc = pd.DataFrame({"DFCI_MRN": ids, "is_mcrpc": False, "mcrpc_date": pd.NaT, "met_date": met})
    avpc = pd.DataFrame({"DFCI_MRN": ids, "is_metastatic": ids < 1006})
    members = mt.cohort_members(local, mcrpc, avpc, data_root=tmp_path)
    assert members["Metastatic (LLM)"] == {str(i) for i in ids[:5]}
    assert members["Metastatic (ADT intent)"] == {str(i) for i in ids[3:9]}
    # Metastasis dated before ADT counts at both landmarks; one dated two months in counts at day 180 only.
    assert members[mt.AT_LANDMARK] == {0: {"1000", "1001", "1002"}, 180: {str(i) for i in ids[:6]}}
    with pytest.raises(FileNotFoundError):
        mt.cohort_members(local, mcrpc, avpc, data_root=tmp_path / "absent")


def test_union_members_date_the_adt_evidence_and_nest_the_landmark_cohort(tmp_path):
    ids = 1000 + np.arange(8)
    (tmp_path / "mrn_lists").mkdir()
    # 1003: taxane before ADT; 1004: on day 180; 1005: on day 181; 1006: never. 9999 is outside the cohort.
    pd.DataFrame({"DFCI_MRN": [1003, 1004, 1005, 1006, 9999], "FIRST_DEFINITIVE_ESCALATION_DATE": [
        "2017-12-01", "2018-06-30 08:00:00", "2018-07-01", None, "2017-01-01"]}).to_csv(
        tmp_path / "mrn_lists/adt_intent_labels_model_cohort.csv", index=False)
    local = pd.DataFrame({"DFCI_MRN": np.repeat(ids, 2), "TREATMENT_ANCHOR_DATE": "2018-01-01"})
    members = {"Metastatic (LLM)": {"1000"}, "Metastatic (ADT intent)": {"1005", "1006"},
               mt.AT_LANDMARK: {0: {"1000"}, 180: {"1000", "1001"}}}
    before = {day: set(who) for day, who in members[mt.AT_LANDMARK].items()}
    union = mt.union_members(local, members, data_root=tmp_path)
    assert union[mt.AT_LANDMARK] == {0: {"1000", "1003"}, 180: {"1000", "1001", "1003", "1004"}}
    assert union[mt.ANY] == {"1000", "1001", "1003", "1004", "1005", "1006"}
    assert members[mt.AT_LANDMARK] == before


def test_union_run_and_export_leave_the_original_cohorts_alone(tmp_path):
    tf, local, _, _, scores, members = _inputs()
    union = {mt.ANY: members["Metastatic (LLM)"] | members["Metastatic (ADT intent)"],
             mt.AT_LANDMARK: {0: members["Metastatic (LLM)"]}}
    kwargs = dict(endpoints=("nepc",), landmarks=(0,), min_events=3, n_bootstrap=0)
    old = mt.run(scores, local, tf.MAPPING, None, members, **kwargs)
    new = mt.run(scores, local, tf.MAPPING, None, union, cohorts=mt.UNION_COHORTS, **kwargs)
    assert list(old.cohort.unique()) == list(mt.COHORTS) and list(new.cohort.unique()) == list(mt.UNION_COHORTS)
    pick = lambda d, c: d[d.cohort.eq(c)].drop(columns="cohort").reset_index(drop=True)
    pd.testing.assert_frame_equal(pick(old, mt.FULL), pick(new, mt.FULL))
    pd.testing.assert_frame_equal(pick(old, "Metastatic (LLM)"), pick(new, mt.AT_LANDMARK))

    full = _complete_table()
    table = pd.concat([full[full.cohort.eq(mt.FULL)].assign(cohort=c) for c in mt.UNION_COHORTS])
    saved = mt.export_union(tmp_path / "union", table, n_bootstrap=50, seed=0)
    assert saved["figure"] == "S7_metastatic_transfer_union" and saved["cohorts"] == list(mt.UNION_COHORTS)
    with pytest.raises(ValueError, match="Incomplete"):
        mt.export(tmp_path / "bad", table, n_bootstrap=50, seed=0)


def test_score_detail_pairs_each_metastatic_cohort_with_all_patients(tmp_path):
    tf, local, _, _, scores, members = _inputs()
    union = {mt.ANY: members["Metastatic (LLM)"] | members["Metastatic (ADT intent)"],
             mt.AT_LANDMARK: {0: members["Metastatic (LLM)"]}}
    kwargs = dict(endpoints=("nepc",), landmarks=(0,), min_events=3)
    detail = mt.score_detail(scores, union, n_bootstrap=30, seed=0, **kwargs)
    assert {k: list(v.columns) for k, v in detail.items()} == mt.DETAIL_COLUMNS
    table = mt.run(scores, local, tf.MAPPING, None, union, cohorts=mt.UNION_COHORTS, n_bootstrap=0, **kwargs)
    auc = table[table.model_family.eq(mt.DETAIL_FAMILY)].set_index("cohort")
    # The difference is the S7 table's metastatic row minus its Full row, in the same patients.
    diff = detail["difference"].set_index("cohort")
    assert list(diff.index) == [mt.ANY, mt.AT_LANDMARK]
    for cohort in diff.index:
        assert (diff.n[cohort], diff.events[cohort]) == (auc.n[cohort], auc.events[cohort])
        assert diff.difference[cohort] == pytest.approx(auc.mean_auc[cohort] - auc.mean_auc[mt.FULL])
    assert (diff.lower <= diff.upper).all() and diff.p_boot.between(0, 1).all()
    # Every patient is in one metastatic x event group; percentiles rise.
    dist = detail["distribution"]
    assert dist.n.sum() == auc.n[mt.FULL] and dist[dist.event.eq(1)].n.sum() == auc.events[mt.FULL]
    assert list(dist.group.unique()) == [mt.NOT_AT_LANDMARK, mt.AT_LANDMARK]
    shown = dist.dropna(subset=["p50"])
    assert len(shown) and (np.diff(shown[[f"p{q:02d}" for q in mt.PERCENTILES]].to_numpy(), axis=1) >= 0).all()
    # Unadjusted, all patients: the hazard ratio per SD of the score.
    hazard = detail["hazard"]
    frame = mt._score_frame(scores, "nepc", mt.DETAIL_FAMILY, 0)
    full = hazard[hazard.cohort.eq(mt.FULL) & hazard.adjusted_for.eq("none")].iloc[0]
    assert full.hazard_ratio == pytest.approx(fet.cox_slope(frame.duration_days, frame.event, frame.risk_score)["hr_per_sd"])
    assert list(hazard.adjusted_for) == [mt.ADJUSTED, "none", "none", "none"] and hazard.n.iloc[0] == full.n
    # Under the event floor a cell keeps counts only.
    few = mt.score_detail(scores, {**union, mt.AT_LANDMARK: {0: set(sorted(union[mt.ANY])[:4])}}, n_bootstrap=0, **kwargs)
    small = few["difference"].set_index("cohort").loc[mt.AT_LANDMARK]
    assert small.n == 4 and np.isnan(small.difference)

    full_table = _complete_table()
    union_table = pd.concat([full_table[full_table.cohort.eq(mt.FULL)].assign(cohort=c) for c in mt.UNION_COHORTS])
    saved = mt.export_union(tmp_path / "union", union_table, n_bootstrap=30, seed=0, extra=detail)
    assert [f["name"] for f in saved["files"]] == [mt.TABLE_FILE, *mt.DETAIL_FILES.values()]
    assert list(pd.read_csv(tmp_path / "union" / mt.DETAIL_FILES["hazard"]).columns) == mt.DETAIL_COLUMNS["hazard"]


def _complete_table():
    rows = [dict(model_family=f, landmark_days=lm, endpoint=e, cohort=c, n=100, events=20, mean_auc=.7, lower=.6,
                 upper=.8, uno_c=.7)
            for f in mt.FAMILIES for lm in mt.LANDMARKS for e in mt.ENDPOINTS for c in mt.COHORTS]
    return pd.DataFrame(rows, columns=mt.COLUMNS)


def test_export_writes_the_table_then_a_manifest_the_renderer_accepts(tmp_path):
    table = _complete_table()
    manifest = mt.export(tmp_path / "out", table, n_bootstrap=50, seed=0, data="synthetic")
    saved = json.loads((tmp_path / "out" / "figure_manifest.json").read_text())
    assert saved == manifest
    assert saved["schema_version"] == 1 and saved["status"] == "complete" and saved["figure"] == "S7_metastatic_transfer"
    assert saved["landmarks"] == [0, 180] and saved["config"] == "both"
    assert (saved["n_bootstrap"], saved["min_events"]) == (50, 10) and saved["cohorts"] == list(mt.COHORTS)
    path = tmp_path / "out" / mt.TABLE_FILE
    assert saved["files"] == [{"name": mt.TABLE_FILE, "md5": hashlib.md5(path.read_bytes()).hexdigest()}]
    assert len(pd.read_csv(path)) == 72
    # A missing or repeated cell is refused before anything is written.
    for bad in (table[table.model_family.ne(mt.DEEPHIT_FAMILY)], pd.concat([table, table.head(1)])):
        with pytest.raises(ValueError, match="Incomplete or duplicated"):
            mt.export(tmp_path / "bad", bad, n_bootstrap=50, seed=0)
    assert not (tmp_path / "bad").exists()


def test_no_manuscript_figure_reads_the_testing_notebooks():
    """S7 is exported by manuscript notebook 04; the R pipeline has no path into reviewer_v3 outputs."""
    nb = json.loads((ROOT / "COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell = next(s for s in code if "mt.run(" in s)
    assert 'mt.run(res["scores"], local, lab_mapping, bundles[DEEPHIT_STEM]' in cell
    assert "n_bootstrap=mt.N_BOOTSTRAP" in cell and "mt.export(METASTATIC_TRANSFER_OUT" in cell
    assert mt.N_BOOTSTRAP == 1000 and mt.MIN_EVENTS == 10
    run_r = (ROOT / "COMPASS/figures/figure_run.R").read_text()
    assert f'file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"{mt.OUTPUT_SUBDIR}")' in run_r
    supplements = (ROOT / "COMPASS/figures/reviewer_supplements.R").read_text()
    assert f'figure="{mt.FIGURE}"' in supplements and f'files="{mt.TABLE_FILE}"' in supplements
    for path in sorted((ROOT / "COMPASS/figures").glob("*.R")) + sorted((ROOT / "COMPASS/notebooks/figures").glob("*.R")):
        text = path.read_text()
        assert "reviewer_v3" not in text and "REVIEWER_V3" not in text, path.name
    assert "reviewer_supplement_input" not in supplements and 'stop(spec$figure," has no input()' in supplements
