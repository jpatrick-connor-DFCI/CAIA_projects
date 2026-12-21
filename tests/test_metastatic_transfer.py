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
    # The testing notebook no longer exports S7.
    testing = (ROOT / "COMPASS/notebooks/testing/reviewer_v3_testing.ipynb").read_text()
    assert "S7_metastatic_transfer" not in testing
