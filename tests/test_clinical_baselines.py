"""Transferred XGBoost score vs endpoint-trained Gleason / TSG-count baselines (Supplementary Figure S9)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "COMPASS" / "federated_models"))

import clinical_baselines as cb  # noqa: E402
from survival_common import federated_endpoint_transfer as fet  # noqa: E402


def _inputs(n=240, seed=3, nepc_events=None):
    """Scores on both clocks plus the clinical frames notebook 04 holds (patients out of ID order)."""
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.arange(7000, 7000 + n))
    risk = rng.normal(size=n)
    gleason = np.clip(np.round(8 + risk + rng.normal(scale=.8, size=n)), 6, 10)
    tsg = (rng.random((n, 3)) < 1 / (1 + np.exp(-(risk[:, None] - .5)))).astype(float)
    sequenced = np.arange(n) % 3 != 0
    has_gleason = np.arange(n) % 5 != 0

    def scores(members, shift):
        rows = []
        for endpoint, strength in (("platinum", 1.0), ("nepc_t1_t2_t3", .9), ("avpc", .8)):
            for landmark in cb.LANDMARKS:
                t = rng.exponential(1500 * np.exp(-strength * risk)) + 5
                c = rng.uniform(300, 3000, size=n)
                event = (t <= c).astype(int)
                if endpoint == "nepc_t1_t2_t3" and nepc_events is not None:
                    event[:] = 0
                    event[np.flatnonzero(members)[:nepc_events]] = 1
                outcome = dict(person_id=ids, endpoint=endpoint, landmark_days=landmark,
                               duration_days=np.minimum(t, c), event=event)
                for bundle, family in (("fed_xgb", "xgboost_cox"), ("fed_en", "elastic_net_cox")):
                    for config, noise in (("both", .8), ("baseline", 5.0)):
                        rows.append(pd.DataFrame({**outcome, "bundle": bundle, "model_family": family, "config": config,
                                                  "risk_score": risk + shift + rng.normal(scale=noise, size=n)})[members])
        return pd.concat(rows, ignore_index=True)

    def clinical(seq):
        frames = []
        for landmark in cb.LANDMARKS:
            frames.append(pd.DataFrame({
                "person_id": ids, "landmark_days": landmark, "AGE": 68 + 5 * rng.normal(size=n) + (1.0 if seq else 0),
                "GLEASON_SCORE": np.where(has_gleason, gleason, np.nan),
                "HAS_SEQUENCING": np.where(sequenced, True, np.nan) if seq else np.nan,
                "TP53_ANY": np.where(sequenced, tsg[:, 0], np.nan) if seq else np.nan,
                "PTEN_ANY": np.where(sequenced, tsg[:, 1], np.nan) if seq else np.nan,
                "RB1_ANY": np.where(sequenced, tsg[:, 2], np.nan) if seq else np.nan,
                "SOMATIC_N_GENES_ALTERED": np.nan,
            }))
        out = pd.concat(frames, ignore_index=True)
        return out[np.tile(sequenced, len(cb.LANDMARKS))] if seq else out

    return scores(np.ones(n, bool), 0.0), scores(sequenced, 0.3), clinical(False), clinical(True)


def test_table_has_every_cell_and_the_differences_its_rows_imply():
    adt, seq, clin, clin_seq = _inputs()
    table = cb.run(adt, seq, clin, clin_seq, n_bootstrap=40, seed=0)
    assert list(table.columns) == cb.COLUMNS
    assert len(table) == len(cb.SETS) * len(cb.ENDPOINTS) * len(cb.LANDMARKS) * len(cb.MODELS)
    assert not table.duplicated(["analysis_set", "endpoint", "landmark_days", "model"]).any()
    assert set(table.loc[table.analysis_set.eq("gleason"), "label"]) == {
        "COMPASS XGBoost", "Age + Gleason", "Age + Gleason + COMPASS"}
    assert set(table.loc[table.analysis_set.eq("somatic"), "label"]) == {
        "COMPASS XGBoost", "Age + TSG count", "Age + TSG count + COMPASS"}
    assert table.groupby("analysis_set").clock.agg(lambda x: x.unique().tolist()).to_dict() == {
        "gleason": ["adt"], "somatic": ["sequencing"]}
    wide = table.pivot(index=["analysis_set", "endpoint", "landmark_days"], columns="model")
    # One cohort per cell, and deltas / gains are differences of the mean AUC(t) rows.
    assert (wide["n"].nunique(axis=1) == 1).all() and (wide["events"].nunique(axis=1) == 1).all()
    auc = wide["mean_auc"]
    assert np.allclose(wide["delta"]["baseline"], auc["compass"] - auc["baseline"])
    assert np.allclose(wide["delta"]["combined"], auc["compass"] - auc["combined"])
    assert np.allclose(wide["gain_over_baseline"]["combined"], auc["combined"] - auc["baseline"])
    assert wide["delta"]["compass"].isna().all() and wide["gain_over_baseline"][["compass", "baseline"]].isna().all().all()
    assert (table.lower <= table.upper).all() and table.p_boot.dropna().between(0, 1).all()
    assert (table.dropna(subset=["delta"]).delta_lower <= table.dropna(subset=["delta"]).delta_upper).all()
    assert table.note.isna().all()


def test_sets_restrict_to_valid_gleason_and_use_each_clock():
    adt, seq, clin, clin_seq = _inputs()
    clin.loc[clin.person_id.eq(7001), "GLEASON_SCORE"] = 0        # invalid, like a missing score
    clin.loc[clin.person_id.eq(7002), "GLEASON_SCORE"] = 7.5
    g = cb.analysis_frame("gleason", adt, clin, "avpc", 180)
    expected = clin[clin.landmark_days.eq(180) & clin.GLEASON_SCORE.between(2, 10)
                    & clin.GLEASON_SCORE.eq(np.floor(clin.GLEASON_SCORE))]
    assert set(g.index) == set(expected.person_id) and not {7001, 7002} & set(g.index)
    assert list(g.columns) == ["event", "duration_days", "compass", "age", "gleason"]
    # Rows keep the order of the scores (it fixes the folds), not ID order.
    rows = adt[adt.endpoint.eq("avpc") & adt.landmark_days.eq(180) & adt.model_family.eq("xgboost_cox")
               & adt.config.eq("both")]
    assert list(g.index) == [i for i in rows.person_id if i in set(g.index)]
    assert not g.index.is_monotonic_increasing
    assert np.array_equal(g.compass.to_numpy(), rows.set_index("person_id").risk_score.loc[g.index].to_numpy())

    s = cb.analysis_frame("somatic", seq, clin_seq, "platinum", 0)
    c = clin_seq[clin_seq.landmark_days.eq(0)].set_index("person_id").loc[s.index]
    assert len(s) == seq[seq.endpoint.eq("platinum") & seq.landmark_days.eq(0)].person_id.nunique()
    assert np.array_equal(s.tsg_count.to_numpy(), c[["TP53_ANY", "PTEN_ANY", "RB1_ANY"]].sum(axis=1).to_numpy())
    assert np.allclose(s.age, c.AGE) and s.tsg_count.between(0, 3).all()
    # ADT-clock scores have no specimen: the somatic set refuses them instead of scoring unsequenced patients.
    with pytest.raises(ValueError, match="no specimen"):
        cb.analysis_frame("somatic", adt, clin, "platinum", 0)
    with pytest.raises(ValueError, match="one xgboost_cox model"):
        cb.analysis_frame("gleason", pd.concat([adt, adt.assign(bundle="copy")]), clin, "platinum", 0)


def test_local_models_are_out_of_fold_and_the_score_row_is_the_frozen_score():
    adt, seq, clin, clin_seq = _inputs()
    d = cb.analysis_frame("gleason", adt, clin, "platinum", 0)
    pred = cb.out_of_fold_score(d, ["age", "gleason"], seed=0)
    assert pred.notna().all()
    # Changing one patient's time (event unchanged, so folds are unchanged) never moves that patient's own score.
    moved = d.copy()
    moved.iloc[0, moved.columns.get_loc("duration_days")] = 1.0
    pred2 = cb.out_of_fold_score(moved, ["age", "gleason"], seed=0)
    assert pred2.iloc[0] == pred.iloc[0] and not np.allclose(pred2, pred)

    rows = {r["model"]: r for r in cb.compare_cell(d, ("age", "gleason"), n_bootstrap=0)}
    t, e = d.duration_days.to_numpy(float), d.event.to_numpy(int)
    grid = fet.auc_horizon_grid(t, e)
    assert rows["compass"]["mean_auc"] == fet.mean_auc(t, e, d.compass.to_numpy(float), grid)
    assert rows["baseline"]["mean_auc"] == fet.mean_auc(t, e, pred.to_numpy(float), grid)
    combined = cb.out_of_fold_score(d, ["age", "gleason", "compass"], seed=0)
    assert rows["combined"]["mean_auc"] == fet.mean_auc(t, e, combined.to_numpy(float), grid)
    assert "lower" not in rows["compass"]      # no bootstrap requested


def test_sparse_nepc_cells_are_scored_including_paired_gains():
    adt, seq, clin, clin_seq = _inputs(nepc_events=9)
    table = cb.run(adt, seq, clin, clin_seq, n_bootstrap=20, seed=0)
    low = table[table.endpoint.eq("nepc_t1_t2_t3")]
    assert len(low) == 2 * 2 * 3 and low.mean_auc.notna().all()
    assert low.loc[low.model.eq("combined"), "gain_over_baseline"].notna().all()
    assert low[["lower", "upper"]].notna().all().all()
    assert (low.events <= 9).all() and (low.n > 0).all()
    assert table[~table.endpoint.eq("nepc_t1_t2_t3")].mean_auc.notna().all()


def test_no_events_retains_counts_without_an_auc():
    adt, _, clin, _ = _inputs(nepc_events=0)
    d = cb.analysis_frame("gleason", adt, clin, "nepc_t1_t2_t3", 0)
    rows = cb.compare_cell(d, ("age", "gleason"))
    assert len(rows) == 3
    assert all(r["events"] == 0 and r["note"] == "no events" and "mean_auc" not in r for r in rows)


def test_export_writes_the_table_then_a_manifest_the_renderer_accepts(tmp_path):
    adt, seq, clin, clin_seq = _inputs()
    table = cb.run(adt, seq, clin, clin_seq, n_bootstrap=20, seed=0)
    manifest = cb.export(tmp_path / "out", table, n_bootstrap=20, seed=0, data="synthetic")
    saved = json.loads((tmp_path / "out" / "figure_manifest.json").read_text())
    assert saved == manifest
    assert saved["schema_version"] == 1 and saved["status"] == "complete" and saved["figure"] == "S9_clinical_baselines"
    assert saved["landmarks"] == [0, 180] and saved["config"] == "both" and saved["model_family"] == "xgboost_cox"
    assert (saved["n_bootstrap"], saved["n_folds"], saved["min_events"]) == (20, 5, 0)
    path = tmp_path / "out" / cb.TABLE_FILE
    assert saved["files"] == [{"name": cb.TABLE_FILE, "md5": hashlib.md5(path.read_bytes()).hexdigest()}]
    back = pd.read_csv(path)
    assert list(back.columns) == cb.COLUMNS and len(back) == 36
    assert np.allclose(back.mean_auc, table.mean_auc)


def test_detail_adjusts_the_score_for_each_baseline_and_grids_five_year_risk(tmp_path):
    adt, seq, clin, clin_seq = _inputs(n=600)
    hazard, grid = cb.run_detail(adt, seq, clin, clin_seq)
    assert list(hazard.columns) == cb.HAZARD_COLUMNS and list(grid.columns) == cb.GRID_COLUMNS
    assert len(hazard) == len(cb.SETS) * len(cb.ENDPOINTS) * len(cb.LANDMARKS)
    # The synthetic score carries the risk, so it keeps a hazard ratio above 1 beside either baseline.
    assert (hazard.lower > 1).all() and (hazard.lower <= hazard.hazard_ratio).all() and hazard.p_lrt.lt(.05).all()
    d = cb.analysis_frame("gleason", adt, clin, "platinum", 0)
    one = hazard[hazard.analysis_set.eq("gleason") & hazard.endpoint.eq("platinum") & hazard.landmark_days.eq(0)].iloc[0]
    assert (one.n, one.events) == (len(d), d.event.sum())
    assert one.hazard_ratio == pytest.approx(cb.adjusted_hazard(d, ("age", "gleason"))["hazard_ratio"])
    # Day 180 only: three clinical groups x three score thirds in every analysis cell, covering its patients.
    assert set(grid.landmark_days) == {cb.GRID_LANDMARK} and set(grid.horizon_days) == {cb.GRID_HORIZON}
    assert len(grid) == len(cb.SETS) * len(cb.ENDPOINTS) * 9
    cells = grid.groupby(["analysis_set", "endpoint"])
    at = hazard[hazard.landmark_days.eq(cb.GRID_LANDMARK)].set_index(["analysis_set", "endpoint"])
    assert cells.n.sum().to_dict() == at.n.to_dict() and cells.events.sum().to_dict() == at.events.to_dict()
    thirds = grid.groupby(["analysis_set", "endpoint", "score_third"]).n.sum()
    assert (thirds.groupby(["analysis_set", "endpoint"]).agg(lambda x: x.max() - x.min()) <= 1).all()
    assert list(grid.clinical_group.unique()[:3]) == list(cb.GRID_GROUPS["gleason"][2])
    shown = grid.dropna(subset=["probability"])
    assert (shown.n >= cb.GRID_MIN_PATIENTS).all() and grid[grid.n.lt(cb.GRID_MIN_PATIENTS)].probability.isna().all()
    assert shown.probability.between(0, 1).all() and (shown.lower <= shown.upper).all()
    # Without events the row keeps its counts and says why.
    assert cb.adjusted_hazard(d.assign(event=0), ("age", "gleason")) == {"n": len(d), "events": 0, "note": "no events"}

    saved = cb.export_detail(tmp_path / "detail", hazard, grid, data="synthetic")
    assert saved["figure"] == cb.DETAIL_FIGURE and [f["name"] for f in saved["files"]] == [cb.HAZARD_FILE, cb.GRID_FILE]
    assert pd.read_csv(tmp_path / "detail" / cb.GRID_FILE).clinical_group.astype(str).tolist() == grid.clinical_group.tolist()


def test_notebook_04_exports_the_supplement_after_the_clinical_frames():
    nb = json.loads((ROOT / "COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    run = next(i for i, s in enumerate(code) if "cb.run(" in s)
    frames = next(i for i, s in enumerate(code) if s.lstrip().startswith("lms =") and "clinical_seq = fcc.build_clinical_features" in s)
    assert frames < run
    cell = code[run]
    assert 'cb.run(res["scores"], res_seq["scores"], clinical, clinical_seq' in cell
    assert "n_bootstrap=CLINICAL_BASELINE_BOOTSTRAPS" in cell and "CLINICAL_BASELINE_BOOTSTRAPS = cb.N_BOOTSTRAP" in cell
    assert "cb.export(CLINICAL_BASELINES_OUT" in cell and cb.N_BOOTSTRAP == 1000
    # The R group reads the same folder name under the transfer output.
    run_r = (ROOT / "COMPASS/figures/figure_run.R").read_text()
    assert f'file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"{cb.OUTPUT_SUBDIR}")' in run_r
    supplements = (ROOT / "COMPASS/figures/reviewer_supplements.R").read_text()
    assert f'manifest_figures="{cb.FIGURE}"' in supplements and f'files="{cb.TABLE_FILE}"' in supplements
