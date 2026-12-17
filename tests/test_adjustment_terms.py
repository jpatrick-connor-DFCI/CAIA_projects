"""Primary models without adjustment terms at inference, and the Supplementary Figure S10 comparison."""
from __future__ import annotations

import copy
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

import adjustment_terms as adj  # noqa: E402
from survival_common import federated_endpoint_transfer as fet  # noqa: E402
from test_federated_endpoint_transfer import MAPPING, _bundle, _local  # noqa: E402


def _metrics_csv(path: Path, family: str, auc: float, *, n_test=1000, mode=None, extra_rows=()):
    rows = [{"model": family, "cohort": "all", "endpoint": "platinum", "landmark_days": lm, "config": cfg,
             "analysis_label": "adt", "n_test": n_test - lm, "n_events_test": 40,
             "test_mean_auc_t": auc if cfg == "both" else 0.6, "test_mean_auc_t_ci_lower": auc - .05,
             "test_mean_auc_t_ci_upper": min(auc + .05, 1), "test_bootstrap_samples": 1000,
             **({"adjust_only_mode": mode, "n_covariates": 193, "n_adjust_only": 270} if mode else {})}
            for lm in (0, 180) for cfg in ("both", "baseline")]
    # Rows the figure never reads: another endpoint and a site cohort.
    rows += [{**rows[0], "endpoint": "nepc"}, {**rows[0], "cohort": "site_a"}, *extra_rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _delivery(root: Path, *, skip=("w_DFCI", "elastic_net_cox")):
    for pool in adj.POOLS:
        for family in adj.FAMILY_DIRS:
            for adjustment in adj.ADJUSTMENTS:
                if adjustment == "without" and (pool, family) == skip:
                    continue
                d = adj.model_dir(root, pool, family, adjustment)
                _metrics_csv(d / adj.METRIC_FILES[family], family, .8 if adjustment == "with" else .78,
                             mode="drop" if adjustment == "without" else None)
                (d / adj.BUNDLE_FILES[family]).write_text("{}")


def test_wo_adjustment_paths_are_recognised_relative_to_the_root(tmp_path):
    root = tmp_path / "rhino_data_v3"
    assert adj.is_wo_adjustment_path(root / "no_DFCI/xgboost_wo_adjustment_terms/x.json", root)
    assert not adj.is_wo_adjustment_path(root / "no_DFCI/xgboost/x.json", root)
    # Only components below the root count.
    odd = tmp_path / "copy_wo_adjustment_terms"
    assert not adj.is_wo_adjustment_path(odd / "no_DFCI/xgboost/x.json", odd)


def test_the_regular_copy_is_the_comparator(tmp_path):
    root = tmp_path / "rhino_data_v3"
    assert adj.is_comparator_path(root / "no_DFCI/xgboost/x.json", root)
    assert adj.is_comparator_path(root / "w_DFCI/elastic_net/x.json", root)
    for kept in ("no_DFCI/xgboost_wo_adjustment_terms/x.json", "no_DFCI/deephit_lm0/x.json",
                 "no_DFCI/predictive_checklists/x.json", "federated_xgboost/lm_0/no_DFCI/x.json"):
        assert not adj.is_comparator_path(root / kept, root), kept
    # The switch still supports the old primary.
    assert adj.is_comparator_path(root / "no_DFCI/xgboost_wo_adjustment_terms/x.json", root, primary="with")
    assert not adj.is_comparator_path(root / "no_DFCI/xgboost/x.json", root, primary="with")


def test_heldout_metrics_keep_every_cell_and_flag_undelivered_refits(tmp_path):
    _delivery(tmp_path)
    d = adj.heldout_metrics(tmp_path)
    assert len(d) == 32 and not d.duplicated(["pool", "model_family", "adjustment", "landmark_days", "config"]).any()
    missing = d[~d["delivered"]]
    assert set(map(tuple, missing[["pool", "model_family", "adjustment"]].drop_duplicates().to_numpy())) == {
        ("w_DFCI", "elastic_net_cox", "without")}
    assert missing["test_mean_auc_t"].isna().all()
    both = d[d["delivered"] & d["config"].eq("both")]
    assert both.loc[both["adjustment"].eq("with"), "test_mean_auc_t"].eq(.8).all()
    assert both.loc[both["adjustment"].eq("without"), "test_mean_auc_t"].eq(.78).all()
    assert both.loc[both["landmark_days"].eq(180), "n_test"].eq(820).all()
    assert d.loc[d["adjustment"].eq("without") & d["delivered"], "n_adjust_only"].eq(270).all()
    assert set(adj.bundle_paths(tmp_path, "w_DFCI", "without")) == {"xgboost_cox"}
    assert set(adj.bundle_paths(tmp_path, "no_DFCI", "without")) == set(adj.FAMILY_DIRS)
    # The S10 comparator is the regular model, delivered for every pool.
    assert adj.PRIMARY == "without" and adj.COMPARATOR == "with"
    assert set(adj.bundle_paths(tmp_path, "w_DFCI")) == set(adj.FAMILY_DIRS)
    assert all(not adj.is_wo_adjustment_path(p, tmp_path) for p in adj.bundle_paths(tmp_path, "w_DFCI").values())


def test_heldout_metrics_refuse_duplicates_and_a_refit_not_in_drop_mode(tmp_path):
    _delivery(tmp_path)
    path = adj.model_dir(tmp_path, "no_DFCI", "xgboost_cox", "without") / adj.METRIC_FILES["xgboost_cox"]
    _metrics_csv(path, "xgboost_cox", .78, mode="none")
    with pytest.raises(ValueError, match="adjust_only_mode"):
        adj.heldout_metrics(tmp_path)
    first = pd.read_csv(adj.model_dir(tmp_path, "w_DFCI", "xgboost_cox", "with") / adj.METRIC_FILES["xgboost_cox"]).iloc[0]
    _metrics_csv(path, "xgboost_cox", .78, mode="drop", extra_rows=[first.to_dict()])
    with pytest.raises(ValueError, match="duplicate"):
        adj.heldout_metrics(tmp_path)


def _refit(beta_hgb: float) -> dict:
    bundle = copy.deepcopy(_bundle())
    for m in bundle["models"]:
        m["adjust_only_mode"] = "drop"
        if m["config"] == "both":
            m["coefficients"] = [beta_hgb, 0.0]
    return bundle


@pytest.fixture(scope="module")
def runs():
    local = _local(n=80)
    kw = dict(endpoints=adj.FIGURE_ENDPOINTS, lab_mapping=MAPPING, n_bootstrap=40, seed=3, verbose=False)
    regular = fet.evaluate_transfer(local, {"cox": _bundle()}, **kw)
    # The regular model weights hemoglobin -1. A smaller negative weight ranks patients identically;
    # a positive one reverses the ranking.
    refit = fet.evaluate_transfer(local, {"cox" + adj.WO_SUFFIX: _refit(-0.4)}, **kw)
    flipped = fet.evaluate_transfer(local, {"cox" + adj.WO_SUFFIX: _refit(1.0)}, **kw)
    return regular, refit, flipped


def test_paired_delta_reproduces_each_runs_estimates_on_shared_resamples(runs):
    regular, refit, flipped = runs
    delta = adj.paired_delta(regular["scores"], flipped["scores"], n_bootstrap=40, seed=3)
    row = delta[delta["endpoint"].eq("nepc_t1_t2_t3")].iloc[0]
    metrics = lambda res: res["metrics"].set_index(["endpoint", "config"]).loc[("nepc_t1_t2_t3", "both")]
    assert row["mean_auc_with"] == pytest.approx(metrics(regular)["mean_auc"])
    assert row["mean_auc_without"] == pytest.approx(metrics(flipped)["mean_auc"])
    # Reversing the score's sign reverses its ranking: a large, clearly negative paired difference.
    assert row["delta_auc"] == pytest.approx(row["mean_auc_without"] - row["mean_auc_with"])
    assert row["delta_auc"] < -.2 and row["delta_auc_lo"] <= row["delta_auc"] <= row["delta_auc_hi"] < 0
    assert row["n_bootstrap_valid"] == 40 and row["n_events"] == 40
    # A refit that ranks patients identically differs by exactly zero in every resample.
    same = adj.paired_delta(regular["scores"], refit["scores"], n_bootstrap=40, seed=3)
    same = same[same["endpoint"].eq("nepc_t1_t2_t3")].iloc[0]
    assert same["delta_auc"] == 0 and same["delta_auc_lo"] == 0 and same["delta_auc_hi"] == 0
    # No events (platinum, AVPC in this cohort): kept, with missing estimates.
    assert delta.loc[delta["endpoint"].eq("avpc"), "delta_auc"].isna().all()


def test_paired_delta_refuses_different_patients(runs):
    regular, _, flipped = runs
    scores = flipped["scores"]
    dropped = scores[scores["person_id"].ne(scores["person_id"].iloc[0])]
    with pytest.raises(ValueError, match="different patients"):
        adj.paired_delta(regular["scores"], dropped, n_bootstrap=0, seed=3)


def test_transfer_table_and_export_write_checksummed_aggregates(runs, tmp_path):
    regular, _, flipped = runs
    table = adj.transfer_table(regular["metrics"], flipped["metrics"])
    assert set(table["adjustment"]) == {"with", "without"}
    assert len(table) == 2 * len(adj.FIGURE_ENDPOINTS) * 2   # adjustment x endpoint x config, landmark 0 only
    assert {"mean_auc", "mean_auc_lo", "mean_auc_hi", "n_patients", "n_events"} <= set(table.columns)
    with pytest.raises(ValueError, match="duplicate"):
        adj.transfer_table(pd.concat([regular["metrics"]] * 2), flipped["metrics"])

    root = tmp_path / "rhino"
    _delivery(root)
    delta = adj.paired_delta(regular["scores"], flipped["scores"], n_bootstrap=10, seed=3)
    out = tmp_path / "wo_adjustment_terms"
    manifest = adj.export(out, adj.heldout_metrics(root), table, delta, n_bootstrap=10, seed=3,
                          federated_n_bootstrap=1000, not_delivered=["w_DFCI/elastic_net_cox"])
    written = json.loads((out / "figure_manifest.json").read_text())
    assert written == json.loads(json.dumps(manifest, default=str))
    assert written["figure"] == adj.FIGURE and written["status"] == "complete" and written["schema_version"] == 1
    assert written["landmarks"] == [0, 180] and written["config"] == "both"
    assert [f["name"] for f in written["files"]] == list(adj.FILES)
    # Patient-level columns never leave the notebook.
    for name in adj.FILES:
        assert "person_id" not in pd.read_csv(out / name).columns


def test_notebook_04_scores_the_refits_as_primary_and_the_regular_models_last():
    nb = json.loads((ROOT / "COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    cells = {c.get("id"): "".join(c["source"]) for c in nb["cells"]}
    assert "not adj.is_comparator_path(p, root)" in cells["c858a12d"]
    assert "adj.check_primary_paths(family, BUNDLE_PATHS[family]" in cells["c858a12d"]
    assert nb["cells"][-1].get("id") == "adj_terms_run"
    run = cells["adj_terms_run"]
    assert '**{**TRANSFER_KW, "endpoints": adj.FIGURE_ENDPOINTS}' in run
    assert "adj.bundle_paths(RHINO_ROOT, \"no_DFCI\", adj.COMPARATOR)" in run
    assert "by_adjustment = {adj.PRIMARY: res, adj.COMPARATOR: cmp_res}" in run
    assert "adj.paired_delta(by_adjustment[\"with\"][\"scores\"], by_adjustment[\"without\"][\"scores\"]" in run
    assert "adj.export(ADJ_OUT" in run
