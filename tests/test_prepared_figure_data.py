"""Data-boundary and persistent-cache regressions for the figure migration."""
import json
import sys
import math
from pathlib import Path

import polars as pl
import pytest

from COMPASS.figures import prepare_figure_data as prep
from COMPASS.figures.prepare_figure_data import build_labels


def input_frame():
    return pl.DataFrame({
        "DFCI_MRN": ["001"] * 6 + ["002", "003", "004", "005"],
        "LAB_NAME": ["PSA", "Prostate specific Ag serum", "PSA", "PSA", "PSA", "Sodium",
                     "Testosterone", None, "PSA", "PSA"],
        "LAB_VALUE": [1., 9., 3., -1., 7., 140., 2., None, 0., 4.],
        "LAB_DATE": ["2020-01-01", "2020-01-11", "2020-01-12", "2020-01-13", "2020-01-14", "2020-01-21",
                     "2020-02-01", None, None, "2020-01-01"],
        "t_lab": [-1., 0., 0., 180., 1826.25, 10., -180., None, -1826.25, -365.25],
        "PLATINUM": [1.] * 6 + [0., 0., None, 0.],
        "DIAGNOSIS_DATE": ["2019-01-01"] * 10,
        "TREATMENT_ANCHOR_DATE": ["2020-01-01"] * 10,
        "UNUSED_FEATURE": list(range(10)),
    })


def test_patient_spans(tmp_path):
    path = tmp_path / "source.csv"
    input_frame().write_csv(path)
    tables = prep.prepare_arm(path)
    assert list(tables) == prep.ARM_TABLES == ["patients"]
    patients = tables["patients"]
    assert patients["DFCI_MRN"].to_list() == ["001", "002", "003", "004", "005"]
    assert patients["record_span_days"].to_list() == [20., 0., None, -math.inf, 0.]
    assert patients["lab_rows"].to_list() == [6, 1, None, 1, 1]
    assert patients["t_dx_to_anchor"].to_list() == [365.] * 5
    assert "UNUSED_FEATURE" not in patients.columns


def make_config(tmp_path, scope="all"):
    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    input_frame().write_csv(root / "longitudinal_prediction_data_adt.csv")
    for endpoint in ["", "_nepc"]:
        (root / "survival_analysis" / f"prediction_inputs_adt{endpoint}").mkdir(parents=True)
    return dict(data_root=str(root), cache_root=str(tmp_path / "cache"),
                cohorts=["adt"], endpoints=["platinum", "nepc"], scope=scope,
                classifier_path=str(root / "classifier"),
                federated_path=str(root / "fed.csv"))


def test_cache_reuse_invalidation_and_force(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    first = prep.prepare(config)
    key = first["arms"]["adt"]["key"]
    original = prep.prepare_arm
    monkeypatch.setattr(prep, "prepare_arm", lambda *a: pytest.fail("Unchanged CSV was rescanned"))
    assert prep.prepare(config) == first
    # A new endpoint result changes only that cell; no longitudinal rescan.
    result = Path(config["data_root"]) / "survival_analysis" / "local_runs_adt"
    result.mkdir()
    (result / "result.csv").write_text("feature,hr\na,2\n")
    changed = prep.prepare(config)
    assert changed["cells"]["adt__platinum"] != first["cells"]["adt__platinum"]
    assert changed["cells"]["adt__nepc"] == first["cells"]["adt__nepc"]
    assert changed["arms"]["adt"]["key"] == key
    monkeypatch.setattr(prep, "prepare_arm", original)
    forced = prep.prepare(dict(config, force=True))
    assert forced["cells"] != changed["cells"]
    assert prep.prepare(config) == forced
    # Truncated cache output is not a valid hit.
    output = Path(forced["arms"]["adt"]["directory"]) / "patients.parquet"
    output.write_bytes(b"PAR1")
    repaired = prep.prepare(config)
    assert pl.read_parquet(output).height > 0
    assert repaired["arms"]["adt"]["key"] != forced["arms"]["adt"]["key"]


def test_federated_scope_needs_no_patient_data(tmp_path, monkeypatch):
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    monkeypatch.setattr(prep, "prepare_arm", lambda *a: pytest.fail("Federated scope read longitudinal data"))
    result = prep.prepare(config)
    assert result["arms"] == {} and result["cells"] == {}
    assert result["federated"]
    site_path = Path(config["federated_path"]).parent / "within_site_cox_univariate" / "cox_within_site_all_sites_cohort.csv"
    xgb_dir = site_path.parent.parent / "federated_xgboost"
    xgb_paths = [xgb_dir / f"xgboost_federated_{kind}_adt.csv" for kind in ("metrics", "importance")]
    cox_dir = site_path.parent.parent / "federated_cox_multivariate"
    cox_paths = [cox_dir / f"cox_federated_elasticnet_{kind}_adt.csv" for kind in ("metrics", "coefficients")]
    # The same exports refit without Dana-Farber sit in "<directory>_no_DFCI".
    no_dfci_model_paths = [path.parent.with_name(path.parent.name + "_no_DFCI") / path.name
                           for path in [*xgb_paths, *cox_paths]]
    deephit_paths = [site_path.parent.parent / directory / "deephit_federated_metrics_adt.csv"
                     for suffix in ("", "_no_DFCI")
                     for directory in ("fast_federated_deephit" + suffix,
                                       "federated_deephit" + suffix)]
    deephit_paths = [candidate for path in deephit_paths
                     for candidate in (path, path.parent / "adt" / path.name)]
    rhino = Path(config["data_root"]) / "rhino_data_v3"
    # Supplementary Figure S5: the four-site regular (with adjustment terms) copies, tracked before delivery.
    with_adjustment_paths = [Path(config["federated_path"]).parent / "w_DFCI" / family / sub / name
                             for family, name in (("xgboost", "xgboost_federated_metrics_adt.csv"),
                                                  ("xgboost", "xgboost_federated_importance_adt.csv"),
                                                  ("elastic_net", "cox_federated_elasticnet_metrics_adt.csv"),
                                                  ("elastic_net", "cox_federated_elasticnet_coefficients_adt.csv"))
                             for sub in ("", "adt")]
    # The first-delivery (rhino_results/) XGBoost fallback is off for rhino_data_v3, so none is tracked.
    assert prep.FEDERATED_V1_FALLBACK_FILES == ()
    v1_paths = []
    # Adjust-only refits and their transfer outputs; XGBoost is tracked before it arrives.
    feature_set_root = Path(config["federated_path"]).parent / "feature_set_models"
    feature_set_paths = [
        feature_set_root / "w_DFCI" / "federated_cox" / "cox_federated_elasticnet_metrics_adt.csv",
        feature_set_root / "w_DFCI" / "federated_xgboost" / "xgboost_federated_metrics_adt.csv"] + [
        feature_set_root / marker / "predictive_checklists" / name for marker in ("w_DFCI", "no_DFCI")
        for name in prep.FEDERATED_CHECKLIST_FILES]
    no_dfci_dir = rhino / "federated_transfer_adt_no_DFCI"
    feature_set_paths += [no_dfci_dir / prep.FEDERATED_CHECKLIST_GRID_DIR / name
                          for name in prep.FEDERATED_CHECKLIST_GRID_FILES]
    feature_set_paths += [no_dfci_dir / prep.FEDERATED_GUIDELINE_GRID_DIR / name
                          for name in prep.FEDERATED_GUIDELINE_GRID_FILES]
    feature_set_paths.append(no_dfci_dir / prep.FEDERATED_CHECKLIST_FULL_ACCURACY_FILE)
    no_dfci_paths = [no_dfci_dir / name for name in
                     ("transfer_metrics.csv", "transfer_auc_t.csv", "transfer_clinical_comparison.csv",
                      "transfer_km_patients.csv", "transfer_checklist_patients.csv",
                      "transfer_checklist_comparison.csv", "transfer_run.json")]
    figure_data_dir = rhino / "figure_data"
    figure_data_paths = [figure_data_dir / name for name in ("manifest.json", "cohort_km.csv")] + [
        figure_data_dir / (prefix + name) for prefix in ("", "within_site_") for name in (
            "lab_extreme_km.csv", "lab_extreme_summary.csv", "lab_trajectories.csv", "lab_trajectory_cohort.csv")]
    assert [item["path"] for item in result["federated_sources"]] == [
        config["federated_path"], str(site_path), *map(str, xgb_paths),
        *map(str, cox_paths), *map(str, no_dfci_model_paths),
        *map(str, deephit_paths), *map(str, with_adjustment_paths), *map(str, v1_paths), *map(str, feature_set_paths), *map(str, no_dfci_paths),
        *map(str, figure_data_paths)]
    assert result["federated_sources"][1]["missing"]
    site_path.parent.mkdir()
    pl.DataFrame({"site_name": ["site_a"], "n_patients": [10], "n_events": [2]}).write_csv(site_path)
    updated = prep.prepare(config)
    assert updated["federated"] != result["federated"]
    assert "missing" not in updated["federated_sources"][1]
    previous = updated
    for path in [*xgb_paths, *cox_paths, *no_dfci_model_paths]:
        path.parent.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate([*xgb_paths, *cox_paths, *no_dfci_model_paths], start=2):
        assert previous["federated_sources"][index]["missing"]
        pl.DataFrame({"endpoint": ["platinum"]}).write_csv(path)
        delivered = prep.prepare(config)
        assert delivered["federated"] != previous["federated"]
        assert "missing" not in delivered["federated_sources"][index]
        pl.DataFrame({"endpoint": ["platinum"], "changed": [1]}).write_csv(path)
        updated_xgb = prep.prepare(config)
        assert updated_xgb["federated"] != delivered["federated"]
        previous = updated_xgb
    # 04 transfer outputs and the aggregate figure data are optional; their delivery
    # or change reruns the federated job.
    for directory in (no_dfci_dir, figure_data_dir):
        directory.mkdir(parents=True)
    # Looked up by path: a delivered regular S5 file also makes the v2 glob track its refit twin.
    def source(result, path):
        return next(item for item in result["federated_sources"] if item["path"] == str(path.resolve()))
    for path in [*deephit_paths, *with_adjustment_paths, *v1_paths, *feature_set_paths, *no_dfci_paths,
                 *figure_data_paths]:
        path.parent.mkdir(parents=True, exist_ok=True)
        assert source(previous, path)["missing"]
        pl.DataFrame({"endpoint": ["nepc"]}).write_csv(path)
        delivered = prep.prepare(config)
        assert delivered["federated"] != previous["federated"]
        assert "missing" not in source(delivered, path)
        previous = delivered


def test_transfer_notebook_skips_feature_set_bundles(tmp_path):
    """The feature-set refits share the regular file names, so 04 must not merge them."""
    notebook = json.loads((Path(prep.__file__).parents[1] / "notebooks" / "manuscript" / "04_federated_transfer.ipynb").read_text())
    source = "".join(next(c["source"] for c in notebook["cells"] if "def find_bundles" in "".join(c["source"])))
    helpers = source[source.index("def is_no_dfci"):source.index("BUNDLE_PATHS, DELIVERY")]
    sys.path.insert(0, str(Path(prep.__file__).parents[1] / "federated_models"))
    import adjustment_terms
    namespace = {"re": __import__("re"), "OUTPUT_DIR": tmp_path / "federated_transfer_adt_no_DFCI",
                 "FEATURE_SET_DIR": prep.FEDERATED_FEATURE_SET_ROOT, "CHECKLIST_DIR": "predictive_checklists",
                 "adj": adjustment_terms}
    exec(helpers, namespace)
    name = "predictive_checklist_federated_model_adt.json"
    regular = tmp_path / "federated_predictive_checklists" / "lm_0" / "no_DFCI" / name
    refit = tmp_path / prep.FEDERATED_FEATURE_SET_ROOT / "no_DFCI" / "predictive_checklists" / name
    v3_refit = tmp_path / "no_DFCI" / "predictive_checklists" / name   # rhino_data_v3 adjust-only checklist
    for path in (regular, refit, v3_refit):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    assert namespace["find_bundles"](tmp_path, name) == [regular]
    # rhino_data_v3 DeepHit: one no-DFCI bundle per landmark folder, found in landmark order;
    # the with-DFCI copies are not transfer candidates.
    dh = "deephit_federated_model_adt.json"
    dh_paths = [tmp_path / marker / f"deephit_lm{lm}" / dh for marker in ("no_DFCI", "w_DFCI") for lm in (180, 0)]
    for path in dh_paths:
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    assert namespace["find_bundles"](tmp_path, dh) == [
        tmp_path / "no_DFCI" / "deephit_lm0" / dh, tmp_path / "no_DFCI" / "deephit_lm180" / dh]
    # rhino_data_v3 refits without adjustment terms reuse the regular names. Since 2026-12-16 they are the
    # primary models; the regular copy (adjustment terms kept at inference) is scored only by S10 (04's last section).
    xgb = "xgboost_federated_model_adt.json"
    xgb_paths = [tmp_path / "no_DFCI" / folder / xgb for folder in ("xgboost", "xgboost_wo_adjustment_terms")]
    for path in xgb_paths:
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    assert namespace["find_bundles"](tmp_path, xgb) == xgb_paths[1:]
    adjustment_terms.check_primary_paths("xgboost_cox", xgb_paths[1:], tmp_path)
    for wrong in ([], xgb_paths[:1]):
        with pytest.raises((FileNotFoundError, ValueError)):
            adjustment_terms.check_primary_paths("xgboost_cox", wrong, tmp_path)
    # The figure loaders' glob reads the primary copy too (mirrors federated_v2_export_files in figure_workflow.R).
    metrics = "xgboost_federated_metrics_adt.csv"
    for folder in ("xgboost", "xgboost_wo_adjustment_terms"):
        (tmp_path / "no_DFCI" / folder / metrics).write_text("x\n")
    assert prep.federated_v2_export_files(tmp_path / "results.csv", metrics) == [
        tmp_path / "no_DFCI" / "xgboost_wo_adjustment_terms" / metrics]
    # A regular copy whose refit is not delivered is tracked through its (absent) refit path, never read itself.
    (tmp_path / "w_DFCI" / "xgboost").mkdir(parents=True)
    (tmp_path / "w_DFCI" / "xgboost" / metrics).write_text("x\n")
    assert tmp_path / "w_DFCI" / "xgboost_wo_adjustment_terms" / metrics in prep.federated_v2_export_files(
        tmp_path / "results.csv", metrics)
    assert tmp_path / "w_DFCI" / "xgboost" / metrics not in prep.federated_v2_export_files(
        tmp_path / "results.csv", metrics)


def test_federated_transfer_path_override(tmp_path):
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    config["federated_transfer_no_dfci_path"] = str(tmp_path / "external")
    config["federated_figure_data_path"] = str(tmp_path / "aggregates")
    sources = prep.prepare(config)["federated_sources"]
    assert [s["path"] for s in sources[-17:-10]] == [
        str(tmp_path / "external" / name) for name in
        ("transfer_metrics.csv", "transfer_auc_t.csv", "transfer_clinical_comparison.csv",
         "transfer_km_patients.csv", "transfer_checklist_patients.csv",
         "transfer_checklist_comparison.csv", "transfer_run.json")]
    assert {Path(s["path"]).parent for s in sources[-10:]} == {tmp_path / "aggregates"}


def test_federated_rhino_root_override(tmp_path):
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    config["federated_rhino_root"] = str(tmp_path / "delivery")
    paths = [Path(s["path"]) for s in prep.prepare(config)["federated_sources"][-16:]]
    assert {path.parent.name for path in paths} == {"federated_transfer_adt_no_DFCI", "figure_data"}
    assert all(path.parent.parent == tmp_path / "delivery" for path in paths)


def test_federated_within_site_accepts_legacy_folder(tmp_path):
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    legacy = Path(config["federated_path"]).parent / "nvflare_within_site_cox_univariate"
    legacy.mkdir()
    pl.DataFrame({"site_name": ["site_a"]}).write_csv(legacy / "cox_within_site_all_sites_cohort.csv")
    sources = prep.prepare(config)["federated_sources"]
    assert Path(sources[1]["path"]).parent.name == legacy.name
    assert not sources[1].get("missing")


def test_federated_v2_exports_are_fingerprinted_once(tmp_path):
    # rhino_data_v2 layout: elastic-net Cox per variant, XGBoost/DeepHit/checklists per landmark
    # (optionally under adt/).
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    root = Path(config["federated_path"]).parent
    v2 = [root / "federated_elastic_net_cox_w_DFCI" / "cox_federated_elasticnet_metrics_adt.csv",
          root / "federated_elastic_net_cox_no_DFCI" / "cox_federated_elasticnet_coefficients_adt.csv",
          root / "federated_xgboost" / "lm_0" / "no_DFCI" / "adt" / "xgboost_federated_metrics_adt.csv",
          root / "federated_xgboost" / "lm_90" / "no_DFCI" / "xgboost_federated_metrics_adt.csv",
          root / "federated_deephit" / "lm_180" / "w_DFCI" / "deephit_federated_metrics_adt.csv",
          root / "federated_predictive_checklists" / "lm_0" / "w_DFCI" / "predictive_checklist_checklists_adt.csv",
          root / "federated_predictive_checklists" / "lm_90" / "w_DFCI" / "predictive_checklist_metrics_adt.csv"]
    # A legacy no-DFCI export also matches the v2 "*_no_DFCI" pattern; it stays in the legacy block.
    legacy = root / "federated_xgboost_no_DFCI" / "xgboost_federated_importance_adt.csv"
    stray = root / "federated_xgboost" / "lm_0" / "other" / "xgboost_federated_metrics_adt.csv"
    for path in [*v2, legacy, stray]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("landmark_days\n0\n")
    sources = prep.prepare(config)["federated_sources"]
    paths = [s["path"] for s in sources]
    assert len(paths) == len(set(paths))
    start = paths.index(str(root / "federated_deephit_no_DFCI" / "adt" / "deephit_federated_metrics_adt.csv")) + 1
    assert set(paths[start:start + len(v2)]) == {str(path) for path in v2}
    assert not any(s.get("missing") for s in sources[start:start + len(v2)])
    assert paths.count(str(legacy)) == 1 and paths.index(str(legacy)) < start
    assert str(stray) not in paths


def test_federated_v3_layout(tmp_path):
    # rhino_data_v3: <variant>/<family>/<file>, DeepHit split into deephit_lm0/deephit_lm180, and the
    # adjust-only checklist directly under <variant>/predictive_checklists/.
    config = make_config(tmp_path, "federated")
    config["federated"] = True
    federated_path = Path(config["federated_path"])
    root = federated_path.parent
    # Elastic-net / XGBoost: the primary refits without adjustment terms, beside the regular copies.
    files = {
        "elastic_net_wo_adjustment_terms": "cox_federated_elasticnet_metrics_adt.csv",
        "xgboost_wo_adjustment_terms": "xgboost_federated_metrics_adt.csv",
        "deephit_lm0": "deephit_federated_metrics_adt.csv",
        "deephit_lm180": "deephit_federated_metrics_adt.csv",
        "predictive_checklists": "predictive_checklist_metrics_adt.csv",
    }
    delivered = [root / marker / family / name for marker in ("w_DFCI", "no_DFCI") for family, name in files.items()]
    regular = [root / marker / family / files[family + "_wo_adjustment_terms"]
               for marker in ("w_DFCI", "no_DFCI") for family in ("elastic_net", "xgboost")]
    for path in delivered + regular:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("landmark_days\n0\n")
    for marker in ("w_DFCI", "no_DFCI"):
        assert prep.federated_v2_export_files(federated_path, "deephit_federated_metrics_adt.csv") == sorted(
            root / m / f"deephit_lm{lm}" / "deephit_federated_metrics_adt.csv"
            for m in ("no_DFCI", "w_DFCI") for lm in (0, 180))
        found = prep.federated_v2_export_files(federated_path, "xgboost_federated_metrics_adt.csv")
        assert root / marker / "xgboost_wo_adjustment_terms" / "xgboost_federated_metrics_adt.csv" in found
        assert root / marker / "xgboost" / "xgboost_federated_metrics_adt.csv" not in found
        # The feature-set checklist resolves to v3 when feature_set_models/ has none.
        assert prep.federated_feature_set_file(
            federated_path, marker, "predictive_checklists", "predictive_checklist_metrics_adt.csv") == (
            root / marker / "predictive_checklists" / "predictive_checklist_metrics_adt.csv")
    # feature_set_models/ still wins where it exists; other parts never fall back to v3.
    v2 = root / prep.FEDERATED_FEATURE_SET_ROOT / "w_DFCI" / "predictive_checklists" / "predictive_checklist_metrics_adt.csv"
    v2.parent.mkdir(parents=True)
    v2.write_text("landmark_days\n0\n")
    assert prep.federated_feature_set_file(federated_path, "w_DFCI", "predictive_checklists", v2.name) == v2
    en = files["elastic_net_wo_adjustment_terms"]
    assert prep.federated_feature_set_file(federated_path, "w_DFCI", "federated_cox", en) == (
        root / prep.FEDERATED_FEATURE_SET_ROOT / "w_DFCI" / "federated_cox" / en)
    # Every delivered file is fingerprinted once and present.
    sources = prep.prepare(config)["federated_sources"]
    paths = [s["path"] for s in sources]
    assert len(paths) == len(set(paths))
    for path in delivered:
        assert str(path) in paths
        assert not sources[paths.index(str(path))].get("missing")
    assert not any("rhino_results" in p for p in paths)
    # Only the four-site regular copies are tracked, for Supplementary Figure S5 (models with adjustment terms).
    for path in regular:
        assert (str(path) in paths) == (path.parts[-3] == "w_DFCI")
    assert not any(sources[paths.index(str(path))].get("missing") for path in regular if path.parts[-3] == "w_DFCI")


def test_arpi_preparation_does_not_require_adt(tmp_path):
    config = make_config(tmp_path)
    root = Path(config["data_root"])
    (root / "longitudinal_prediction_data_adt.csv").rename(root / "longitudinal_prediction_data.csv")
    for suffix in ["", "_nepc"]:
        (root / "survival_analysis" / f"prediction_inputs_arpi{suffix}").mkdir()
    result = prep.prepare(dict(config, cohorts="arpi", endpoints="nepc"))
    assert set(result["arms"]) == {"arpi"}
    assert set(result["cells"]) == {"arpi__nepc"}
    assert (Path(result["arms"]["arpi"]["directory"]) / "patients.parquet").exists()


def test_bad_arm_does_not_discard_other_arms_or_federation(tmp_path):
    config = make_config(tmp_path)
    root = Path(config["data_root"])
    (root / "longitudinal_prediction_data.csv").write_text("wrong,column\n1,2\n")
    result = prep.prepare(dict(config, cohorts=["adt", "arpi"]))
    assert "adt__platinum" in result["cells"] and "adt__nepc" in result["cells"]
    assert "arpi__platinum" in result["errors"] and "arpi__nepc" in result["errors"]
    assert result["federated"]


def test_preparation_notebook_runs_all_python_cells(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    monkeypatch.setenv("COMPASS_DATA_ROOT", config["data_root"])
    monkeypatch.setenv("COMPASS_FIGURE_DATA_ROOT", config["cache_root"])
    monkeypatch.setenv("COMPASS_METASTATIC_LABEL_SUPPLEMENT", "false")
    monkeypatch.delenv("COMPASS_PREPARE_OVERWRITE", raising=False)
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    notebook = json.loads((root / "COMPASS/notebooks/manuscript/06_prep_figure_data.ipynb").read_text())
    state = {"display": lambda frame: None}
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"notebook-cell-{i}", "exec"), state)
    assert state["FORCE"] is True
    assert state["ENDPOINTS"] == ["platinum"]
    assert set(state["manifest"]["cells"]) == {"adt__platinum"}
    assert state["manifest"]["cohort_overview"]
    assert Path(config["cache_root"], "preparation_config.json").exists()
    # The table-size check cell feeds no figure and is commented out.
    assert "rows" not in state


def test_overview_counts_use_endpoint_inputs(tmp_path):
    config = make_config(tmp_path)
    config["forest_cohorts"] = ["adt", "adt_noprecastrate"]
    root = Path(config["data_root"])
    for suffix, event, values in [("", "PLATINUM", [1, 0, 1]), ("_nepc", "NEPC", [1, 0])]:
        durations = [str(10 * i) for i in range(len(values))]  # first patient has t=0
        pl.DataFrame({"DFCI_MRN": [str(i) for i in range(len(values))], event: values,
                      f"t_{event.lower()}": durations}).write_csv(
            root / "survival_analysis" / f"prediction_inputs_adt{suffix}" / "aggregated_landmark180.csv")
    result = prep.prepare_cohort_overview(config)
    d = pl.read_parquet(Path(result["directory"]) / "incidence.parquet")
    assert d["n_patients"].to_list() == [3, 2, None, None]
    assert d["n_events"].to_list() == [2, 1, None, None]
    assert prep.prepare_cohort_overview(config) == result


def test_labels_use_analysis_anchor_and_retain_unlabelled_patients():
    intent = pl.DataFrame({"DFCI_MRN": [1, 2], "ADT_FIRST_DATE": ["2020-01-01"]*2,
                           "ADT_INTENT": ["METASTATIC", "LOCALIZED_ADJUVANT"]})
    anchors = pl.DataFrame({"DFCI_MRN": [1, 2, 3],
                            "TREATMENT_ANCHOR_DATE": ["2020-03-01", None, "2020-01-01"]})
    notes = pl.DataFrame({"DFCI_MRN": [1, 2, 3], "EVENT_DATE": ["2020-02-01"]*3,
                         "DERIVED_STAGE_MERGED": [4, 4, 3]})
    llm = pl.DataFrame({"DFCI_MRN": [3], "has_metastatic_disease": [True]})
    result = build_labels(intent, notes, llm, anchors).sort("DFCI_MRN")
    assert result["ANCHOR_DELTA_DAYS"].to_list() == [60, None, None]
    assert result["REGEX_LABEL"].to_list() == ["Metastatic", None, None]
    assert result["REGEX_MAX_ANY"].to_list() == ["Metastatic", "Metastatic", "Local"]
    assert result["ADT_LABEL"].to_list() == ["Metastatic", "Local", None]
    assert result["LLM_LABEL"].to_list() == [None, None, "Metastatic"]
