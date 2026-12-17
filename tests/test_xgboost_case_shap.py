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
    i = np.arange(240)
    nepc = i % 2 == 0
    avpc = (i % 3 != 0) if overlap else ~nepc
    local = pd.DataFrame({
        "DFCI_MRN": 1000 + i, "AGE_AT_TREATMENTSTART": 50 + i % 30,
        "DIAGNOSIS_DATE": "2017-01-01", "TREATMENT_ANCHOR_DATE": "2018-01-01",
        "LAST_CONTACT_DATE": "2022-01-01", "LAB_DATE": "2018-02-01",
        "LAB_NAME": "Hemoglobin", "LAB_VALUE": 9 + i / 40,
        "NEPC_T1_T2_T3": nepc.astype(int), "NEPC_T1_T2_T3_DATE": "2019-01-01",
        "AVPC": avpc.astype(int), "AVPC_DATE": "2020-01-01",
    })
    local.loc[0, "NEPC_T1_T2_T3_DATE"] = "2018-01-05"  # ineligible only for NEPC
    local.loc[1, "LAB_DATE"] = "2018-10-01"  # after the landmark, so both lab inputs are imputed
    local.to_csv(tmp_path / "local.csv", index=False)
    features = ["Hemoglobin__Mass_volume__in_Blood__mean", "Hemoglobin__Mass_volume__in_Blood__last", "age"]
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
    for ep in ("nepc_t1_t2_t3", "avpc"):
        long, _ = fet.to_federated_long(local, ep, fet.load_lab_mapping())
        wide, _ = fs.build_landmark_frame(long, 180)
        blocks.append(pd.DataFrame({
            "person_id": wide[fs.ID_COL], "duration_days": wide[fs.DURATION_COL], "event": wide[fs.EVENT_COL],
            "risk_score": predict_risk(wide, bundle, model, age_col=fs.AGE_COL), "endpoint": ep,
            "model_family": "xgboost_cox", "bundle": "demo", "landmark_days": 180, "config": "both",
        }))
    (tmp_path / "all_models").mkdir()
    pd.concat(blocks).sample(frac=1, random_state=0).to_csv(tmp_path / "all_models/transfer_scores.csv", index=False)

    env = {}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), env)
    counts = pd.read_csv(env["DATA"] / "case_counts.csv").set_index("endpoint")
    assert counts.eligible.to_dict() == {"nepc_t1_t2_t3": 239, "avpc": 240, "both": 239}
    flagged = [set(d.loc[d.event.eq(1) & d.risk_score.ge(d.risk_score.quantile(.8)), "person_id"].astype(str))
               for d in blocks]
    assert set(env["groups"]["both"]["Flagged cases"]) == flagged[0] & flagged[1]
    drivers = pd.read_csv(env["DATA"] / "shap_drivers.csv")
    assert "person_id" not in drivers and set(drivers.level) == {"feature", "lab"}
    assert (env["FIG"] / "shap_drivers.pdf").stat().st_size > 1000
    measured = drivers[(drivers.endpoint == "avpc") & (drivers.group == "All cases") &
                       (drivers.feature == features[0])].iloc[0]
    assert measured.pct_observed == pytest.approx(100 * (1 - 1 / avpc.sum()))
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
