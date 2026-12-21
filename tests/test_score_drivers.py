"""Supplementary Figure S10 tables (federated_models/score_drivers.py) on a synthetic transfer."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "COMPASS" / "federated_models"))
import score_drivers as sd  # noqa: E402
from survival_common import federated_endpoint_transfer as fet, federated_scoring as fs  # noqa: E402
from survival_common.federated_inference import predict_risk  # noqa: E402


@pytest.fixture
def transfer():
    xgb = pytest.importorskip("xgboost")
    i = np.arange(240)
    nepc = i % 2 == 0
    onset = (pd.Timestamp("2018-09-01") + pd.to_timedelta(3 * i, unit="D")).strftime("%Y-%m-%d")
    local = pd.DataFrame({
        "DFCI_MRN": 1000 + i, "AGE_AT_TREATMENTSTART": 50 + i % 30,
        "DIAGNOSIS_DATE": "2017-01-01", "TREATMENT_ANCHOR_DATE": "2018-01-01",
        "LAST_CONTACT_DATE": "2022-01-01", "LAB_DATE": "2018-02-01",
        "LAB_NAME": "PSA", "LAB_VALUE": 9 + i / 40,
        "NEPC_T1_T2_T3": nepc.astype(int), "NEPC_T1_T2_T3_DATE": onset,
        "AVPC": (i % 3 != 0).astype(int), "AVPC_DATE": "2020-01-01",
        "PLATINUM": (i % 4 == 1).astype(int), "PLATINUM_DATE": "2019-06-01",
    })
    local.loc[0, "NEPC_T1_T2_T3_DATE"] = "2018-01-05"   # ineligible only for NEPC
    local.loc[1, "LAB_DATE"] = "2018-10-01"            # after the landmark: imputed inputs
    features = ["Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__mean",
                "Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__last", "age"]
    train = xgb.DMatrix(local[["LAB_VALUE", "LAB_VALUE", "AGE_AT_TREATMENTSTART"]].to_numpy(),
                        label=300 - i, feature_names=features)
    booster = xgb.train({"objective": "survival:cox", "max_depth": 3, "nthread": 1}, train, 10)
    model = {"config": "both", "landmark_days": 180, "n_trees_used": 7,
             "preprocessing": {"covariate_cols": features}, "feature_names": features,
             "model_json": booster.save_raw("json").decode()}
    bundle = {"format": "caia-federated-model-bundle", "format_version": 1,
              "model_family": "xgboost_cox", "endpoint": "platinum", "models": [model]}
    mapping = fet.load_lab_mapping()
    blocks = []
    for ep in sd.ENDPOINTS:
        long, _ = fet.to_federated_long(local, ep, mapping)
        wide, _ = fs.build_landmark_frame(long, 180)
        blocks.append(pd.DataFrame({   # notebook 04's res["scores"]: integer person ids
            "person_id": wide[fs.ID_COL].astype(int), "duration_days": wide[fs.DURATION_COL],
            "event": wide[fs.EVENT_COL], "risk_score": predict_risk(wide, bundle, model, age_col=fs.AGE_COL),
            "endpoint": ep, "model_family": "xgboost_cox", "bundle": "demo", "landmark_days": 180,
            "config": "both"}))
    return local, mapping, bundle, pd.concat(blocks, ignore_index=True)


def test_tables_and_export(transfer, tmp_path):
    local, mapping, bundle, scores = transfer
    magnitude, gap, risk_sets = sd.run(local, mapping, bundle, scores, n_bootstrap=200, seed=0)
    assert risk_sets == {"nepc_t1_t2_t3": (239, 119), "avpc": (240, 160), "platinum": (240, 60)}
    # (a) the same inputs, ranked once, for every endpoint; flagged cases = events in the top 20%.
    assert magnitude.groupby("endpoint").feature.apply(tuple).nunique() == 1
    assert magnitude.label.tolist()[:2] == ["PSA (mean)", "Age"] or "PSA (mean)" in set(magnitude.label)
    for ep, block in scores.groupby("endpoint"):
        flagged = block.event.eq(1) & block.risk_score.ge(block.risk_score.quantile(.8))
        part = magnitude[magnitude.endpoint == ep]
        assert part.n_flagged_cases.eq(flagged.sum()).all() and part.n_cases.eq(block.event.sum()).all()
        # (b) within each group the lab rows add up to the gap in mean saved score against event-free patients.
        cells = gap[gap.endpoint == ep]
        case = block.event.eq(1)
        top = block.risk_score.ge(block.risk_score.quantile(.8))
        members = {"All cases": case, "Caught cases": case & top, "Missed cases": case & ~top,
                   "Flagged without event": ~case & top}
        for group, rows in cells.groupby("group"):
            total = rows[rows.row_type == "total"].iloc[0]
            assert rows[rows.row_type != "total"].difference.sum() == pytest.approx(total.difference, abs=1e-4)
            assert total.difference == pytest.approx(
                block.risk_score[members[group]].mean() - block.risk_score[~case].mean(), abs=1e-4)
            assert (rows.ci_lo <= rows.difference + 1e-9).all() and (rows.difference <= rows.ci_hi + 1e-9).all()
    assert set(gap.label) >= {"PSA", "Age", sd.OTHER, sd.TOTAL}

    manifest = sd.export(tmp_path, magnitude, gap, risk_sets, n_bootstrap=200, seed=0, data="synthetic")
    saved = json.loads((tmp_path / "figure_manifest.json").read_text())
    assert saved == json.loads(json.dumps(manifest, default=str))
    assert (saved["figure"], saved["landmarks"], saved["config"]) == ("S10_score_drivers", [180], "both")
    assert [f["name"] for f in saved["files"]] == [sd.MAGNITUDE_FILE, sd.GAP_FILE]
    assert saved["risk_sets"]["avpc"] == {"n": 240, "events": 160}
    for name in (sd.MAGNITUDE_FILE, sd.GAP_FILE):
        assert "person_id" not in pd.read_csv(tmp_path / name)


def test_refuses_scores_it_cannot_reproduce(transfer):
    local, mapping, bundle, scores = transfer
    scores.loc[scores.endpoint.eq("avpc"), "risk_score"] += 1
    with pytest.raises(ValueError, match="SHAP does not reproduce"):
        sd.run(local, mapping, bundle, scores, n_bootstrap=10)
    with pytest.raises(ValueError, match="risk set differs"):
        sd.explain(local, mapping, bundle, scores[scores.person_id.ne(scores.person_id.iat[-1])], "platinum")


def test_labels():
    assert sd.feature_label("Alkaline_phosphatase__Enzymatic_activity_volume__in_Serum_or_Plasma__max") == \
        "Alkaline phosphatase (max)"
    assert sd.feature_label("Erythrocyte_DistWidth__in_Red_Blood_Cells_by_Automated_count__delta") == "RDW (change)"
    assert sd.feature_label("Prostate_specific_Ag__Mass_volume__in_Serum_or_Plasma__missing") == "PSA (missing)"
    assert sd.short_lab("Eosinophils__volume__in_Blood_by_Automated_count") == "Eosinophils"
    assert sd.feature_label("age") == "Age"
