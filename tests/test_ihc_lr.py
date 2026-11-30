import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from COMPASS.multivariable_models import ihc_lr as il  # noqa: E402
from COMPASS.prostate_ihc import paths as ihc_paths  # noqa: E402

ANCHOR = pd.Timestamp("2020-01-01")


def _day(d):
    return (ANCHOR + np.timedelta64(int(d), "D")).strftime("%Y-%m-%d")


def _tables(specs):
    """specs: (mrn, usid, day or None, kind) -> (specimen, long) CSV frames.

    kind: none (matched, no stain), stain (p63 only), ne (NE+, AR axis not stained), nepc (NE+, AR axis negative),
    arlow (AR axis negative, NE not stained), amphi (NE+, AR axis positive), unmatched.
    """
    srows, lrows = [], []
    for mrn, usid, day, kind in specs:
        matched = kind != "unmatched"
        ne, nepc = kind in ("ne", "nepc", "amphi"), kind == "nepc"
        ar_neg, ar_pos = kind in ("nepc", "arlow"), kind == "amphi"
        srows.append({
            "MRN_INT": mrn, "SAMPLE_ID": f"S{usid}", "UNIQUE_SAMPLE_ID": usid,
            "collection_date": _day(day if day is not None else 0),
            "path_matched": "true" if matched else "false",
            "ihc_phenotype": "x", "NEPC_ihc": str(nepc).lower(), "amphicrine_ihc": str(ar_pos).lower(),
            "NE_stained": str(ne).lower(), "NE_any_pos": str(ne).lower(),
            "ARaxis_any_pos": str(ar_pos).lower(), "ARaxis_any_neg": str(ar_neg).lower(), "NE_histology": "false",
            "Synaptophysin": "positive" if ne else None,
            "p63": "negative" if kind == "stain" else None,
            "NKX3.1": "negative" if ar_neg else ("positive" if ar_pos else None),
        })
        if matched and kind != "none":
            lrows.append({"UNIQUE_SAMPLE_ID": usid, "specimen_date": None if day is None else _day(day),
                          "target": "lesional", "marker_norm": "x"})
            lrows.append({"UNIQUE_SAMPLE_ID": usid, "specimen_date": _day(-5000), "target": "background",
                          "marker_norm": "x"})   # background rows never date the specimen
    long = pd.DataFrame(lrows, columns=["UNIQUE_SAMPLE_ID", "specimen_date", "target", "marker_norm"])
    return pd.DataFrame(srows), long


def _labels(rows=()):
    """rows: dicts of primary_subtype_labels columns (DFCI_MRN required); unspecified columns are null."""
    cols = ["DFCI_MRN", *il.LABEL_REQUIRED]
    return pd.DataFrame(list(rows), columns=cols)


NO_LABELS = il.load_label_events(_labels())


def _frame(specs, mrns, landmarks=(90,), labels=NO_LABELS):
    specimen, long = _tables(specs)
    spec = il.load_oncopanel_ihc(specimen, long)
    anchors = pd.Series(ANCHOR, index=pd.Index(mrns, name="DFCI_MRN"))
    scores = pd.DataFrame([{"person_id": m, "landmark_days": lm, "risk_score": float(m)}
                           for lm in landmarks for m in mrns])
    return il.build_ihc_frame(scores, spec, landmarks, anchors=anchors,
                              labels=labels).set_index(["landmark_days", "person_id"])


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def test_load_oncopanel_ihc_flags_and_dates():
    specimen, long = _tables([(1, "a", 100, "nepc"), (2, "b", 200, "stain"), (3, "c", 300, "none"),
                              (4, "d", 400, "unmatched"), (5, "e", 500, "ne"), (6, "f", 600, "arlow"),
                              (7, "g", 700, "amphi")])
    out = il.load_oncopanel_ihc(specimen, long).set_index("UNIQUE_SAMPLE_ID")
    assert out["ihc_any"].to_dict() == {"a": True, "b": True, "c": False, "d": False, "e": True, "f": True, "g": True}
    assert out["ne_pos"].to_dict() == {"a": True, "b": False, "c": False, "d": False, "e": True, "f": False, "g": True}
    assert "nepc_like" not in out and "ar_low" not in out
    assert out.loc["a", "specimen_date"] == pd.Timestamp(_day(100))      # lesional row, not background
    assert pd.isna(out.loc["c", "specimen_date"]) and pd.isna(out.loc["d", "specimen_date"])
    assert out.loc["d", "collection_date"] == pd.Timestamp(_day(400))


def test_load_oncopanel_ihc_rejects_bad_inputs():
    specimen, long = _tables([(1, "a", 100, "ne")])
    with pytest.raises(ValueError, match="duplicate"):
        il.load_oncopanel_ihc(pd.concat([specimen, specimen]), long)
    for col in ("NE_any_pos", "path_matched"):
        with pytest.raises(ValueError, match="lacks columns"):
            il.load_oncopanel_ihc(specimen.drop(columns=col), long)
    # The AR-axis / NEPC-like columns are no longer needed.
    il.load_oncopanel_ihc(specimen.drop(columns=["NEPC_ihc", "ARaxis_any_pos", "ARaxis_any_neg"]), long)
    s, l0 = _tables([(1, "a", 100, "none")])
    s["NE_any_pos"] = "true"                           # NE-positive without any stain call
    with pytest.raises(ValueError, match="Inconsistent"):
        il.load_oncopanel_ihc(s, l0)
    bad = long.copy(); bad.loc[bad["target"].eq("lesional"), "specimen_date"] = "not a date"
    with pytest.raises(ValueError, match="Unparseable"):
        il.load_oncopanel_ihc(specimen, bad)
    s = specimen.copy(); s["NE_any_pos"] = "maybe"
    with pytest.raises(ValueError, match="non-boolean"):
        il.load_oncopanel_ihc(s, long)
    with pytest.raises(FileNotFoundError):
        il.load_oncopanel_ihc("/nonexistent/spec.csv", long)


def test_load_oncopanel_ihc_reads_csv(tmp_path):
    specimen, long = _tables([(1, "a", 100, "ne")])
    specimen.to_csv(tmp_path / "s.csv", index=False); long.to_csv(tmp_path / "l.csv", index=False)
    # Pre-existing CSVs from the original scripts carry no version stamp; they are read as is.
    out = il.load_oncopanel_ihc(tmp_path / "s.csv", tmp_path / "l.csv")
    assert out["ne_pos"].tolist() == [True] and out["DFCI_MRN"].tolist() == [1]


def test_anchor_dates_rejects_conflicts():
    local = pd.DataFrame({"DFCI_MRN": [1, 1, 2], "TREATMENT_ANCHOR_DATE": ["2020-01-01"] * 2 + ["2021-05-05"]})
    assert il.anchor_dates(local).to_dict() == {1: pd.Timestamp("2020-01-01"), 2: pd.Timestamp("2021-05-05")}
    with pytest.raises(ValueError):
        il.anchor_dates(pd.DataFrame({"DFCI_MRN": [1, 1],
                                      "TREATMENT_ANCHOR_DATE": ["2020-01-01", "2020-02-01"]}))


# --------------------------------------------------------------------------- #
# Frame
# --------------------------------------------------------------------------- #
def test_window_boundaries():
    f = _frame([(1, "a", 90, "stain"), (2, "b", 91, "stain"), (3, "c", 3650, "stain"),
                (4, "d", 3651, "stain")], [1, 2, 3, 4, 5])
    assert f.loc[90, "ihc_future"].to_dict() == {1: 0, 2: 1, 3: 1, 4: 0, 5: 0}


def test_flags_prior_ne_and_attrition():
    specs = [
        (1, "a", 30, "ne"),           # prior NE-positive
        (1, "b", 200, "nepc"),        # and a future NE-positive one
        (2, "c", 200, "nepc"),
        (3, "d", 200, "ne"),
        (4, "e", 200, "unmatched"),   # never an event
        (5, "f", None, "ne"),         # stained but undated
        (6, "g", 200, "none"),        # matched, no stain
    ]
    f = _frame(specs, [1, 2, 3, 4, 5, 6]).loc[90]
    assert f["prior_ne_pos"].to_dict() == {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    assert f["ihc_future"].to_dict() == {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0}
    assert f["ne_pos_future"].to_dict() == {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0}
    assert f["unmatched_specimen_future"].to_dict() == {1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0}
    assert f["undated_ihc_specimen"].to_dict() == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0}

    sub = f.reset_index()
    assert set(il.outcome_population(sub, "ihc_any")["person_id"]) == {1, 2, 3, 4, 5, 6}
    assert set(il.outcome_population(sub, "ne_pos")["person_id"]) == {2, 3, 4, 5, 6}
    for outcome in il.LABEL_OUTCOMES:   # no labels: everyone kept, no events
        assert set(il.outcome_population(sub, outcome)["person_id"]) == {1, 2, 3, 4, 5, 6}
        assert sub[f"{outcome}_future"].sum() == 0
    with pytest.raises(ValueError):
        il.outcome_population(sub, "ne_pos_given_ihc")


def test_load_label_events_follows_compiler_rules():
    rows = [
        {"DFCI_MRN": "1.0", "nepc_status": "nepc", "nepc_date": _day(200)},
        {"DFCI_MRN": 2, "nepc_status": "nepc", "nepc_date": "garbage", "stated_nepc_dx_date": _day(300)},
        {"DFCI_MRN": 3, "nepc_status": "nepc"},                          # undated, no fallback
        {"DFCI_MRN": 4, "nepc_status": "non_nepc", "nepc_date": _day(10),  # negative: date ignored
         "is_avpc": False, "avpc_date": _day(50),
         "is_avpc_adjacent": True, "avpc_adjacent_date": _day(400)},
        {"DFCI_MRN": 5, "is_avpc": True, "avpc_date": _day(500),
         "is_avpc_adjacent": True, "avpc_adjacent_date": _day(300)},     # union -> earliest positive arm
        {"DFCI_MRN": 6, "is_avpc": None, "is_avpc_adjacent": None},      # unread -> not positive
        {"DFCI_MRN": 7, "is_avpc": "true", "stated_nepc_dx_date": _day(600)},   # AVPC undated -> fallback
    ]
    ev = il.load_label_events(_labels(rows)).set_index("DFCI_MRN")
    assert ev["nepc_llm_positive"].to_dict() == {1: True, 2: True, 3: True, 4: False, 5: False, 6: False, 7: False}
    assert ev.loc[1, "nepc_llm_date"] == pd.Timestamp(_day(200))
    assert ev.loc[2, "nepc_llm_date"] == pd.Timestamp(_day(300))
    assert ev.loc[2, "nepc_llm_date_source"] == "stated_dx_fallback"
    assert pd.isna(ev.loc[3, "nepc_llm_date"]) and ev.loc[3, "nepc_llm_date_source"] is None
    assert pd.isna(ev.loc[4, "nepc_llm_date"])
    assert ev["avpc_positive"].to_dict() == {1: False, 2: False, 3: False, 4: False, 5: True, 6: False, 7: True}
    assert ev["avpc_or_adjacent_positive"].to_dict() == {1: False, 2: False, 3: False, 4: True, 5: True,
                                                         6: False, 7: True}
    assert ev.loc[4, "avpc_or_adjacent_date"] == pd.Timestamp(_day(400))   # negative AVPC arm's date ignored
    assert ev.loc[5, "avpc_date"] == pd.Timestamp(_day(500))
    assert ev.loc[5, "avpc_or_adjacent_date"] == pd.Timestamp(_day(300))
    assert ev.loc[7, "avpc_date"] == pd.Timestamp(_day(600))
    with pytest.raises(ValueError, match="lack"):
        il.load_label_events(_labels(rows).drop(columns="is_avpc_adjacent"))
    with pytest.raises(ValueError, match="one nonmissing"):
        il.load_label_events(_labels(rows + rows[:1]))


def test_label_outcome_flags_window_and_exclusions():
    rows = [
        {"DFCI_MRN": 1, "nepc_status": "nepc", "nepc_date": _day(30)},     # prior -> excluded
        {"DFCI_MRN": 2, "nepc_status": "nepc", "nepc_date": _day(91)},     # first future day
        {"DFCI_MRN": 3, "nepc_status": "nepc", "nepc_date": _day(3651)},   # beyond the cap -> non-event
        {"DFCI_MRN": 4, "nepc_status": "nepc"},                            # undated -> excluded
        {"DFCI_MRN": 5, "is_avpc": True, "avpc_date": _day(3650),          # last future day
         "is_avpc_adjacent": True, "avpc_adjacent_date": _day(60)},        # but adjacent is prior
        {"DFCI_MRN": 99, "nepc_status": "nepc", "nepc_date": _day(200)},   # not scored: ignored
    ]                                                                      # 6: no label row -> non-event
    labels = il.load_label_events(_labels(rows))
    f = _frame([(6, "z", 200, "none")], [1, 2, 3, 4, 5, 6], labels=labels).loc[90]
    assert f["nepc_llm_future"].to_dict() == {1: 0, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0}
    assert f["prior_nepc_llm"].to_dict() == {1: 1, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
    assert f["undated_nepc_llm"].to_dict() == {1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 0}
    assert f["avpc_future"].to_dict() == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0}
    assert f["avpc_or_adjacent_future"].to_dict() == {i: 0 for i in range(1, 7)}
    assert f["prior_avpc_or_adjacent"].to_dict() == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 0}
    sub = f.reset_index()
    assert set(il.outcome_population(sub, "nepc_llm")["person_id"]) == {2, 3, 5, 6}
    assert set(il.outcome_population(sub, "avpc")["person_id"]) == {1, 2, 3, 4, 5, 6}
    assert set(il.outcome_population(sub, "avpc_or_adjacent")["person_id"]) == {1, 2, 3, 4, 6}
    counts = il._counts(sub, {}, None)
    assert counts["n_nepc_llm"] == 4 and counts["events_nepc_llm"] == 1
    assert counts["n_prior_nepc_llm"] == 1 and counts["n_undated_nepc_llm"] == 1


def test_landmark_changes_prior_vs_future():
    f = _frame([(1, "a", 100, "ne")], [1], landmarks=(0, 180))
    assert f.loc[(0, 1), "ne_pos_future"] == 1 and f.loc[(0, 1), "prior_ne_pos"] == 0
    assert f.loc[(180, 1), "ne_pos_future"] == 0 and f.loc[(180, 1), "prior_ne_pos"] == 1


def test_specimen_of_unscored_patient_is_ignored():
    f = _frame([(1, "a", 100, "ne"), (99, "z", 100, "ne")], [1])
    assert f.index.get_level_values("person_id").tolist() == [1]


@pytest.mark.parametrize("missing_patient", [True])
def test_missing_anchor_fails_even_without_specimens(missing_patient):
    specimen, long = _tables([(1, "a", 100, "ne")])
    spec = il.load_oncopanel_ihc(specimen, long)
    scores = pd.DataFrame({"person_id": [1, 2], "landmark_days": 0, "risk_score": [0.1, 0.2]})
    anchors = pd.Series({1: ANCHOR})
    with pytest.raises(ValueError, match="lack an ADT anchor"):
        il.build_ihc_frame(scores, spec, (0,), anchors=anchors, labels=NO_LABELS)


# --------------------------------------------------------------------------- #
# LR driver
# --------------------------------------------------------------------------- #
def _synthetic(n=600, seed=3):
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    ihc = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.0 * risk))))
    ne = ihc * rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.0 * risk))))
    prior = (rng.random(n) < 0.03).astype(int)
    frame = pd.DataFrame({
        "person_id": np.arange(n), "landmark_days": 0, "risk_score": risk * 3 + 10,
        "ihc_future": ihc, "ne_pos_future": ne * (1 - prior), "prior_ne_pos": prior,
        "unmatched_specimen_future": 0, "undated_ihc_specimen": 0,
    })
    for o in il.LABEL_OUTCOMES:
        event = rng.binomial(1, 1 / (1 + np.exp(-(-1.0 + 1.0 * risk))))
        prior_o, undated_o = (rng.random(n) < 0.03).astype(int), (rng.random(n) < 0.02).astype(int)
        frame[f"{o}_future"] = event * (1 - prior_o) * (1 - undated_o)
        frame[f"prior_{o}"], frame[f"undated_{o}"] = prior_o, undated_o
    return frame


def test_run_ihc_lr_recovers_signal_and_counts():
    frame = _synthetic()
    frame.loc[0, "risk_score"] = np.nan
    models, coefs, counts = il.run_ihc_lr(frame, {"all": None}, (0,), n_bootstrap=20)
    assert list(models.columns) == il.MODEL_COLUMNS and list(counts.columns) == il.COUNT_COLUMNS
    assert models["outcome"].tolist() == list(il.OUTCOMES)
    assert (models["auc"] > 0.6).all() and (models["auc_lo"] <= models["auc"]).all()
    assert (models["auc_raw_score"] > 0.6).all()
    assert (coefs["term"] == "RISK_Z").all() and (coefs["odds_ratio"] > 1).all()
    c = counts.iloc[0]
    assert c["n_at_risk"] == len(frame) - 1
    assert c["n_ne_pos"] == c["n_at_risk"] - c["n_prior_ne_pos"]
    assert c["events_ne_pos"] <= c["n_ihc_future"]
    sub = frame[frame["risk_score"].notna()]
    for o in il.LABEL_OUTCOMES:
        excluded = (sub[f"prior_{o}"].eq(1) | sub[f"undated_{o}"].eq(1)).sum()
        assert c[f"n_{o}"] == c["n_at_risk"] - excluded
        assert c[f"events_{o}"] == c[f"n_{o}_future"]
        row = models.set_index("outcome").loc[o]
        assert row["n"] == c[f"n_{o}"] and row["events"] == c[f"events_{o}"]


def test_few_events_gives_count_only_row():
    frame = _synthetic(n=100)
    frame["nepc_llm_future"] = 0
    frame.loc[:2, "nepc_llm_future"] = 1
    frame[["prior_nepc_llm", "undated_nepc_llm"]] = 0
    frame["avpc_future"] = 0
    models, coefs, _ = il.run_ihc_lr(frame, {"all": None}, (0,), n_bootstrap=0)
    for outcome in ("nepc_llm", "avpc"):
        row = models.set_index("outcome").loc[outcome]
        assert "fewer than 5" in row["note"] and pd.isna(row["auc"])
        assert outcome not in set(coefs["outcome"])


def test_cohort_restriction():
    frame = _synthetic()
    _, _, counts = il.run_ihc_lr(frame, {"sub": set(range(100))}, (0,), n_bootstrap=0)
    assert counts.iloc[0]["n_at_risk"] == 100 and counts.iloc[0]["n_cohort_list"] == 100


def test_run_ihc_lr_oof_predictions_per_outcome():
    frame = _synthetic()
    models, _, _, preds = il.run_ihc_lr(frame, {"all": None}, (0,), n_bootstrap=0, return_predictions=True)
    assert list(preds.columns) == il.PREDICTION_COLUMNS
    for outcome, col in il.OUTCOMES.items():
        p = preds[preds["outcome"].eq(outcome)]
        pop = il.outcome_population(frame, outcome)
        assert len(p) == len(pop) and p["event"].sum() == pop[col].sum()
        assert p["oof_prob"].between(0, 1).all()


def test_marker_frequency():
    specimen, _ = _tables([(1, "a", 100, "nepc"), (2, "b", 100, "stain"), (3, "c", 100, "unmatched")])
    specimen.loc[2, "p63"] = "positive"            # unmatched: ignored
    out = il.marker_frequency(specimen).set_index("marker")
    assert out.loc["Synaptophysin"].tolist() == [1, 1, 1]
    assert out.loc["p63"].tolist() == [1, 0, 0]
    assert out.loc["NKX3.1"].tolist() == [1, 0, 1]


def test_load_oncopanel_patients(tmp_path):
    p = tmp_path / ihc_paths.ONCOPANEL_SPECIMEN_FILE
    pd.DataFrame({"MRN_INT": [3, 3, 7, None], "UNIQUE_SAMPLE_ID": ["a", "b", "c", "d"],
                  "path_matched": [True, False, True, False]}).to_csv(p, index=False)
    assert il.load_oncopanel_patients(p) == {3, 7}          # matched or not; one row per specimen
    with pytest.raises(FileNotFoundError, match="step-2"):
        il.load_oncopanel_patients(tmp_path / "missing.csv")
    pd.DataFrame({"MRN_INT": []}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="No patients"):
        il.load_oncopanel_patients(p)
