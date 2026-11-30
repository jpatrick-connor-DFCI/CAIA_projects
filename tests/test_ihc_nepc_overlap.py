"""Patient identity, unknown labels, time windows, and notebook integration."""
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from COMPASS.multivariable_models import ihc_lr as il
from COMPASS.multivariable_models import ihc_nepc_overlap as ino

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = pd.Timestamp("2020-01-01")


def day(n):
    return (ANCHOR + pd.Timedelta(days=n)).strftime("%Y-%m-%d")


def labels():
    rows = []
    for pid, tier in ((1, "t1"), (2, "t3"), (3, "t4"), (4, None), (5, None)):
        row = {"DFCI_MRN": f"{pid}.0", "nepc_review_status": "ok" if pid != 4 else "partial",
               "nepc_status": "nepc" if pid in (1, 2) else "non_nepc" if pid == 3 else None,
               "has_stated_nepc_dx": pid == 1 if pid != 4 else None,
               "stated_nepc_dx_date": day(200) if pid == 1 else None,
               "stated_nepc_dx_date_precision": "day" if pid == 1 else None,
               "nepc_date": day(200) if pid in (1, 2) else None,
               # 2: AVPC at day 100 (future at landmark 0, prior at 180); 3: undated AVPC-adjacent.
               "is_avpc": pid == 2 if pid != 4 else None, "avpc_date": day(100) if pid == 2 else None,
               "is_avpc_adjacent": pid == 3 if pid != 4 else None, "avpc_adjacent_date": None}
        for t in ino.TIERS:
            row[f"nepc_{t}"] = t == tier if pid != 4 else None
            row[f"nepc_{t}_date"] = day(200) if t == tier else None
            row[f"nepc_{t}_date_precision"] = "day" if t == tier else None
        rows.append(row)
    return pd.DataFrame(rows)


def inputs():
    # 1 has a prior NE-positive specimen and a future NE-positive one.
    # 2 has negative then positive samples; 3 has equivocal testing;
    # 4 is unmatched; 5 has undated positive IHC; 6 has no label row.
    specs = [(1, "a", 0, "positive"), (1, "b", 150, "positive"),
             (2, "c", 100, "negative"), (2, "d", 220, "positive"),
             (3, "e", 100, "equivocal"), (4, "f", 100, None),
             (5, "g", None, "positive"), (6, "h", 3650, "negative")]
    raw, lng = [], []
    for pid, sid, dt, call in specs:
        raw.append({"MRN_INT": pid, "UNIQUE_SAMPLE_ID": sid, "path_matched": pid != 4,
                    "NE_any_pos": call == "positive", "NEPC_ihc": sid == "b",
                    "NE_stained": call is not None, "ARaxis_any_pos": sid == "d",
                    "ARaxis_any_neg": sid == "b",
                    "ihc_phenotype": "unused", "collection_date": day(dt or 0),
                    **{m: call if m == "Synaptophysin" else None for m in ino.NE_MARKERS}})
        if pid != 4:
            lng.append({"UNIQUE_SAMPLE_ID": sid, "target": "lesional",
                        "specimen_date": day(dt) if dt is not None else None})
    raw, lng = pd.DataFrame(raw), pd.DataFrame(lng)
    spec = il.load_oncopanel_ihc(raw, lng)
    scores = pd.DataFrame([{"person_id": pid, "landmark_days": lm, "risk_score": pid / 10}
                           for lm in (0, 180) for pid in range(1, 8)])
    anchors = pd.Series(ANCHOR, index=range(1, 8))
    frame = il.build_ihc_frame(scores, spec, (0, 180), anchors=anchors,
                               labels=il.load_label_events(labels()))
    return raw, lng, spec, scores, anchors, frame


def linkage():
    raw, _, spec, _, anchors, frame = inputs()
    return ino.build_linkage(frame, ino.enrich_specimens(spec, raw), ino.load_labels(labels()),
                             anchors, {"all": None})


def test_unknown_reviews_and_explicit_dx_are_not_reference_negatives():
    overall, _ = linkage()
    p = overall.set_index("person_id")
    assert p.loc[1, "tier_group"] == "t1" and p.loc[1, "dx_status"] == "explicit_dx"
    assert p.loc[2, "tier_group"] == "t3" and p.loc[2, "no_definitive_or_explicit_dx"]
    assert p.loc[3, "tier_group"] == "t4"
    assert p.loc[4, "dx_status"] == p.loc[6, "dx_status"] == "unknown"
    assert not p.loc[[4, 6], "no_definitive_or_explicit_dx"].any()
    assert not p.loc[6, "label_present"]


def test_tested_status_and_exact_lr_populations():
    overall, lr = linkage()
    p = overall.set_index("person_id")
    assert p.loc[2, "ihc_state"] == "NE_positive"  # positive overrides earlier negative
    assert p.loc[3, "ihc_state"] == "NE_tested_unresolved"
    assert p.loc[4, "ihc_state"] == "no_observed_IHC"
    assert p.loc[5, "ne_pos"]
    assert p.loc[6, "ihc_state"] == "NE_tested_negative"
    assert len(lr.query("landmark_days == 0 and population == 'ihc_any'")) == 7
    assert len(lr.query("landmark_days == 0 and population == 'ne_pos'")) == 6
    assert not lr.query("person_id == 5")["ne_pos"].any()  # undated never future
    assert lr.query("person_id == 6")["ne_negative"].all()  # upper cap inclusive
    assert not lr.query("person_id == 7")["ihc_any"].any()  # no specimens, kept
    assert not lr.query("person_id == 1 and landmark_days == 180")["ihc_any"].any()
    assert lr.query("person_id == 1")["tier_group"].eq("t1").all()  # full-record dx


def test_undated_positive_diagnosis_survives():
    labs = labels()
    labs.loc[0, "nepc_t1_date"] = None
    labels_loaded = ino.load_labels(labs)
    assert labels_loaded.loc[0, "nepc_t1"]  # undated positive survives


def test_validation_and_group_denominators():
    with pytest.raises(ValueError, match="four-tier"):
        ino.load_labels(labels().drop(columns="nepc_t4"))
    with pytest.raises(ValueError, match="one nonmissing"):
        ino.load_labels(pd.concat([labels(), labels().iloc[:1]]))
    overall, lr = linkage()
    overlap, groups = ino.summarize(pd.concat([overall, lr], ignore_index=True))
    assert overlap.groupby(ino.STRATA)["pct_population"].sum().round(6).eq(100).all()
    assert overlap.groupby([*ino.STRATA, "ihc_state"])["pct_within_ihc_state"].sum().round(6).eq(100).all()
    assert overlap.groupby([*ino.STRATA, "tier_group", "dx_status"])["pct_within_tier_dx"].sum().round(6).eq(100).all()
    g = groups.query("population == 'all_oncopanel'").set_index("group")
    assert g.loc["NE_positive_with_T2_T3_without_dx", "n"] == 1
    assert g.loc["missing_labels", "n"] == 1
    assert g.loc["all_patients", "n"] == 6
    assert g.loc["all_patients", "n_scored"] == 0


def test_empty_lr_population_and_cohort_membership():
    raw, _, spec, _, anchors, frame = inputs()
    _, lr = ino.build_linkage(frame, ino.enrich_specimens(spec, raw), ino.load_labels(labels()),
                              anchors, {"single": {1}, "empty": {999}})
    assert set(lr["person_id"]) == {1}
    assert set(lr["population"]) == {"ihc_any", *il.LABEL_OUTCOMES}  # prior NE+ removes 1 from ne_pos only


def test_label_outcomes_in_frame_and_linkage():
    *_, frame = inputs()
    f = frame.set_index(["landmark_days", "person_id"])
    assert f.loc[0, "nepc_llm_future"].to_dict() == {1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    assert f.loc[0, "avpc_future"].to_dict() == {1: 0, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    assert f.loc[180, "prior_avpc"].to_dict() == {1: 0, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    assert f.loc[0, "undated_avpc_or_adjacent"].to_dict() == {1: 0, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0}
    _, lr = linkage()
    pop = lambda o, lm: set(lr.query("population == @o and landmark_days == @lm")["person_id"])  # noqa: E731
    assert pop("avpc", 0) == set(range(1, 8)) and pop("avpc", 180) == set(range(1, 8)) - {2}
    assert pop("avpc_or_adjacent", 0) == set(range(1, 8)) - {3}


def test_notebook_runs_with_synthetic_inputs(tmp_path, monkeypatch):
    """Execute actual notebook cells, using temporary cluster-layout inputs."""
    pytest.importorskip("pyarrow")
    raw, lng, _, scores, _, _ = inputs()
    data = tmp_path / "CAIA" / "COMPASS"
    results = data / "ihc_extraction" / "results"
    results.mkdir(parents=True)
    raw.to_csv(results / "oncopanel_prostate_specimen_ihc.csv", index=False)
    lng.to_csv(results / "oncopanel_prostate_ihc_long.csv", index=False)
    subtype = tmp_path / "LLM_annotations" / "LLM_primary_subtype" / "primary_subtype_labels.parquet"
    subtype.parent.mkdir(parents=True)
    labels().to_parquet(subtype, index=False)
    score_path = data / "rhino_data_v2" / "federated_transfer_adt_no_DFCI" / "all_models" / "transfer_scores.csv"
    score_path.parent.mkdir(parents=True)
    scores.assign(endpoint="nepc", model_family="xgboost_cox", config="both", event=0).to_csv(score_path, index=False)
    pd.DataFrame({"DFCI_MRN": range(1, 8), "TREATMENT_ANCHOR_DATE": day(0)}).to_csv(
        data / "longitudinal_prediction_data_adt.csv", index=False)
    cp = types.ModuleType("compass_pipeline")
    cp.PROJECT_ROOT, cp._PROFILE_OUTPUT_ROOT = ROOT, data
    monkeypatch.setitem(sys.modules, "compass_pipeline", cp)
    monkeypatch.setenv("COMPASS_IHC_EXTRACTION_ROOT", str(results.parent))
    monkeypatch.delenv("COMPASS_RHINO_ROOT", raising=False)
    monkeypatch.delenv("COMPASS_SUBTYPE_LABELS_PATH", raising=False)
    out = data / "ihc_extraction" / "lr"
    out.mkdir(parents=True)
    (out / "lr_models.csv").write_text("stale\n")         # existing output: overwritten by default
    (out / "ihc_nepc_timing.csv").write_text("stale\n")   # retired output: removed
    (out / "unrelated.txt").write_text("keep\n")          # not a notebook output: untouched
    nb = json.loads((ROOT / "COMPASS/notebooks/text_interpretability/post_landmark/11_LR_for_IHC.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

    def run(overwrite=None):
        ns = {}
        old_path = sys.path.copy()
        try:
            for i, src in enumerate(code):
                if i == 0 and overwrite is not None:
                    src = src.replace("OVERWRITE   = True", f"OVERWRITE   = {overwrite}")
                exec(compile(src, f"cell_{i}", "exec"), ns)
        finally:
            sys.path[:] = old_path
        return ns

    ns = run()
    assert ns["OVERWRITE"] is True
    assert (out / "lr_models.csv").read_text() != "stale\n"
    assert not (out / "ihc_nepc_timing.csv").exists()
    assert (out / "unrelated.txt").read_text() == "keep\n"
    with pytest.raises(FileExistsError, match="OVERWRITE"):
        run(overwrite=False)
    assert (out / "lr_models.csv").exists()
    assert set(ns["models"]["outcome"]) == set(il.OUTCOMES)
    assert set(ns["lr_linkage"]["population"]) == set(il.OUTCOMES)
    assert 7 not in set(ns["lr_linkage"]["person_id"])  # OncoPanel restriction retained
    assert ns["LANDMARKS"] == (0, 180)
    assert (out / "ihc_nepc_overlap.csv").exists()
    assert len(pd.read_parquet(out / "ihc_nepc_all_oncopanel_patients.parquet")) == 6
    meta = json.loads((out / "ihc_nepc_overlap_meta.json").read_text())
    assert "near_diagnosis_days" not in meta and len(meta["subtype_sha256"]) == 64
    assert not (out / "ihc_nepc_timing.csv").exists()
