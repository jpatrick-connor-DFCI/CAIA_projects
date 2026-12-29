import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from COMPASS.federated_models import table1_per_site as t1

ANCHOR = pd.Timestamp("2015-01-01")


def day(n):
    return ANCHOR + np.timedelta64(int(n), "D")


def stage2():
    """Two rows per patient, as the long Stage-2 file has."""
    rows = [
        # id, age, last contact day, death, platinum (day), nepc (day), avpc (day)
        (1, 60.0, 400, 0, None, None, None),
        (2, 70.0, 100, 1, 300, 50, None),     # platinum after last contact: follow-up ends at 300
        (3, 80.0, 900, 0, -10, None, 20),     # platinum before ADT is not an event after day 0
        (4, np.nan, None, 0, 200, None, None),  # last contact missing: follow-up ends at platinum
        (5, 65.0, 0, 1, None, -5, None),      # in the cohort with zero follow-up
    ]
    out = []
    for pid, age, last, death, plat, nepc, avpc in rows:
        base = dict(DFCI_MRN=pid, TREATMENT_ANCHOR_DATE=ANCHOR, AGE_AT_TREATMENTSTART=age,
                    LAST_CONTACT_DATE=pd.NaT if last is None else day(last), DEATH=death,
                    PLATINUM=int(plat is not None),
                    PLATINUM_DATE=day(last) if plat is None and last is not None else
                    (pd.NaT if plat is None else day(plat)),  # non-events are back-filled upstream
                    NEPC_T1_T2_T3=int(nepc is not None), NEPC_T1_T2_T3_DATE=pd.NaT if nepc is None else day(nepc),
                    AVPC=int(avpc is not None), AVPC_DATE=pd.NaT if avpc is None else day(avpc))
        out += [dict(base, LAB_NAME="PSA"), dict(base, LAB_NAME="Testosterone")]
    return pd.DataFrame(out)


def federated_dir(tmp_path):
    d = tmp_path / "adt"
    d.mkdir()
    chars = pd.DataFrame([
        dict(analysis_label="adt", exclusion="none", scope="within_site", site_name="site-a",
             characteristic="patients", level="", n=10, denominator=10, status="ok"),
        dict(analysis_label="adt", exclusion="none", scope="within_site", site_name="site-a",
             characteristic="race", level="White", n=7, denominator=10, percent=70.0, status="ok"),
        dict(analysis_label="adt", exclusion="none", scope="pooled", site_name="",
             characteristic="patients", level="", n=10, denominator=10, status="ok"),
        dict(analysis_label="adt", exclusion="none", scope="pooled", site_name="",
             characteristic="race", level="White", n=7, denominator=10, percent=70.0,
             status="partial: not in data at site-b"),
    ])
    follow = pd.DataFrame([
        dict(scope="pooled", site_name="", n_patients=10, q1_years=1.0, median_years=2.0, q3_years=3.0,
             status="ok"),
        dict(scope="within_site", site_name="site-a", n_patients=10, q1_years=1.0, median_years=2.0,
             q3_years=3.0, status="ok")])
    files = {}
    for name, frame in (("site_characteristics.csv", chars), ("followup_summary.csv", follow)):
        frame.to_csv(d / name, index=False)
        files[name] = dict(path=name, sha256=hashlib.sha256((d / name).read_bytes()).hexdigest())
    (d / "manifest.json").write_text(json.dumps(dict(output_files=files)))
    return d


def test_dfci_column_definitions(tmp_path):
    path = tmp_path / "stage2.csv"
    stage2().to_csv(path, index=False)
    patients = t1.read_patients(path)
    demo = pd.DataFrame({"DFCI_MRN": [1, 2, 3], "Race": ["White", "Asian", " "]})
    gleason = pd.Series([6, 7, 9, np.nan, 3.5], index=patients.DFCI_MRN)
    rows = t1.dfci_rows(patients, demo.rename(columns={"Race": "race"}), gleason)
    get = lambda c, level="": rows[(rows.characteristic == c) & (rows.level == level)].iloc[0]
    assert get("patients").n == 5
    age = get("age_at_adt_years")
    assert age.n == 4 and age["median"] == pytest.approx(np.quantile([60, 70, 80, 65], .5))
    follow = get("followup_years")
    expected = np.array([400, 300, 900, 200, 0]) / 365.25
    assert follow.n == 5
    np.testing.assert_allclose(follow[["q1", "median", "q3"]].astype(float),
                               np.quantile(expected, [.25, .5, .75]))
    assert get("race", "White").n == 1 and get("race", "Unknown").n == 3
    assert get("ethnicity").status == "not_in_site_data"
    assert get("gleason_before_adt", "Gleason <=6").n == 1
    assert get("gleason_before_adt", "Gleason 8-10").n == 1
    assert get("gleason_before_adt", "Unknown").n == 2
    assert get("deceased", "yes").n == 2
    assert get("platinum_events", "yes").n == 2      # patient 3's pre-ADT platinum excluded
    assert get("nepc_t1_t3_events", "yes").n == 1
    assert get("avpc_events", "yes").n == 1
    assert get("deceased", "yes").percent == pytest.approx(40.0)


def test_demographics_reader_and_conflicts(tmp_path):
    path = tmp_path / "demo.csv"
    pd.DataFrame({"dfci_mrn": [1, 1, 2], "RACE": ["White", "White", None],
                  "Ethnicity": ["Not Hispanic", None, "Hispanic"]}).to_csv(path, index=False)
    demo = t1.read_demographics(path)
    assert list(demo.columns) == ["DFCI_MRN", "race", "ethnicity"] and len(demo) == 2
    pd.DataFrame({"DFCI_MRN": [1, 1], "race": ["White", "Asian"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Conflicting"):
        t1.read_demographics(path)


def test_build_merges_federated_sites_and_exports(tmp_path):
    path = tmp_path / "stage2.csv"
    stage2().to_csv(path, index=False)
    long, wide = t1.build(path, federated_dir=federated_dir(tmp_path))
    assert list(wide.columns) == ["characteristic", "level", "site-a", "Federated pooled", t1.DFCI_SITE]
    race = wide[(wide.characteristic == "race") & (wide.level == "White")].iloc[0]
    assert race["site-a"] == "7 (70.0%)" and race["Federated pooled"] == "7 (70.0%)†"
    follow = wide[wide.characteristic == "followup_years"].iloc[0]
    assert follow["site-a"] == "2.0 (1.0–3.0)"
    gleason = wide[wide.characteristic == "gleason_before_adt"]
    assert (gleason["site-a"] == "NA").all()
    assert wide.characteristic.iloc[0] == "patients"
    out = t1.export(long, wide, tmp_path / "out", dict(data=path))
    assert (out / "table1_per_site.md").read_text().startswith("| characteristic | level |")
    (tmp_path / "adt" / "followup_summary.csv").write_text("tampered\n")
    with pytest.raises(ValueError, match="checksum"):
        t1.federated_rows(tmp_path / "adt")


def test_cluster_export_then_local_merge_matches_direct_build(tmp_path):
    path = tmp_path / "stage2.csv"
    stage2().to_csv(path, index=False)
    fed = federated_dir(tmp_path)
    written = t1.export_dfci(t1.dfci_table(path), tmp_path / "cluster", dict(data=path))
    merged_long, merged = t1.build(dfci_long=written, federated_dir=fed)
    direct_long, direct = t1.build(path, federated_dir=fed)
    pd.testing.assert_frame_equal(merged, direct)
    pd.testing.assert_frame_equal(merged_long, direct_long)
    with pytest.raises(ValueError, match="exactly one"):
        t1.build(path, dfci_long=written)


def test_notebook_04_table1_cell_runs(tmp_path):
    from pathlib import Path
    import os
    path = tmp_path / "stage2.csv"
    stage2().to_csv(path, index=False)
    nb = json.loads((Path(__file__).resolve().parents[1] /
                     "COMPASS/notebooks/manuscript/04_federated_transfer.ipynb").read_text())
    code = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "table1_dfci_run")
    ns = dict(RUN={"table_1": True}, display=lambda *_: None, os=os, OUTPUT_DIR=tmp_path, DATA_PATH=path, GLEASON_PATH=None)
    exec(compile(code, "table1_dfci_run", "exec"), ns)
    rows = pd.read_csv(tmp_path / "table1" / "table1_dfci_long.csv")
    assert rows.loc[rows.characteristic.eq("patients"), "n"].item() == 5
    assert json.loads((tmp_path / "table1" / "table1_dfci_sources.json").read_text())["data"] == str(path)
