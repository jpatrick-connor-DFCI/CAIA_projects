import sys
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from COMPASS.multivariable_models import ihc_lr as il  # noqa: E402
from COMPASS.multivariable_models import ihc_lr_v2 as il2  # noqa: E402
from COMPASS.prostate_ihc import extract_prostate_ihc as ex  # noqa: E402
from COMPASS.prostate_ihc import extract_prostate_ihc_v2 as ex2  # noqa: E402
from COMPASS.prostate_ihc import oncopanel_ihc as op  # noqa: E402
from COMPASS.prostate_ihc import oncopanel_ihc_v2 as op2  # noqa: E402
from COMPASS.prostate_ihc import paths as ihc_paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _calls(sentence):
    return [(c["marker_norm"], c["result"]) for c in ex2.parse_sentence(sentence)]


# The four v1 misreads (tests/test_prostate_ihc.py::test_polarity_original_behaviour) are read correctly in v2.
@pytest.mark.parametrize("sentence, expected", [
    ("Tumor cells are positive for PSMA.", [("PSMA", "positive")]),
    ("PTEN: lost in tumor cells.", [("PTEN", "lost")]),
    ("Negative for AMACR.", [("AMACR", "negative")]),
    ("AMACR mentioned.", []),
    ("PSMA staining is negative.", [("PSMA", "negative")]),
    ("PSMA expression is absent.", [("PSMA", "negative")]),
    ("Loss of PTEN expression.", [("PTEN", "lost")]),
    ("Synaptophysin positive, PSMA staining is pending.", [("Synaptophysin", "positive")]),
    ("Tumor cells are positive for synaptophysin and chromogranin and negative for PSA and NKX3.1.",
     [("Synaptophysin", "positive"), ("Chromogranin", "positive"), ("PSA", "negative"), ("NKX3.1", "negative")]),
    ("The tumor is positive for neuroendocrine markers and negative for prostatic markers (PSA, NKX3.1).",
     [(ex2.NE_GROUP, "positive"), (ex2.AR_GROUP, "negative"), ("PSA", "negative"), ("NKX3.1", "negative")]),
    ("Synaptophysin (+), chromogranin (-), CD56+.",
     [("Synaptophysin", "positive"), ("Chromogranin", "negative"), ("CD56", "positive")]),
    ("No synaptophysin or chromogranin staining is identified.",
     [("Synaptophysin", "negative"), ("Chromogranin", "negative")]),
    ("Immunostains for INSM1, ASCL1 and DLL3 were performed and show diffuse positivity.",
     [("INSM1", "positive"), ("ASCL1", "positive"), ("DLL3", "positive")]),
    ("HOXB13 is retained, NKX3.1 is not expressed.", [("HOXB13", "positive"), ("NKX3.1", "negative")]),
    ("Tumor is AR-negative and synaptophysin-positive.", [("AR", "negative"), ("Synaptophysin", "positive")]),
    ("Strong androgen receptor expression is seen.", [("AR", "positive")]),
    ("Synaptophysin was performed.", []),
    ("Stains for synaptophysin and chromogranin were performed.", []),
    ("PSMA PET was positive.", []),
])
def test_polarity_v2(sentence, expected):
    assert _calls(sentence) == expected


def test_weak_focal_and_background_flags():
    (ar, psa) = ex2.parse_sentence("AR shows weak focal staining, while PSA is negative.")
    assert (ar["marker_norm"], ar["result"], ar["weak_focal"]) == ("AR", "positive", True)
    assert (psa["result"], psa["weak_focal"]) == ("negative", False)
    (cg,) = ex2.parse_sentence("Chromogranin highlights scattered benign neuroendocrine cells.")
    assert cg["result"] == "positive" and cg["background"]
    assert not ex2.parse_sentence("Synaptophysin is diffusely positive.")[0]["background"]


def test_serum_psa_skipped_in_diagnosis_text():
    assert ex2.parse_sentence("PSA 12.3 ng/ml.", skip_serum_psa=True) == []
    assert ex2.parse_sentence("Serum PSA was negative.", skip_serum_psa=True) == []


@pytest.mark.parametrize("text, expected", [
    ("Prostate, biopsy: small cell carcinoma.", True),
    ("High-grade neuroendocrine carcinoma, small cell type.", True),
    ("Adenocarcinoma with neuroendocrine differentiation.", True),
    ("Non-small cell carcinoma.", False),
    ("Negative for small cell carcinoma.", False),
    ("Small cell carcinoma cannot be excluded.", False),
    ("Small cell carcinoma, consistent with lung primary.", False),
    ("History of small cell carcinoma.", False),
    ("Well differentiated neuroendocrine tumor.", False),
])
def test_ne_histology_text(text, expected):
    assert ex2.ne_histology_text(text) is expected


def test_default_paths_v2(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPASS_IHC_EXTRACTION_ROOT", str(tmp_path / "ihc"))
    monkeypatch.delenv("COMPASS_IHC_EXTRACTION_V2_ROOT", raising=False)
    v1, v2 = ihc_paths.default_paths(), ex2.default_paths_v2()
    assert (v2.v1_intermediate_dir, v2.v1_results_dir) == (v1.intermediate_dir, v1.results_dir)
    assert not hasattr(v2, "pathology_dir") and not hasattr(v2, "parquet_dir")
    assert v2.intermediate_dir == tmp_path / "ihc" / "v2" / "intermediate"
    assert v2.results_dir == tmp_path / "ihc" / "v2" / "results"
    monkeypatch.setenv("COMPASS_IHC_EXTRACTION_V2_ROOT", str(tmp_path / "elsewhere"))
    assert ex2.default_paths_v2().results_dir == tmp_path / "elsewhere" / "results"


# --------------------------------------------------------------------------- #
# Synthetic end-to-end (own copy of the v1 fixture, plus v2 cases)
# --------------------------------------------------------------------------- #
def _sample(mrn, acc, organ, histology, dx_text, date, part="A"):
    return {"MRN_INT": mrn, "DFCI_MRN": mrn, "ACCESSION": acc, "PART": part, "SPEC_DATE": date,
            "OUTSIDE_SPECIMEN_DATE": None, "OUTSIDE_SPECIMEN_ID": None, "site": organ, "organ": organ,
            "procedure": "biopsy", "category": "malignant", "histology": histology, "metastatic": organ != "prostate",
            "grade_gleason": None, "grade_grade_group": None, "RAW_TEXT": dx_text, "LATEST_VERSION": True}


def _ihc(mrn, acc, marker, result, text, target="lesional", doc="D", part="A", qualifier=None):
    return {"MRN_INT": mrn, "DFCI_MRN": mrn, "ACCESSION": acc, "PART": part, "SPEC_DATE": f"202{mrn % 10}-02-01",
            "OUTSIDE_SPECIMEN_DATE": None, "RPT_DATE": "2021-01-01", "DOC_ID": f"{doc}{mrn}", "method": "ihc",
            "target": target, "marker": marker, "result": result, "qualifier": qualifier, "pct": None, "score": None,
            "RAW_TEXT": text, "LATEST_VERSION": True}


def _df(rows):
    df = pl.DataFrame(rows)
    return df.with_columns([pl.col(c).cast(pl.Float64 if c == "pct" else pl.Utf8)
                            for c, t in df.schema.items() if t == pl.Null])


def _cdm(mrn, uid, block, date, cancer="Prostate Cancer"):
    return {"MRN_INT": mrn, "UNIQUE_SAMPLE_ID": uid, "SAMPLE_ID": uid.replace("U", "S"), "BLOCK_ACCESSION_NBR": block,
            "CANCER_TYPE": cancer, "PRIMARY_CANCER_DIAGNOSIS": "Prostate", "ORIGINAL_PATH_DIAGNOSIS": "Adenocarcinoma",
            "SAMPLE_COLLECTION_DT": date}


L1 = "Synaptophysin positive; NKX3.1 and PSA negative. PTEN is lost."
L2 = "Synaptophysin positive, NKX3.1 positive."
L3 = "p63 negative. PSMA staining is negative."
L5A = "AR weakly positive, PSA negative."
L5B = "Synaptophysin positive, AR positive."


@pytest.fixture
def inputs(tmp_path):
    path_dir, pq_dir = tmp_path / "pathology_extracts", tmp_path / "parquet"
    path_dir.mkdir(); pq_dir.mkdir()
    _df([{"MRN_INT": m, "SITE_CD": "C61", "DIAGNOSIS_DT": "2019-05-01", "HISTOLOGY_DSC": "Adenocarcinoma"}
         for m in (1, 2, 5)] + [{"MRN_INT": 9, "SITE_CD": "C34.1", "DIAGNOSIS_DT": "2019-05-01", "HISTOLOGY_DSC": "Lung"}]
        ).write_parquet(pq_dir / "IDM_CARG_DIAGNOSIS.parquet")
    _df([
        _sample(1, "BS-20-A100", "prostate", "adenocarcinoma", "Prostate, biopsy: adenocarcinoma.", "2021-03-01"),
        _sample(2, "BS-21-200", "liver", "adenocarcinoma",
                "Liver: metastatic carcinoma, consistent with prostatic origin.", "2022-01-05"),
        # v1: no NE call. v2: NE histology from the diagnosis text + PSMA negative (v1 supplement misread it positive)
        _sample(3, "BS-22-300", "prostate", "adenocarcinoma",
                "Prostate: small cell carcinoma. Prior biopsy was positive for synaptophysin.", "2022-06-01"),
        _sample(5, "BS-23-500", "liver", "carcinoma", "Liver, part A: carcinoma.", "2023-03-01", part="A"),
        _sample(5, "BS-23-500", "liver", "carcinoma", "Liver, part B: carcinoma. Tumor cells are positive for INSM1.",
                "2023-03-01", part="B"),
        _sample(9, "BS-22-900", "lung", "adenocarcinoma", "Lung adenocarcinoma.", "2022-06-01"),
    ]).write_parquet(path_dir / "samples.parquet")
    _df([
        _ihc(1, "BS-20-A100", "SYNAPTOPHYSIN", "positive", L1),
        _ihc(1, "BS-20-A100", "NKX31", "negative", L1),
        _ihc(1, "BS-20-A100", "PSA", "negative", L1),
        _ihc(2, "BS-21-200", "SYNAPTOPHYSIN", "positive", L2),
        _ihc(2, "BS-21-200", "NKX31", "positive", L2),
        _ihc(3, "BS-22-300", "P63", "negative", L3),
        # part A: weak AR + PSA negative (AR-low in v2 only); part B: NE+ with strong AR
        _ihc(5, "BS-23-500", "AR", "positive", L5A, qualifier="weak"),
        _ihc(5, "BS-23-500", "PSA", "negative", L5A),
        _ihc(5, "BS-23-500", "SYNAPTOPHYSIN", "positive", L5B, part="B", doc="E"),
        _ihc(5, "BS-23-500", "AR", "positive", L5B, part="B", doc="E"),
        _ihc(9, "BS-22-900", "TTF1", "positive", "TTF-1 positive."),
    ]).write_parquet(path_dir / "ihc.parquet")
    _df([_cdm(1, "U1", "BS-20-100-B3", "2021-03-01 00:00:00"), _cdm(2, "U2", "BWHPowerpath_BS2100200", "2022-01-05"),
         _cdm(3, "U3", "BS-22-300-A1", "2022-06-01"), _cdm(4, "U4", "BS-19-999", "2019-01-01"),
         _cdm(5, "U5", "BS-23-500", "2023-03-01"), _cdm(9, "U9", "BS-22-900", "2022-06-01", cancer="Lung Cancer")]
        ).write_parquet(pq_dir / "CDM_SPEC_CON_ids.parquet")
    return path_dir, pq_dir, tmp_path


def _run_v1_then_hide_raw(inputs):
    """v1 steps 1-2 from the raw fixture; then the raw inputs are moved away, so v2 can only see v1's outputs."""
    path_dir, pq_dir, root = inputs
    v1_step1 = ex.run(path_dir, pq_dir, root / "v1i")
    v1, _ = op.run(pq_dir, path_dir, root / "v1i", root / "v1r")
    path_dir.rename(root / "raw_hidden_pathology")
    pq_dir.rename(root / "raw_hidden_parquet")
    return v1_step1, v1


def _run_both(inputs):
    root = inputs[2]
    _, v1 = _run_v1_then_hide_raw(inputs)
    s1 = ex2.run(root / "v1i", root / "v2i")
    v2, long2, parts = op2.run(root / "v1r", root / "v2i", root / "v2r")
    return v1, s1, v2, long2, parts


def test_step1_v2_same_cohort_and_new_evidence(inputs):
    root = inputs[2]
    v1, _ = _run_v1_then_hide_raw(inputs)
    v2 = ex2.run(root / "v1i", root / "v2i")
    assert all((root / "v2i" / f).exists() for f in ex2.V2_INTERMEDIATE_FILES)
    assert v2["cohort"].drop("has_panel_ihc").sort("MRN_INT").equals(v1["cohort"].drop("has_panel_ihc").sort("MRN_INT"))
    long = v2["long"]
    psma = long.filter((pl.col("MRN_INT") == 3) & (pl.col("marker_norm") == "PSMA"))
    assert psma["result"].to_list() == ["negative"] and psma["source"].to_list() == ["v2_line"]
    hist = long.filter(pl.col("marker_norm") == ex2.NE_HISTOLOGY)
    assert hist["MRN_INT"].to_list() == [3] and hist["target"].to_list() == ["histology"]
    # the "Prior biopsy ..." sentence is skipped; the part-B INSM1 sentence is parsed from the diagnosis text
    diag = long.filter(pl.col("source") == "v2_diagnosis")
    assert diag.select("MRN_INT", "PART", "marker_norm", "result").rows() == [(5, "B", "INSM1", "positive")]
    weak = long.filter((pl.col("MRN_INT") == 5) & (pl.col("PART") == "A") & (pl.col("marker_norm") == "AR"))
    assert weak["weak_focal"].to_list() == [True] and weak["source"].to_list() == ["extractor"]
    # extractor rows win on the same line and marker (no duplicate v2_line rows)
    assert long.filter((pl.col("MRN_INT") == 1) & (pl.col("marker_norm") == "PSA")).height == 1
    assert 9 not in long["MRN_INT"].to_list()
    # v1's supplement rows are replaced by the v2 re-parse of the same lines
    assert "supplement" not in long["source"].to_list()


def test_v2_requires_v1_outputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="v1 step-1 outputs"):
        ex2.run(tmp_path / "nothing", tmp_path / "v2i")
    with pytest.raises(FileNotFoundError, match="v1 step-2 specimen CSV"):
        op2.run(tmp_path / "nothing", tmp_path / "v2i", tmp_path / "v2r")


def test_step2_v2_population_and_part_rules(inputs):
    v1, _, v2, long2, parts = _run_both(inputs)
    root = inputs[2]
    assert all((root / "v2r" / f).exists() for f in op2.V2_RESULT_FILES)
    assert v2.select(op2.BASE_COLUMNS).sort("UNIQUE_SAMPLE_ID").equals(v1.select(op2.BASE_COLUMNS).sort("UNIQUE_SAMPLE_ID"))
    r = {x["UNIQUE_SAMPLE_ID"]: x for x in v2.iter_rows(named=True)}
    r1 = {x["UNIQUE_SAMPLE_ID"]: x for x in v1.iter_rows(named=True)}
    assert r["U1"]["NE_pos_AR_neg_v2"] and r1["U1"]["NEPC_ihc"]
    assert r["U2"]["amphicrine_v2"] and not r["U2"]["NE_pos_AR_neg_v2"]
    # U3: NE histology + PSMA negative in the same part; v1 had no NE call
    assert r["U3"]["NE_histology_v2"] and not r["U3"]["NE_marker_pos_v2"] and r["U3"]["NE_pos_AR_neg_v2"]
    assert not r1["U3"]["NE_any_pos"]
    # U5: part A AR-low (weak AR does not block), part B NE+ with strong AR -> different parts, not NE+/AR-
    assert r["U5"]["AR_marker_neg_v2"] and r["U5"]["NE_pos_v2"] and not r["U5"]["NE_pos_AR_neg_v2"]
    assert r["U5"]["ihc_phenotype_v2"] == "NE+, AR-axis positive (amphicrine)"
    assert r["U5"]["n_parts_v2"] == 2
    assert not (r1["U5"]["ARaxis_any_neg"] and not r1["U5"]["ARaxis_any_pos"])   # v1: not AR-low
    p5 = parts.filter(pl.col("UNIQUE_SAMPLE_ID") == "U5").sort("PART")
    assert p5["AR_marker_neg"].to_list() == [True, False] and p5["NE_pos"].to_list() == [False, True]
    assert not r["U4"]["path_matched"] and not any(r["U4"][f] for f in op2.FLAGS_V2)
    assert "U9" not in r
    assert set(op2.summary_tables(v2)) == {"counts", "phenotype"}


def test_ihc_lr_v2_loader_and_comparison(inputs):
    v1, _, v2, long2, _ = _run_both(inputs)
    root = inputs[2]
    spec, long, parts = op2.load(root / "v2r")
    out = il2.load_oncopanel_ihc_v2(spec, long)
    assert list(il.load_oncopanel_ihc(*op.load(root / "v1r")).columns) == [c for c in out.columns if c != "ne_histology_only"]
    o = out.set_index("UNIQUE_SAMPLE_ID")
    assert o.loc["U3", "ne_marker_pos"] and o.loc["U3", "ne_histology_only"] and o.loc["U3", "ne_pos_ar_neg"]
    assert o.loc["U5", "ar_marker_neg"] and not o.loc["U5", "ne_pos_ar_neg"]
    assert not o.loc["U4", "ihc_any"] and str(o.loc["U4", "specimen_date"]) == "NaT"
    # parts are dated from v1's long rows (the fixture's stain rows carry 2025-02-01), the same date v1 uses
    v1_dates = il.load_oncopanel_ihc(*op.load(root / "v1r")).set_index("UNIQUE_SAMPLE_ID")["specimen_date"]
    assert o.loc["U5", "specimen_date"] == v1_dates.loc["U5"] and str(v1_dates.loc["U5"].date()) == "2025-02-01"
    freq = il2.marker_frequency_v2(spec)
    assert {"AR", "PSA", "Synaptophysin", "INSM1"} <= set(freq["marker"])
    assert int(freq.set_index("marker").loc["AR", "specimens_weak_only"]) == 0  # U5 part B strong AR wins when pooled
    cmp = il2.compare_v1_v2(*op.load(root / "v1r")[:1], spec)
    pop = cmp["population"].iloc[0]
    assert pop["same_specimens"] and pop["same_patients"] and pop["same_path_matched"]
    flags = cmp["flags"].set_index("flag")
    assert flags.loc["NE+/AR-", "v2_only"] == 1 and flags.loc["AR marker-negative", "v2_only"] >= 2


def test_ihc_lr_v2_loader_rejects_inconsistent_flags(inputs):
    _run_both(inputs)
    spec, long, _ = op2.load(inputs[2] / "v2r")
    bad = spec.with_columns(pl.when(pl.col("UNIQUE_SAMPLE_ID") == "U2").then(True).otherwise(pl.col("NE_pos_AR_neg_v2"))
                            .alias("NE_pos_AR_neg_v2"))
    with pytest.raises(ValueError, match="Inconsistent v2 flags"):
        il2.load_oncopanel_ihc_v2(bad, long)


def test_notebook_05a_cells_execute(inputs, tmp_path):
    """Run 05a's v2 load / comparison / LR-export / survival cells on the synthetic extraction; no clinical data."""
    import json

    import nbformat
    import numpy as np
    import pandas as pd

    root = inputs[2]
    _run_v1_then_hide_raw(inputs)   # 05a's build cell must work from v1's outputs alone
    n = 30
    anchor = pd.Timestamp("2020-01-01")
    data_path = tmp_path / "longitudinal.csv"
    pd.DataFrame({"DFCI_MRN": np.arange(1, n + 1), "TREATMENT_ANCHOR_DATE": anchor,
                  "LAST_CONTACT_DATE": anchor + pd.Timedelta(days=4000), "DEATH": 0, "t_death": 4000.}
                 ).to_csv(data_path, index=False)
    scores = pd.DataFrame({"person_id": range(1, n + 1), "landmark_days": 0,
                           "risk_score": np.random.default_rng(3).normal(size=n)})
    v2_paths = ex2.V2Paths(v1_intermediate_dir=root / "v1i", v1_results_dir=root / "v1r",
                           intermediate_dir=root / "v2i", results_dir=root / "v2r")
    ns = dict(il=il, il2=il2, ex2=ex2, op2=op2, V2_PATHS=v2_paths, REBUILD_V2=False, pd=pd, json=json, Path=Path, display=lambda *_: None,
              DATA_PATH=data_path, SCORES_PATH=data_path,
              SPECIMEN_PATH=root / "v2r" / ihc_paths.ONCOPANEL_SPECIMEN_FILE,
              LONG_PATH=root / "v2r" / ihc_paths.ONCOPANEL_LONG_FILE, PART_PATH=root / "v2r" / op2.PART_FILE,
              V1_SPECIMEN_PATH=root / "v1r" / ihc_paths.ONCOPANEL_SPECIMEN_FILE, ONCOPANEL_PATH=None,
              OUT_DIR=tmp_path / "lr", scores=scores, scored_ids=set(range(1, n + 1)),
              anchors=il.load_anchor_dates(data_path), members={"all": None}, LANDMARKS=(0,), COHORTS=("all",),
              MIN_EVENTS=1, N_FOLDS=2, N_BOOTSTRAP=0, SEED=0, ONCOPANEL_ONLY=False, n_scored_total=n,
              models=pd.DataFrame({"cohort": ["all"]}), coefficients=pd.DataFrame(), counts=pd.DataFrame(),
              predictions=pd.DataFrame({"person_id": [1]}))
    nb = nbformat.read(ROOT / "COMPASS/notebooks/manuscript/05a_LR_for_IHC_v2.ipynb", as_version=4)
    nbformat.validate(nb)
    cells = {c.id: c.source for c in nb.cells if c.cell_type == "code"}
    for cid, source in cells.items():
        compile(source, cid, "exec")
    assert "figure_export" not in cells and "c05x" not in cells
    exec(compile(cells["c11"].split("idx = ")[0], "fmt", "exec"), ns)   # fmt helper used by tte_results
    for cid in ("v2_build", "c03b", "v2_compare", "c05", "c09", "tte_run", "tte_results", "tte_exports"):
        exec(compile(cells[cid], cid, "exec"), ns)
    spec = ns["specimens"].set_index("UNIQUE_SAMPLE_ID")
    assert spec.loc["U3", "ne_pos_ar_neg"] and spec.loc["U3", "ne_histology_only"]
    assert all((root / "v2r" / f).exists() for f in op2.V2_RESULT_FILES)
    meta = json.loads((ns["OUT_DIR"] / "run_meta.json").read_text())
    assert meta["raw_inputs"].startswith("none")
    assert meta["ihc_source_version"] == il2.IHC_SOURCE_VERSION and "NEPC_ihc" not in json.dumps(meta)
    tte_meta = json.loads((ns["OUT_DIR"] / "tte_meta.json").read_text())
    assert set(tte_meta["inputs"]) == {"scores", "followup", "specimen", "stains", "parts"}
    assert tte_meta["ihc_source_version"] == il2.IHC_SOURCE_VERSION and "NEPC_ihc" not in json.dumps(tte_meta)
    assert set(pd.read_csv(ns["OUT_DIR"] / "tte_summary.csv").outcome) == set(il.OUTCOMES)
    assert not (ns["OUT_DIR"] / "figure_manifest.json").exists()
