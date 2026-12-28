import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from survival_common.oncopanel import keep_oncopanel, keep_oncopanel_patients

ROOT = Path(__file__).resolve().parents[1]


def matrix():
    rows = [
        # MRN, TEST_TYPE, REPORT_DT, TP53_SNV
        (1, "ONCOPANEL_CLINICAL", "2020-01-01", 0),
        (1, "CLINICAL", "2020-01-01", 1),              # same report, second name
        (1, "RAPIDHEME_CLINICAL", "2020-01-01", 1),    # other assay, same day
        (2, "RAPIDHEME_CLINICAL", "2020-01-01", 1),    # closest to ADT, not OncoPanel
        (2, "OncoPanel_ProfileCohort", "2021-01-01", 0),
        (3, "RAPIDHEME_CLINICAL", "2020-01-01", 1),
        (4, "CLINICAL", "2020-01-01", 1),              # no OncoPanel name on this report
        (5, "ONCOPANEL_CLINICAL", None, 0),
        (5, "CLINICAL", None, 0),
    ]
    out = pd.DataFrame(rows, columns=["DFCI_MRN", "TEST_TYPE", "REPORT_DT", "TP53_SNV"])
    return out.assign(SAMPLE_COLLECTION_DT=out.REPORT_DT, PANEL_VERSION="3")


def test_keeps_whole_oncopanel_reports_and_drops_other_assays():
    source = matrix()
    kept = keep_oncopanel(source)
    assert kept.index.tolist() == [0, 1, 4, 7]
    assert keep_oncopanel(kept).equals(kept)
    assert len(source) == 9


@pytest.mark.parametrize("column", ["TEST_TYPE", "REPORT_DT"])
def test_missing_column_is_an_error_not_a_silent_pass(column):
    with pytest.raises(ValueError, match=column):
        keep_oncopanel(matrix().drop(columns=column))


def test_no_oncopanel_rows_is_an_error():
    with pytest.raises(ValueError, match="no ONCOPANEL samples"):
        keep_oncopanel(matrix().query("DFCI_MRN == 3"))


def test_patient_table_is_matched_to_the_matrix(tmp_path):
    path = tmp_path / "matrix.parquet"
    matrix().to_parquet(path)
    # One name per patient, as the pre-built table stores it.
    table = matrix().iloc[[1, 4, 5, 6]]
    kept = keep_oncopanel_patients(table, matrix_path=path)
    assert kept.DFCI_MRN.tolist() == [1, 2]
    with pytest.raises(ValueError, match="no row that matches"):
        keep_oncopanel_patients(matrix().iloc[[2, 5]], matrix_path=path)


def load_builder(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    path, before = list(sys.path), set(sys.modules)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path
        for added in set(sys.modules) - before:   # both projects have a build_prediction_inputs
            if added in {"build_prediction_inputs", "cox_aggregated", "_paths", "ipio_cohort"}:
                del sys.modules[added]
    return module


def test_compass_genomic_arm_picks_the_closest_oncopanel_specimen(tmp_path):
    builder = load_builder("compass_genomic_inputs", "COMPASS/data_preprocessing/build_genomic_inputs.py")
    path = tmp_path / "matrix.parquet"
    matrix().to_parquet(path)
    adt = pd.Series(pd.Timestamp("2020-01-02"), index=[1, 2, 3, 4])
    out = builder.load_somatic(path, ["TP53_SNV"], adt)
    assert out.index.tolist() == [1, 2]
    assert out.loc[2, "SAMPLE_COLLECTION_DT"] == pd.Timestamp("2021-01-01")
    assert out.columns.tolist() == ["SAMPLE_COLLECTION_DT", "PANEL_VERSION", "TP53_SNV"]


def test_ipio_genomic_arm_keeps_oncopanel_patients_only(tmp_path):
    builder = load_builder("ipio_genomic_inputs", "IPIO/data_preprocessing/build_genomic_inputs.py")
    path, table = tmp_path / "matrix.parquet", tmp_path / "table.csv.gz"
    matrix().to_parquet(path)
    matrix().iloc[[1, 4, 5, 6]].to_csv(table, index=False)
    out, features = builder.load_somatic(table, matrix_path=path)
    assert out.index.tolist() == [1, 2]
    assert out.columns.tolist() == features == ["TP53_SNV"]
