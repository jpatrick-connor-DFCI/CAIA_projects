"""OncoPanel-only filter for every table of mutation calls.

``SOMATIC_WIDE_BY_SAMPLE.parquet`` has one row per (patient, accession,
TEST_TYPE) and mixes OncoPanel with other assays, mainly Rapid Heme. One
OncoPanel report is often stored twice, e.g. as ONCOPANEL_CLINICAL and as
CLINICAL, so one matching row is enough to keep the whole report (patient and
REPORT_DT). Filter before choosing a patient's specimen.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

MATRIX_ID_COL = "DFCI_MRN"
TEST_TYPE_COL = "TEST_TYPE"
REPORT_DATE_COL = "REPORT_DT"
ONCOPANEL_PATTERN = "ONCOPANEL"  # part of TEST_TYPE, any case
OTHER_ASSAY_PATTERN = "RAPIDHEME"  # never kept, even if reported the same day
ONCOPANEL_RULE = (
    "reports (patient + REPORT_DT) with at least one TEST_TYPE containing "
    f"{ONCOPANEL_PATTERN}; {OTHER_ASSAY_PATTERN} rows dropped; filtered before "
    "specimen selection"
)
DEFAULT_MATRIX_PATH = (
    Path(os.environ.get("PROFILE_DATA_PATH", "/data/gusev/USERS/jpconnor/data/PROFILE_DATA/"))
    / "SOMATIC_WIDE_BY_SAMPLE.parquet"
)


def _report_dates(values: pd.Series) -> pd.Series:
    dates = pd.to_datetime(values, errors="coerce")
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_localize(None)
    return dates.dt.normalize()


def _require(frame: pd.DataFrame, columns, source: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing {missing}, needed to keep OncoPanel samples only.")


def keep_oncopanel(
    frame: pd.DataFrame, *, id_col: str = MATRIX_ID_COL, source: str = "Somatic matrix"
) -> pd.DataFrame:
    """Rows of a per-sample somatic table that belong to an OncoPanel report."""
    _require(frame, (id_col, TEST_TYPE_COL, REPORT_DATE_COL), source)
    test_type = frame[TEST_TYPE_COL].astype(str).str.upper()
    named = test_type.str.contains(ONCOPANEL_PATTERN, regex=False)
    other = test_type.str.contains(OTHER_ASSAY_PATTERN, regex=False)
    # An undated row belongs to no report group, so it is judged on its own name.
    report = named.groupby([frame[id_col], _report_dates(frame[REPORT_DATE_COL])]).transform("any")
    keep = (named | report.eq(True)) & ~other
    if not keep.any():
        raise ValueError(
            f"{source} has no {ONCOPANEL_PATTERN} samples; test types: "
            f"{sorted(test_type.unique())[:10]}"
        )
    print(
        f"[oncopanel] {source}: kept {int(keep.sum()):,} of {len(frame):,} rows, "
        f"{frame.loc[keep, id_col].nunique():,} of {frame[id_col].nunique():,} patients"
    )
    return frame.loc[keep].copy()


def keep_oncopanel_patients(
    table: pd.DataFrame,
    *,
    id_col: str = MATRIX_ID_COL,
    matrix_path: Path = DEFAULT_MATRIX_PATH,
    source: str = "Somatic table",
) -> pd.DataFrame:
    """Rows of a one-row-per-patient somatic table built on an OncoPanel report.

    Such a table keeps one of a report's names, so CLINICAL alone does not say
    whether the report is OncoPanel. Look the report up in the full matrix.
    """
    _require(table, (id_col, TEST_TYPE_COL, REPORT_DATE_COL), source)
    matrix = pd.read_parquet(matrix_path, columns=[MATRIX_ID_COL, TEST_TYPE_COL, REPORT_DATE_COL])
    matrix = keep_oncopanel(matrix, source=Path(matrix_path).name)

    def keys(frame: pd.DataFrame, column: str) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays([
            pd.to_numeric(frame[column], errors="coerce").astype("float64"),
            _report_dates(frame[REPORT_DATE_COL]).astype("datetime64[ns]"),
            frame[TEST_TYPE_COL].astype(str).str.upper(),
        ])

    keep = keys(table, id_col).isin(keys(matrix, MATRIX_ID_COL))
    if not keep.any():
        raise ValueError(f"{source} has no row that matches an OncoPanel report in {matrix_path}.")
    print(f"[oncopanel] {source}: kept {int(keep.sum()):,} of {len(table):,} patients")
    return table.loc[keep].copy()
