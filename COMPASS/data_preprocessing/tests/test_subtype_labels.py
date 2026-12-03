"""Stage 1's reader for the primary-subtype labels, plus the cohort-level
join/censoring/TT_* derivation in build_survival_cohort.

``load_subtype_labels`` reads primary_subtype_labels.parquet (the full join of
the LLM_clinical_annotations per-note NEPC and AVPC pipelines). Covers what
would silently corrupt the join: MRN normalization (labels arrive as strings,
sometimes with a trailing ".0" from a float round-trip), unresolved labels
being censored rather than dropped, undated positives falling back to the
stated NEPC diagnosis date and otherwise being excluded from that endpoint
(null TT_*) rather than censored, the NEPC-tier and AVPC + adjacent union
endpoints (earliest dated positive component), AVPC matching Figure 2 primary-label membership (NEPC precedence and explicit A4 statements), and the non-fatal missing-file path that
keeps the platinum pipeline working when the LLM annotations are not mounted.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from COMPASS.data_preprocessing.compile_COMPASS_cohort_data import (
    build_survival_cohort,
    load_subtype_labels,
)

EXPECTED_COLUMNS = [
    "DFCI_MRN",
    "NEPC_DATE",
    "NEPC",
    "NEPC_DATE_SOURCE",
    "NEPC_DATE_PRECISION",
    "NEPC_LABEL_SOURCE",
    "NEPC_STATED_DX",
    "NEPC_STATED_DX_DATE",
    "AVPC_DATE",
    "AVPC",
    "AVPC_DATE_SOURCE",
    "AVPC_LABEL_SOURCE",
    "AVPC_N_CRITERIA",
    "AVPC_CRITERIA",
    *(
        f"{name}{suffix}"
        for name in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3", "AVPC_OR_ADJACENT")
        for suffix in ("", "_DATE", "_DATE_SOURCE", "_DATE_PRECISION")
    ),
    "AVPC_ADJ_LABEL_SOURCE",
    "PRIMARY_LABEL",
]

# Columns introduced by LLM_clinical_annotations 1ee501e (NEPC tiers and the
# AVPC-adjacent pipeline); the flags and dates are required by the reader.
_TIER_ADJ_NEGATIVE = {
    "nepc_t1": [False],
    "nepc_t1_date": [None],
    "nepc_t1_date_precision": [None],
    "nepc_t2": [False],
    "nepc_t2_date": [None],
    "nepc_t2_date_precision": [None],
    "nepc_t3": [False],
    "nepc_t3_date": [None],
    "nepc_t3_date_precision": [None],
    "avpc_date_precision": [None],
    "avpc_adj_a4_statement_met": [False],
    "avpc_adj_a4_statement_date": [None],
    "avpc_adj_review_status": ["ok"],
    "is_avpc_adjacent": [False],
    "avpc_adjacent_date": [None],
    "avpc_adjacent_date_precision": [None],
}


def _label_rows(**overrides) -> dict:
    """One conventional (negative on both arms) patient, columns overridable."""
    row = {
        "DFCI_MRN": ["1001"],
        "primary_label": ["conventional"],
        "nepc_review_status": ["ok"],
        "nepc_status": ["non_nepc"],
        "nepc_date": [None],
        "nepc_date_source": [None],
        "nepc_date_precision": [None],
        "has_stated_nepc_dx": [False],
        "stated_nepc_dx_date": [None],
        "avpc_review_status": ["ok"],
        "is_avpc": [False],
        "avpc_date": [None],
        "n_avpc_criteria": [0],
        "avpc_criteria": [[]],
        **_TIER_ADJ_NEGATIVE,
    }
    row.update(overrides)
    return row


def _write_labels(tmp_path, rows: dict):
    path = tmp_path / "primary_subtype_labels.parquet"
    n = len(rows["DFCI_MRN"])
    schema = {
        "DFCI_MRN": pl.Utf8,
        "primary_label": pl.Utf8,
        "nepc_review_status": pl.Utf8,
        "nepc_status": pl.Utf8,
        "nepc_date": pl.Utf8,
        "nepc_date_source": pl.Utf8,
        "nepc_date_precision": pl.Utf8,
        "has_stated_nepc_dx": pl.Boolean,
        "stated_nepc_dx_date": pl.Utf8,
        "avpc_review_status": pl.Utf8,
        "is_avpc": pl.Boolean,
        "avpc_date": pl.Utf8,
        "n_avpc_criteria": pl.Int64,
        "avpc_criteria": pl.List(pl.Utf8),
        **{
            k: (pl.Boolean if (k.startswith(("nepc_t", "is_")) and "date" not in k) or k.endswith("_met") else pl.Utf8)
            for k in _TIER_ADJ_NEGATIVE
        },
    }
    assert all(len(v) == n for v in rows.values())
    pl.DataFrame(rows, schema={k: schema[k] for k in rows}).write_parquet(path)
    return path


class TestLoadSubtypeLabels:
    def test_missing_path_is_non_fatal_and_typed(self, tmp_path):
        """A cohort built without the annotations mounted must still build."""
        out = load_subtype_labels(tmp_path / "does_not_exist.parquet")
        assert out.height == 0
        assert out.columns == EXPECTED_COLUMNS

    def test_none_path_is_non_fatal(self):
        out = load_subtype_labels(None)
        assert out.height == 0
        assert out.columns == EXPECTED_COLUMNS

    def test_mrn_normalization_handles_strings_and_float_roundtrip(self, tmp_path):
        rows = _label_rows()
        rows = {k: v * 3 for k, v in rows.items()}
        # " 1001 " exercises the strip; "1002.0" the float round-trip.
        rows["DFCI_MRN"] = [" 1001 ", "1002.0", "1003"]
        out = load_subtype_labels(_write_labels(tmp_path, rows)).sort("DFCI_MRN")
        assert out["DFCI_MRN"].dtype == pl.Int64
        assert out["DFCI_MRN"].to_list() == [1001, 1002, 1003]

    def test_duplicate_mrns_raise(self, tmp_path):
        rows = {k: v * 2 for k, v in _label_rows().items()}
        rows["DFCI_MRN"] = ["1001", "1001.0"]
        with pytest.raises(ValueError, match="duplicated MRNs"):
            load_subtype_labels(_write_labels(tmp_path, rows))

    def test_missing_required_column_raises(self, tmp_path):
        rows = _label_rows()
        del rows["is_avpc"]
        with pytest.raises(ValueError, match="missing expected columns"):
            load_subtype_labels(_write_labels(tmp_path, rows))

    def test_dated_nepc_positive(self, tmp_path):
        path = _write_labels(
            tmp_path,
            _label_rows(
                primary_label=["nepc"],
                nepc_status=["nepc"],
                nepc_date=["2021-06-15"],
                nepc_date_source=["stated"],
                nepc_date_precision=["day"],
                has_stated_nepc_dx=[True],
                stated_nepc_dx_date=["2021-07-01"],
            ),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["NEPC"] == 1
        assert row["NEPC_DATE"] == dt.datetime(2021, 6, 15)
        assert row["NEPC_DATE_SOURCE"] == "stated"
        assert row["NEPC_LABEL_SOURCE"] == "ok"
        assert row["NEPC_STATED_DX"] == 1
        assert row["NEPC_STATED_DX_DATE"] == dt.datetime(2021, 7, 1)
        assert row["PRIMARY_LABEL"] == "nepc"

    def test_failed_review_is_censored_with_status_kept(self, tmp_path):
        """A null label means the notes were never read: censored as 0, with
        the review status carried so a sensitivity analysis can drop them."""
        path = _write_labels(
            tmp_path,
            _label_rows(
                primary_label=[None],
                nepc_status=[None],
                nepc_review_status=["failed"],
                is_avpc=[None],
                avpc_review_status=["not_run"],
            ),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["NEPC"] == 0
        assert row["NEPC_LABEL_SOURCE"] == "failed"
        assert row["AVPC"] == 0
        assert row["AVPC_LABEL_SOURCE"] == "not_run"
        assert row["PRIMARY_LABEL"] is None

    def test_avpc_primary_label_uses_strict_evidence_without_criteria_threshold(self, tmp_path):
        """Primary AVPC uses its strict date without another criteria-count gate."""
        path = _write_labels(
            tmp_path,
            _label_rows(
                primary_label=["avpc"],
                is_avpc=[True],
                avpc_date=["2020-04-10"],
                n_avpc_criteria=[1],
                avpc_criteria=[["C2"]],
            ),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["AVPC"] == 1
        assert row["AVPC_DATE"] == dt.datetime(2020, 4, 10)
        assert row["AVPC_N_CRITERIA"] == 1

    def test_avpc_criteria_list_is_joined(self, tmp_path):
        path = _write_labels(
            tmp_path,
            _label_rows(n_avpc_criteria=[3], avpc_criteria=[["C1", "C3", "C5"]]),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["AVPC_CRITERIA"] == "C1,C3,C5"

    def test_nepc_fallback_never_dates_primary_avpc(self, tmp_path):
        """Only NEPC may fall back to stated_nepc_dx_date; AVPC stays undated."""
        rows = {k: v * 2 for k, v in _label_rows().items()}
        rows.update(
            DFCI_MRN=["1001", "1002"],
            nepc_status=["nepc", "nepc"],
            nepc_date=["2021-06-15", "not a date"],
            nepc_date_source=["stated", "note_date"],
            nepc_date_precision=["day", "month"],
            has_stated_nepc_dx=[True, True],
            stated_nepc_dx_date=["2021-07-01", "2021-08-01"],
            primary_label=["avpc", "avpc"],
            is_avpc=[True, True],
            avpc_date=[None, "2020-01-01"],
        )
        out = load_subtype_labels(_write_labels(tmp_path, rows)).sort("DFCI_MRN")
        by_mrn = {r["DFCI_MRN"]: r for r in out.iter_rows(named=True)}
        # Own dates win when present.
        assert by_mrn[1001]["NEPC_DATE"] == dt.datetime(2021, 6, 15)
        assert by_mrn[1001]["NEPC_DATE_SOURCE"] == "stated"
        assert by_mrn[1002]["AVPC_DATE"] == dt.datetime(2020, 1, 1)
        assert by_mrn[1002]["AVPC_DATE_SOURCE"] == "avpc_runner"
        # Missing/unparseable dates fall back to the stated diagnosis date.
        assert by_mrn[1002]["NEPC"] == 1
        assert by_mrn[1002]["NEPC_DATE"] == dt.datetime(2021, 8, 1)
        assert by_mrn[1002]["NEPC_DATE_SOURCE"] == "stated_dx_fallback"
        assert by_mrn[1002]["NEPC_DATE_PRECISION"] is None
        assert by_mrn[1001]["AVPC"] == 1
        assert by_mrn[1001]["AVPC_DATE"] is None
        assert by_mrn[1001]["AVPC_DATE_SOURCE"] is None

    def test_still_undated_positives_keep_label_with_null_date(self, tmp_path):
        """No own date and no stated dx date: the label stays positive with a
        null date (excluded downstream), not demoted to a censored 0."""
        path = _write_labels(
            tmp_path,
            _label_rows(
                primary_label=["avpc"],
                nepc_status=["nepc"],
                nepc_date=[None],
                is_avpc=[True],
                avpc_date=[None],
            ),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["NEPC"] == 1 and row["NEPC_DATE"] is None
        assert row["AVPC"] == 1 and row["AVPC_DATE"] is None
        assert row["AVPC_DATE_SOURCE"] is None

    def test_negatives_ignore_stated_dx_date(self, tmp_path):
        path = _write_labels(
            tmp_path,
            _label_rows(has_stated_nepc_dx=[True], stated_nepc_dx_date=["2021-07-01"]),
        )
        row = load_subtype_labels(path).row(0, named=True)
        assert row["NEPC"] == 0 and row["NEPC_DATE"] is None
        assert row["AVPC"] == 0 and row["AVPC_DATE"] is None

    def test_optional_columns_may_be_absent(self, tmp_path):
        path = tmp_path / "minimal.parquet"
        pl.DataFrame(
            {
                "DFCI_MRN": ["1001"],
                "primary_label": ["nepc_t1"],
                "avpc_adj_a4_statement_met": [False],
                "avpc_adj_a4_statement_date": pl.Series([None], dtype=pl.Utf8),
                "nepc_status": ["nepc"],
                "nepc_date": ["2021-06-15"],
                "is_avpc": [False],
                "avpc_date": [None],
                "nepc_t1": [True],
                "nepc_t1_date": ["2021-06-15"],
                "nepc_t2": [False],
                "nepc_t2_date": [None],
                "nepc_t3": [False],
                "nepc_t3_date": [None],
                "is_avpc_adjacent": [False],
                "avpc_adjacent_date": [None],
            },
            schema_overrides={
                c: pl.Utf8
                for c in ("avpc_date", "nepc_t2_date", "nepc_t3_date", "avpc_adjacent_date")
            },
        ).write_parquet(path)
        out = load_subtype_labels(path)
        assert out.columns == EXPECTED_COLUMNS
        assert out["NEPC"].to_list() == [1]
        assert out["NEPC_STATED_DX"].to_list() == [None]
        assert out["NEPC_T1"].to_list() == [1]
        assert out["NEPC_T1_DATE_PRECISION"].to_list() == [None]
        assert out["AVPC_ADJ_LABEL_SOURCE"].to_list() == [None]

    @pytest.mark.parametrize("col", ["nepc_t1", "nepc_t2_date", "is_avpc_adjacent"])
    def test_missing_tier_or_adjacent_column_raises(self, tmp_path, col):
        """Pre-1ee501e label files must fail loudly, not silently zero the tiers."""
        rows = _label_rows()
        del rows[col]
        with pytest.raises(ValueError, match="1ee501e"):
            load_subtype_labels(_write_labels(tmp_path, rows))

    @pytest.mark.parametrize("primary", ["nepc_t1", "nepc_t2", "nepc_t3", "prad"])
    def test_primary_label_controls_membership_even_with_strict_avpc(self, tmp_path, primary):
        row = load_subtype_labels(_write_labels(tmp_path, _label_rows(
            primary_label=[primary], is_avpc=[True], avpc_date=["2020-01-01"],
        ))).row(0, named=True)
        assert row["AVPC"] == 0
        assert row["AVPC_DATE"] is None and row["AVPC_DATE_SOURCE"] is None

    def test_explicit_statement_only_primary_avpc_has_own_onset(self, tmp_path):
        row = load_subtype_labels(_write_labels(tmp_path, _label_rows(
            primary_label=[" AVPC "], avpc_adj_a4_statement_met=[True],
            avpc_adj_a4_statement_date=["2021-03-01"],
            is_avpc_adjacent=[True], avpc_adjacent_date=["2019-01-01"],
            stated_nepc_dx_date=["2018-01-01"],
        ))).row(0, named=True)
        assert row["AVPC"] == 1 and row["PRIMARY_LABEL"] == "avpc"
        assert row["AVPC_DATE"] == dt.datetime(2021, 3, 1)
        assert row["AVPC_DATE_SOURCE"] == "avpc_adj_a4_statement"
        assert row["AVPC_OR_ADJACENT_DATE"] == dt.datetime(2019, 1, 1)

    @pytest.mark.parametrize("strict_date, statement_date, expected, source", [
        ("2021-01-01", "2020-02-01", dt.datetime(2020, 2, 1), "avpc_adj_a4_statement"),
        ("2020-01-01", "2021-02-01", dt.datetime(2020, 1, 1), "avpc_runner"),
        (None, "2021-02-01", dt.datetime(2021, 2, 1), "avpc_adj_a4_statement"),
        (None, None, None, None),
    ])
    def test_earliest_qualifying_avpc_date(self, tmp_path, strict_date, statement_date, expected, source):
        row = load_subtype_labels(_write_labels(tmp_path, _label_rows(
            primary_label=["avpc"], is_avpc=[True], avpc_date=[strict_date],
            avpc_adj_a4_statement_met=[True], avpc_adj_a4_statement_date=[statement_date],
            stated_nepc_dx_date=["2018-01-01"],
        ))).row(0, named=True)
        assert row["AVPC"] == 1
        assert row["AVPC_DATE"] == expected and row["AVPC_DATE_SOURCE"] == source

    def test_negative_statement_does_not_supply_a_date(self, tmp_path):
        row = load_subtype_labels(_write_labels(tmp_path, _label_rows(
            primary_label=["avpc"], is_avpc=[True], avpc_date=["2021-01-01"],
            avpc_adj_a4_statement_met=[False], avpc_adj_a4_statement_date=["2018-01-01"],
        ))).row(0, named=True)
        assert row["AVPC_DATE"] == dt.datetime(2021, 1, 1)

    @pytest.mark.parametrize("col", ["primary_label", "avpc_adj_a4_statement_met", "avpc_adj_a4_statement_date"])
    def test_stale_primary_export_fails_loudly(self, tmp_path, col):
        rows = _label_rows(); del rows[col]
        with pytest.raises(ValueError, match="missing expected columns"):
            load_subtype_labels(_write_labels(tmp_path, rows))

    def test_primary_avpc_without_qualifying_evidence_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="lacks strict AVPC or explicit A4"):
            load_subtype_labels(_write_labels(tmp_path, _label_rows(primary_label=["avpc"])))


class TestUnionEndpoints:
    """NEPC tier unions and AVPC + adjacent: OR of components, dated at the
    earliest dated positive component, with that component's source/precision."""

    def _load(self, tmp_path, **overrides):
        return load_subtype_labels(
            _write_labels(tmp_path, _label_rows(**overrides))
        ).row(0, named=True)

    def test_t1_only_patient_positive_in_every_tier_set(self, tmp_path):
        row = self._load(
            tmp_path, nepc_t1=[True], nepc_t1_date=["2021-03-01"],
            nepc_t1_date_precision=["day"],
        )
        for name in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3"):
            assert row[name] == 1
            assert row[f"{name}_DATE"] == dt.datetime(2021, 3, 1)
            assert row[f"{name}_DATE_SOURCE"] == "nepc_t1"
            assert row[f"{name}_DATE_PRECISION"] == "day"
        assert row["AVPC_OR_ADJACENT"] == 0

    def test_t3_only_patient_only_in_widest_set(self, tmp_path):
        row = self._load(tmp_path, nepc_t3=[True], nepc_t3_date=["2021-05-01"])
        assert row["NEPC_T1"] == 0 and row["NEPC_T1_DATE"] is None
        assert row["NEPC_T1_T2"] == 0 and row["NEPC_T1_T2_DATE"] is None
        assert row["NEPC_T1_T2_T3"] == 1
        assert row["NEPC_T1_T2_T3_DATE"] == dt.datetime(2021, 5, 1)
        assert row["NEPC_T1_T2_T3_DATE_SOURCE"] == "nepc_t3"

    def test_earliest_positive_component_dates_the_union(self, tmp_path):
        row = self._load(
            tmp_path,
            nepc_t1=[True], nepc_t1_date=["2021-09-01"], nepc_t1_date_precision=["day"],
            nepc_t2=[True], nepc_t2_date=["2021-02-01"], nepc_t2_date_precision=["month"],
        )
        assert row["NEPC_T1_DATE"] == dt.datetime(2021, 9, 1)
        assert row["NEPC_T1_T2_DATE"] == dt.datetime(2021, 2, 1)
        assert row["NEPC_T1_T2_DATE_SOURCE"] == "nepc_t2"
        assert row["NEPC_T1_T2_DATE_PRECISION"] == "month"

    def test_negative_component_date_is_ignored(self, tmp_path):
        row = self._load(
            tmp_path,
            nepc_t1=[True], nepc_t1_date=["2021-09-01"],
            nepc_t2=[False], nepc_t2_date=["2020-01-01"],
        )
        assert row["NEPC_T1_T2_DATE"] == dt.datetime(2021, 9, 1)
        assert row["NEPC_T1_T2_DATE_SOURCE"] == "nepc_t1"

    def test_undated_component_defers_to_dated_positive(self, tmp_path):
        row = self._load(
            tmp_path,
            nepc_t1=[True], nepc_t1_date=[None],
            nepc_t2=[True], nepc_t2_date=["2021-04-01"],
        )
        assert row["NEPC_T1"] == 1
        assert row["NEPC_T1_T2_DATE"] == dt.datetime(2021, 4, 1)
        assert row["NEPC_T1_T2_DATE_SOURCE"] == "nepc_t2"

    def test_all_undated_falls_back_to_stated_dx_then_null(self, tmp_path):
        rows = {k: v * 2 for k, v in _label_rows().items()}
        rows.update(
            DFCI_MRN=["1001", "1002"],
            nepc_t1=[True, True],
            nepc_t1_date=[None, None],
            nepc_t1_date_precision=["day", "day"],
            stated_nepc_dx_date=["2021-08-01", None],
            is_avpc_adjacent=[True, True],
        )
        out = load_subtype_labels(_write_labels(tmp_path, rows))
        by_mrn = {r["DFCI_MRN"]: r for r in out.iter_rows(named=True)}
        filled, undated = by_mrn[1001], by_mrn[1002]
        assert filled["NEPC_T1_DATE"] == dt.datetime(2021, 8, 1)
        assert filled["NEPC_T1_DATE_SOURCE"] == "stated_dx_fallback"
        assert filled["NEPC_T1_DATE_PRECISION"] is None
        assert filled["AVPC_OR_ADJACENT_DATE_SOURCE"] == "stated_dx_fallback"
        for name in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3", "AVPC_OR_ADJACENT"):
            assert undated[name] == 1 and undated[f"{name}_DATE"] is None

    def test_null_components_are_censored(self, tmp_path):
        row = self._load(
            tmp_path, nepc_t1=[None], nepc_t2=[None], nepc_t3=[None],
            is_avpc=[None], is_avpc_adjacent=[None],
            avpc_adj_review_status=["failed"],
        )
        for name in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3", "AVPC_OR_ADJACENT"):
            assert row[name] == 0 and row[f"{name}_DATE"] is None
        assert row["AVPC_ADJ_LABEL_SOURCE"] == "failed"

    def test_avpc_or_adjacent_union_independent_of_nepc(self, tmp_path):
        row = self._load(
            tmp_path,
            primary_label=["nepc_t1"],
            nepc_status=["nepc"], nepc_date=["2019-01-01"],
            nepc_t1=[True], nepc_t1_date=["2019-01-01"],
            is_avpc=[True], avpc_date=["2021-06-01"], avpc_date_precision=["day"],
            is_avpc_adjacent=[True], avpc_adjacent_date=["2020-06-01"],
            avpc_adjacent_date_precision=["month"],
        )
        assert row["AVPC"] == 0 and row["AVPC_DATE"] is None
        assert row["AVPC_OR_ADJACENT"] == 1
        assert row["AVPC_OR_ADJACENT_DATE"] == dt.datetime(2020, 6, 1)
        assert row["AVPC_OR_ADJACENT_DATE_SOURCE"] == "avpc_adjacent"
        assert row["AVPC_OR_ADJACENT_DATE_PRECISION"] == "month"

    def test_adjacent_only_patient_is_not_strict_avpc(self, tmp_path):
        row = self._load(
            tmp_path, is_avpc_adjacent=[True], avpc_adjacent_date=["2020-06-01"],
        )
        assert row["AVPC"] == 0
        assert row["AVPC_OR_ADJACENT"] == 1


class TestBuildSurvivalCohortLabels:
    """The Stage-1 join/censoring/TT_* logic in build_survival_cohort."""

    def _base_cohort_frames(self, mrns):
        status_df = pl.DataFrame(
            {
                "DFCI_MRN": mrns,
                "BIRTH_DATE": [dt.date(1950, 1, 1)] * len(mrns),
                "GENDER": ["M"] * len(mrns),
                "DEATH_DATE": pl.Series([None] * len(mrns), dtype=pl.Date),
                "LAST_CONTACT_DATE": [dt.date(2022, 1, 1)] * len(mrns),
            }
        )
        anchor_df = pl.DataFrame(
            {
                "DFCI_MRN": mrns,
                "TREATMENT_ANCHOR_DATE": [dt.date(2020, 1, 1)] * len(mrns),
            }
        )
        platinum_df = pl.DataFrame(
            {"DFCI_MRN": [], "PLATINUM_MED": [], "PLATINUM_DATE": []},
            schema={"DFCI_MRN": pl.Int64, "PLATINUM_MED": pl.Utf8, "PLATINUM_DATE": pl.Date},
        )
        return status_df, anchor_df, platinum_df

    def _cohort(self, tmp_path, mrns, rows):
        status_df, anchor_df, platinum_df = self._base_cohort_frames(mrns)
        subtype_df = load_subtype_labels(_write_labels(tmp_path, rows))
        cohort = build_survival_cohort(mrns, anchor_df, platinum_df, status_df, subtype_df)
        return {row["DFCI_MRN"]: row for row in cohort.iter_rows(named=True)}

    def test_join_miss_is_censored_with_missing_label_source(self, tmp_path):
        by_mrn = self._cohort(tmp_path, [1001, 1002], _label_rows(DFCI_MRN=["1001"]))
        for col in ("NEPC", "AVPC", "AVPC_NEPC"):
            assert by_mrn[1002][col] == 0
        assert by_mrn[1002]["NEPC_LABEL_SOURCE"] == "missing_from_labels"
        assert by_mrn[1002]["AVPC_LABEL_SOURCE"] == "missing_from_labels"
        assert by_mrn[1002]["AVPC_NEPC_LABEL_SOURCE"] == "negative"
        # Censored: follow-up end (2022-01-01) minus anchor (2020-01-01) = 731 days.
        assert by_mrn[1002]["TT_NEPC"] == 731
        assert by_mrn[1002]["TT_AVPC"] == 731
        assert by_mrn[1001]["NEPC_LABEL_SOURCE"] == "ok"
        for col in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3", "AVPC_OR_ADJACENT"):
            assert by_mrn[1002][col] == 0
        assert by_mrn[1002]["AVPC_ADJ_LABEL_SOURCE"] == "missing_from_labels"

    def test_event_times_for_nepc_and_avpc(self, tmp_path):
        rows = {k: v * 2 for k, v in _label_rows().items()}
        rows.update(
            DFCI_MRN=["2001", "2002"],
            primary_label=["nepc_t1", "avpc"],
            nepc_status=["nepc", "non_nepc"],
            nepc_date=["2020-04-10", None],
            is_avpc=[False, True],
            avpc_date=[None, "2020-07-19"],
        )
        by_mrn = self._cohort(tmp_path, [2001, 2002], rows)
        # Anchor 2020-01-01 -> 2020-04-10 is 100 days, -> 2020-07-19 is 200.
        assert by_mrn[2001]["NEPC"] == 1 and by_mrn[2001]["TT_NEPC"] == 100
        assert by_mrn[2001]["AVPC"] == 0 and by_mrn[2001]["TT_AVPC"] == 731
        assert by_mrn[2002]["AVPC"] == 1 and by_mrn[2002]["TT_AVPC"] == 200
        assert by_mrn[2002]["NEPC"] == 0 and by_mrn[2002]["TT_NEPC"] == 731
        assert by_mrn[2001]["AVPC_NEPC_LABEL_SOURCE"] == "nepc"
        assert by_mrn[2002]["AVPC_NEPC_LABEL_SOURCE"] == "avpc"
        assert by_mrn[2002]["TT_AVPC_NEPC"] == 200

    def test_nepc_takes_union_timing_precedence_over_earlier_avpc(self, tmp_path):
        """When both arms fire, the union is dated at NEPC_DATE even though
        AVPC was met earlier; the NEPC primary label is not an AVPC event."""
        by_mrn = self._cohort(
            tmp_path,
            [2201],
            _label_rows(
                DFCI_MRN=["2201"],
                primary_label=["nepc_t1"],
                nepc_status=["nepc"],
                nepc_date=["2020-07-19"],  # 200 days, later
                is_avpc=[True],
                avpc_date=["2020-04-10"],  # 100 days, earlier
            ),
        )
        row = by_mrn[2201]
        assert row["AVPC_NEPC"] == 1
        assert row["TT_AVPC_NEPC"] == 200
        assert row["AVPC_NEPC_LABEL_SOURCE"] == "nepc"
        assert row["AVPC"] == 0
        assert row["TT_AVPC"] == 731

    def test_undated_positive_is_excluded_from_its_endpoint_only(self, tmp_path):
        """Still undated after the fallback -> null TT for that endpoint (and the
        union it dates), while the other endpoints keep normal timing."""
        rows = {k: v * 2 for k, v in _label_rows().items()}
        rows.update(
            DFCI_MRN=["2301", "2302"],
            primary_label=["avpc", "avpc"],
            nepc_status=["nepc", "non_nepc"],
            nepc_date=[None, None],
            is_avpc=[True, True],
            avpc_date=["2020-04-10", None],
        )
        by_mrn = self._cohort(tmp_path, [2301, 2302], rows)
        nepc_undated = by_mrn[2301]
        assert nepc_undated["NEPC"] == 1 and nepc_undated["TT_NEPC"] is None
        # NEPC dates the union, so the union is excluded too.
        assert nepc_undated["AVPC_NEPC"] == 1 and nepc_undated["TT_AVPC_NEPC"] is None
        assert nepc_undated["AVPC"] == 1 and nepc_undated["TT_AVPC"] == 100
        assert nepc_undated["TT_PLATINUM"] == 731
        avpc_undated = by_mrn[2302]
        assert avpc_undated["AVPC"] == 1 and avpc_undated["TT_AVPC"] is None
        assert avpc_undated["TT_AVPC_NEPC"] is None
        assert avpc_undated["NEPC"] == 0 and avpc_undated["TT_NEPC"] == 731

    def test_stated_dx_fallback_dates_the_event(self, tmp_path):
        by_mrn = self._cohort(
            tmp_path,
            [2401],
            _label_rows(
                DFCI_MRN=["2401"],
                nepc_status=["nepc"],
                nepc_date=[None],
                has_stated_nepc_dx=[True],
                stated_nepc_dx_date=["2020-04-10"],
            ),
        )
        row = by_mrn[2401]
        assert row["NEPC"] == 1 and row["TT_NEPC"] == 100
        assert row["NEPC_DATE_SOURCE"] == "stated_dx_fallback"
        assert row["TT_AVPC_NEPC"] == 100
        assert row["AVPC_NEPC_DATE_SOURCE"] == "stated_dx_fallback"

    def test_cohort_builds_with_no_labels_mounted(self):
        """subtype_df=None (the default) must not break the platinum-only path."""
        mrns = [3001]
        status_df, anchor_df, platinum_df = self._base_cohort_frames(mrns)
        cohort = build_survival_cohort(mrns, anchor_df, platinum_df, status_df)
        row = cohort.row(0, named=True)
        assert row["NEPC"] == 0
        assert row["AVPC"] == 0
        assert row["AVPC_NEPC"] == 0
        assert row["NEPC_LABEL_SOURCE"] == "missing_from_labels"
        assert row["NEPC_T1_T2_T3"] == 0
        assert row["AVPC_OR_ADJACENT"] == 0

    def test_output_schema_carries_label_columns(self, tmp_path):
        by_mrn = self._cohort(tmp_path, [4001], _label_rows(DFCI_MRN=["4001"]))
        expected = {
            "NEPC_DATE", "TT_NEPC", "NEPC", "NEPC_DATE_SOURCE",
            "NEPC_DATE_PRECISION", "NEPC_LABEL_SOURCE", "NEPC_STATED_DX",
            "NEPC_STATED_DX_DATE", "AVPC_NEPC_DATE", "TT_AVPC_NEPC", "AVPC_NEPC",
            "AVPC_NEPC_DATE_SOURCE", "AVPC_NEPC_DATE_PRECISION",
            "AVPC_NEPC_LABEL_SOURCE", "AVPC_DATE", "TT_AVPC", "AVPC",
            "AVPC_DATE_SOURCE",
            "AVPC_LABEL_SOURCE", "AVPC_N_CRITERIA", "AVPC_CRITERIA",
            "PRIMARY_LABEL", "AVPC_ADJ_LABEL_SOURCE",
            *(
                f"{name}{suffix}"
                for name in ("NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3", "AVPC_OR_ADJACENT")
                for suffix in ("", "_DATE", "_DATE_SOURCE", "_DATE_PRECISION")
            ),
        }
        missing = expected - set(by_mrn[4001])
        assert not missing, f"build_survival_cohort dropped label columns: {sorted(missing)}"
        assert not any("TIMELINE" in c for c in by_mrn[4001])


def test_union_and_primary_avpc_endpoints_propagate_through_stage2(tmp_path):
    """Stage 1 cohort CSV -> Stage 2 long frame keeps the union indicators
    (as int) and dates (as datetimes); no t_* is derived for them."""
    import numpy as np
    import pandas as pd

    from COMPASS.data_preprocessing import longitudinal_data_processing as ldp

    rows = {k: v * 2 for k, v in _label_rows().items()}
    rows.update(
        DFCI_MRN=["5001", "5002"],
        primary_label=["nepc_t2", "avpc"],
        is_avpc=[True, False], avpc_date=["2020-04-01", None],
        avpc_adj_a4_statement_met=[False, True],
        avpc_adj_a4_statement_date=[None, "2020-08-01"],
        nepc_t2=[True, False], nepc_t2_date=["2020-05-01", None],
        is_avpc_adjacent=[False, True], avpc_adjacent_date=[None, "2020-07-01"],
    )
    mrns = [5001, 5002]
    status_df, anchor_df, platinum_df = TestBuildSurvivalCohortLabels()._base_cohort_frames(mrns)
    cohort = build_survival_cohort(
        mrns, anchor_df, platinum_df, status_df,
        load_subtype_labels(_write_labels(tmp_path, rows)),
    )
    cohort.write_csv(tmp_path / "cohort.csv")
    death_df = ldp.load_death_df_from_survival_cohort(tmp_path / "cohort.csv")
    pred, _ = ldp.build_longitudinal_prediction_data(
        pd.DataFrame({
            "DFCI_MRN": mrns, "DATE": pd.to_datetime(["2019-12-01"] * 2),
            "collapsed_measurement": "Hemoglobin",
            "numeric_result_standardized": np.array([11.0, 12.0]), "RAW_TEST_CODE": "HGB",
        }),
        pd.DataFrame({"DFCI_MRN": mrns, "DIAGNOSIS_DATE": pd.to_datetime(["2015-01-01"] * 2)}),
        death_df,
        pd.DataFrame({"DFCI_MRN": pd.Series([], dtype=int), "medication": [],
                      "medication_start_time": []}),
        pd.DataFrame({"DFCI_MRN": mrns,
                      "TREATMENT_ANCHOR_DATE": pd.to_datetime(["2020-01-01"] * 2)}),
    )
    pt = pred.drop_duplicates("DFCI_MRN").set_index("DFCI_MRN")
    assert set(ldp.TRANSFER_UNION_COLS) <= set(pred.columns)
    assert pt.loc[5001, "NEPC_T1_T2"] == 1 and pt.loc[5001, "NEPC_T1"] == 0
    assert pt.loc[5001, "NEPC_T1_T2_DATE"] == pd.Timestamp("2020-05-01")
    assert pt.loc[5001, "NEPC_T1_T2_DATE_SOURCE"] == "nepc_t2"
    assert pt.loc[5002, "AVPC_OR_ADJACENT"] == 1 and pt.loc[5002, "AVPC"] == 1
    assert pt.loc[5002, "AVPC_OR_ADJACENT_DATE"] == pd.Timestamp("2020-07-01")
    assert pred["NEPC_T1_T2_T3"].dtype.kind == "i"
    assert not any(c.lower().startswith(("t_nepc_t", "t_avpc_or")) for c in pred.columns)

    assert pt.loc[5001, "AVPC"] == 0 and pd.isna(pt.loc[5001, "AVPC_DATE"])
    assert pt.loc[5002, "AVPC_DATE"] == pd.Timestamp("2020-08-01")
    assert cohort.filter(pl.col("DFCI_MRN") == 5002)["AVPC_DATE_SOURCE"][0] == "avpc_adj_a4_statement"
    assert pt.loc[5002, "t_avpc"] == 213
