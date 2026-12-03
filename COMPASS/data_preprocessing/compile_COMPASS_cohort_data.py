"""
Script Name: compile_COMPASS_cohort_data.py

Description:
Single entry point that builds the ADT-entry COMPASS prostate-cancer cohort's
ICD inclusion/exclusion record and ARPI/chemo-anchored survival (outcomes)
cohorts directly from the raw OncDRS 2025-03 pull.

  * compile_prostate_data.py    -- ICD cohort definition (the rest of that
                                    script's cohort-filtered health/meds/
                                    labs/somatic/PSA/platinum table dumps
                                    have been removed; downstream consumers
                                    now read the raw OncDRS tables directly --
                                    see longitudinal_data_processing.py).
  * prostate_arpi_survival_preprocessing.py -- per-patient ARPI/chemo-anchored
                                    survival cohort (age, treatment anchor,
                                    death, platinum time-to-event).
Cohort definitions (aligned with caia-project-compass):
Patients must have an ICD-10 C61 diagnosis with a date, male sex, at least five
PSA measurements, and dated ADT exposure on/after prostate diagnosis. Patients
are excluded for any PARP-inhibitor exposure, carboplatin/cisplatin exposure
before prostate diagnosis, or bladder, lung, head-and-neck, or testicular
cancer diagnosed strictly after first ADT anywhere in the record. This common
eligible MRN set drives two survival cohorts:

  * arpi -- eligible ADT-entry patients anchored on first ARPI/chemo exposure.
  * adt  -- eligible ADT-entry patients anchored on first ADT (GnRH
            agonist/antagonist or 1st-gen antiandrogen) exposure.

Other competing non-prostate primaries, and the four specified cancers when
diagnosed on or before ADT start, do not trigger this exclusion.

The former VTE-derived arms are omitted because the VTE prostate MRNs are
fully contained within the ICD-C61 universe.

Raw date handling:
All dates use the raw calendar columns directly (MED_START_DT, BIRTH_DT,
HYBRID_DEATH_DT, DERIVED_LAST_ALIVE_DATE), parsed with polars
str.to_datetime. The de-identified "days since reference" offset columns
(D_MED_START_DT, D_BIRTH_DT, ...) are NOT used.

Inputs (each overridable by flag; a raw OncDRS CSV or a merged Parquet from
PROFILE_data_processing -- see data_preprocessing_common/oncdrs_sources.py):
  * EHR_DIAGNOSIS.csv (--icd-source)          ICD-10 -> icd cohort + exclusion
  * MEDICATIONS.csv (--medications-source)    anchor + platinum drugs, read
                                               in-memory only -- not persisted
  * PT_INFO_STATUS_REGISTRATION.csv (--patient-status-source)
                                              birth date, sex, death/last-alive
  * OUTPT_LAB_RESULTS_LABS.csv (--labs-csv)   broad PSA-count flag
  * primary_subtype_labels.parquet (--subtype-labels)
                                              LLM NEPC (broad + t1-t3 tiers),
                                              AVPC and AVPC-adjacent labels +
                                              dates (LLM_clinical_annotations
                                              tasks/primary_subtype.py)

Outputs (in --out-dir, default NEPC_PROJ_PATH):
  * prostate_icd_data.csv                        (ICD inclusion/exclusion record)
  * prostate_arpi_survival_cohort_arpi.csv
  * prostate_adt_survival_cohort_adt.csv

Also writes matching bare DFCI_MRN-only CSVs to ``mrn_lists_dir``
(default ``NEPC_PROJ_PATH/mrn_lists/``): ``arpi_mrns.csv``, ``adt_mrns.csv``,
and ``platinum_MRN_list.csv``. The platinum list contains dated platinum
recipients from the eligible ADT-entry cohort only. ``platinum_any_MRN_list.csv``
(DFCI_MRN, PLATINUM_DATE) holds the first dated platinum of every ICD-C61
patient, with no eligibility restriction, for the Figure 2 cohort variants.

Finally, writes ``icd_prostate_mrn_flags.csv`` to ``mrn_lists_dir``. This
patient-level audit table includes every MRN with an ICD-10 C61 diagnosis and
binary indicators for dated prostate diagnosis, male sex, a competing
non-prostate primary, a specified post-ADT exclusion cancer, PARPi exposure,
pre-diagnosis platinum, ARPI/docetaxel exposure, post-diagnosis ADT exposure,
at least five broad PSA tests, and final eligibility.

Author: J. Patrick Connor
Date: 2026-07-18

Implementation note:
This script is fully polars (zero pandas) throughout. `data_preprocessing_common/fast_io.py`
supplies the shared cohort-filtering (`scan_filter`) and dirty-numeric
recovery (`recover_numeric`) helpers used to read MEDICATIONS.csv in memory.
"""

from __future__ import annotations

import argparse
import os
import sys

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from data_preprocessing_common import fast_io  # noqa: E402
from data_preprocessing_common.oncdrs_dedup import apply_dedup  # noqa: E402
from data_preprocessing_common.oncdrs_sources import scan_source  # noqa: E402

ID_COL = "DFCI_MRN"


def parse_mixed_datetime_expr(column: str) -> pl.Expr:
    """Parse ISO and US slash-formatted calendar dates row by row."""
    raw = pl.col(column).cast(pl.Utf8, strict=False).str.strip_chars()
    return pl.coalesce(
        raw.str.to_datetime(strict=False),
        raw.str.strptime(pl.Datetime, "%m/%d/%Y", strict=False),
        raw.str.strptime(pl.Datetime, "%m/%d/%Y %H:%M:%S", strict=False),
    )


# Paths
DATA_PATH = '/data/gusev/USERS/jpconnor/data/'
NEPC_PROJ_PATH = os.path.join(DATA_PATH, 'CAIA/COMPASS/')

PROFILE_PATH = '/data/gusev/PROFILE/CLINICAL/'
ONCDRS_PATH = os.path.join(PROFILE_PATH, 'OncDRS/ALL_2025_03/')

# Per-patient primary-subtype labels from the LLM_clinical_annotations repo
# (notebooks/primary_subtype.ipynb, tasks/primary_subtype.py): a full join of
# the per-note NEPC (nepc_labels.parquet), AVPC (avpc_labels.parquet) and
# AVPC-adjacent (avpc_adjacent_labels.parquet) pipelines, one row per patient,
# plus primary_label. Supplies the label-derived endpoints:
#   nepc_status == "nepc" / nepc_date -> "nepc" (broad; internal DFCI models)
#   nepc_t1                           -> "nepc_t1"       (pure NEPC)
#   nepc_t1 | nepc_t2                 -> "nepc_t1_t2"
#   nepc_t1 | nepc_t2 | nepc_t3       -> "nepc_t1_t2_t3"
#   primary_label == "avpc"          -> "avpc" (Figure 2 membership; NEPC priority)
#   earliest strict / explicit A4 date -> AVPC_DATE (never a NEPC fallback)
#   is_avpc | is_avpc_adjacent        -> "avpc_or_adjacent"
#   NEPC | AVPC                       -> AVPC_NEPC joint audit fields
# Union endpoints are dated at their earliest dated positive component.
LLM_ANNOTATIONS_PATH = os.path.join(DATA_PATH, 'LLM_annotations/')
# *_DATE_SOURCE value for an event date taken from stated_nepc_dx_date because
# the runner's own date was missing or unparseable.
STATED_DX_FALLBACK_SOURCE = 'stated_dx_fallback'

SUBTYPE_LABELS_PATH = os.path.join(
    LLM_ANNOTATIONS_PATH, 'LLM_primary_subtype/primary_subtype_labels.parquet'
)

# ARPI / defined-chemo anchor drugs (matches TREATMENT_ANCHOR_MEDS in
# longitudinal_data_processing.py: ARPIs/androgen-axis, taxanes, radium-223).
ARPI_ANCHOR_MEDS = {
    "ABIRATERONE ACETATE",
    "ENZALUTAMIDE",
    "APALUTAMIDE",
    "DAROLUTAMIDE",
    "DOCETAXEL",
    "CABAZITAXEL",
    "RADIUM RA 223 DICHLORIDE",
}
TREATMENT_ANCHOR_MEDS = ARPI_ANCHOR_MEDS

# ADT anchor drugs: GnRH agonists, GnRH antagonists, and first-generation
# antiandrogens (matches ADT_ANCHOR_MEDS in longitudinal_data_processing.py).
ADT_ANCHOR_MEDS = {
    # GnRH agonists
    "LEUPROLIDE ACETATE",
    "GOSERELIN ACETATE",
    "TRIPTORELIN",
    "TRIPTORELIN PAMOATE",
    "HISTRELIN ACETATE",
    # GnRH antagonists
    "DEGARELIX",
    # First-generation antiandrogens
    "BICALUTAMIDE",
    "FLUTAMIDE",
    "NILUTAMIDE",
}

ANCHOR_MED_SETS = {"arpi": ARPI_ANCHOR_MEDS, "adt": ADT_ANCHOR_MEDS}

# The MRN audit table requested below distinguishes ARPI/docetaxel exposure
# from the pipeline's broader treatment anchor, which additionally includes
# cabazitaxel and radium-223.
ARPI_DOCETAXEL_MEDS = {
    "ABIRATERONE ACETATE",
    "ENZALUTAMIDE",
    "APALUTAMIDE",
    "DAROLUTAMIDE",
    "DOCETAXEL",
}

PARPI_MEDS = {
    "OLAPARIB",
    "RUCAPARIB",
    "RUCAPARIB CAMSYLATE",
    "NIRAPARIB",
    "TALAZOPARIB",
    "TALAZOPARIB TOSYLATE",
}

# Broad PSA assay definition used by the longitudinal preprocessing gate.
BROAD_PSA_CODES = {
    "PSA",
    "PSAR",
    "PSATOTSCRN",
    "CPSA",
    "PSAMON",
    "PSAULT",
    "PSAT",
}
MIN_PSA_COUNT = 5

# The endpoint is restricted to exact single-agent carboplatin or cisplatin
# preferred-medication names. Combination-regimen labels and other platinum
# agents (including oxaliplatin) are intentionally excluded.
PLATINUM_MEDS = {"CARBOPLATIN", "CISPLATIN"}

# ICD-10-CM primary malignancies requested for exclusion when their diagnosis
# date is strictly after first ADT. Head and neck follows the standard
# topographic groupings C00-C14 and C30-C32.
POST_ADT_EXCLUSION_CANCER_GROUPS = {
    "bladder": {"C67"},
    "lung": {"C34"},
    "head_and_neck": {
        *(f"C{i:02d}" for i in range(0, 15)),
        "C30",
        "C31",
        "C32",
    },
    "testicular": {"C62"},
}
POST_ADT_EXCLUSION_CANCER_PREFIXES = set().union(
    *POST_ADT_EXCLUSION_CANCER_GROUPS.values()
)


def compute_first_prostate_diagnosis(icds: pl.DataFrame) -> pl.DataFrame:
    """Return the earliest dated ICD-C61 diagnosis for each patient."""
    return (
        icds.select(
            pl.col(ID_COL)
            .cast(pl.Float64, strict=False)
            .cast(pl.Int64, strict=False)
            .alias(ID_COL),
            pl.col("DIAGNOSIS_ICD10_CD")
            .cast(pl.Utf8)
            .str.to_uppercase()
            .str.strip_chars()
            .alias("_ICD_CODE"),
            parse_mixed_datetime_expr("START_DT").alias("DIAGNOSIS_DATE"),
        )
        .filter(
            pl.col("_ICD_CODE").str.starts_with("C61")
            & pl.col(ID_COL).is_not_null()
            & pl.col("DIAGNOSIS_DATE").is_not_null()
        )
        .group_by(ID_COL)
        .agg(pl.col("DIAGNOSIS_DATE").min())
    )


def compute_male_mrns(status_df: pl.DataFrame) -> set:
    """Return patients whose normalized PROFILE sex value is male."""
    normalized_gender = (
        pl.col("GENDER").cast(pl.Utf8).str.to_uppercase().str.strip_chars()
    )
    return set(
        status_df.filter(normalized_gender.is_in(["MALE", "M"]))[ID_COL]
        .drop_nulls()
        .to_list()
    )


def compute_eligible_mrns(
    *,
    c61_mrns: set,
    dated_diagnosis_mrns: set,
    male_mrns: set,
    psa_eligible_mrns: set,
    adt_post_diagnosis_mrns: set,
    parpi_mrns: set,
    platinum_pre_diagnosis_mrns: set,
    post_adt_exclusion_cancer_mrns: set,
) -> set:
    """Apply the seven CAIA-COMPASS entry/exclusion criteria."""
    included = (
        c61_mrns
        & dated_diagnosis_mrns
        & male_mrns
        & psa_eligible_mrns
        & adt_post_diagnosis_mrns
    )
    excluded = (
        parpi_mrns
        | platinum_pre_diagnosis_mrns
        | post_adt_exclusion_cancer_mrns
    )
    return included - excluded



# ---------------------------------------------------------------------------
# ICD cohort definition (shared by every output below)
# ---------------------------------------------------------------------------

def mark_non_prostate_primary_icd(icds: pl.DataFrame) -> pl.DataFrame:
    """Flag ICD rows that indicate a non-prostate PRIMARY malignancy."""
    codes = pl.col("DIAGNOSIS_ICD10_CD").cast(pl.Utf8).str.to_uppercase().str.strip_chars()

    letter = codes.str.extract(r'^([A-Z])', 1)
    number = codes.str.extract(r'^[A-Z](\d{2,3})', 1).cast(pl.Float64, strict=False)

    is_c00_c76 = (letter == 'C') & (number >= 0) & (number <= 76)
    is_c81_c96 = (letter == 'C') & (number >= 81) & (number <= 96)
    is_c97 = codes.str.starts_with('C97')
    is_c7a = codes.str.starts_with('C7A')
    is_c801 = codes.str.starts_with('C801') | codes.str.starts_with('C80.1')

    is_primary = is_c00_c76 | is_c81_c96 | is_c97 | is_c7a | is_c801
    is_prostate = codes.str.starts_with('C61')
    is_secondary = ((letter == 'C') & (number >= 77) & (number <= 79)) | codes.str.starts_with('C7B')
    is_nmsc = codes.str.starts_with('C44')
    is_nos = codes.str.starts_with('C80.9') | codes.str.starts_with('C809')

    non_prostate_primary = (
        is_primary
        & ~is_prostate
        & ~is_secondary
        & ~is_nmsc
        & ~is_nos
    )
    return icds.with_columns(non_prostate_primary.alias("NON_PROSTATE_PRIMARY_ICD10"))


def compute_non_prostate_primary_mrns(icds: pl.DataFrame) -> set:
    """MRNs with ANY ICD row indicating a competing non-prostate primary
    malignancy. Computed once from the full (cohort-independent) ICD history
    so it can be applied uniformly to every cohort MRN set below -- not just
    the ICD-derived one."""
    marked = mark_non_prostate_primary_icd(icds)
    non_prostate_ids = (
        marked.filter(pl.col("NON_PROSTATE_PRIMARY_ICD10"))[ID_COL]
        .cast(pl.Float64, strict=False)
        .cast(pl.Int64, strict=False)
    )
    return set(non_prostate_ids.drop_nulls().to_list())


def compute_post_adt_exclusion_cancer_mrns(
    icds: pl.DataFrame,
    adt_anchor_df: pl.DataFrame,
) -> set:
    """Return MRNs with a requested exclusion cancer diagnosed after ADT.

    Diagnosis on the ADT start date is retained: "post ADT start" is
    implemented as the strict comparison START_DT > TREATMENT_ANCHOR_DATE.
    Rows without a parseable diagnosis date cannot establish a post-ADT
    diagnosis and therefore do not trigger exclusion.
    """
    diagnosis = icds.select(
        pl.col(ID_COL)
        .cast(pl.Float64, strict=False)
        .cast(pl.Int64, strict=False)
        .alias(ID_COL),
        pl.col("DIAGNOSIS_ICD10_CD")
        .cast(pl.Utf8)
        .str.to_uppercase()
        .str.strip_chars()
        .str.extract(r"^(C\d{2})", 1)
        .alias("_ICD_PREFIX"),
        parse_mixed_datetime_expr("START_DT").alias("_DIAGNOSIS_DATE"),
    )
    post_adt = (
        diagnosis.filter(
            pl.col("_ICD_PREFIX").is_in(sorted(POST_ADT_EXCLUSION_CANCER_PREFIXES))
        )
        .join(adt_anchor_df, on=ID_COL, how="inner")
        .filter(pl.col("_DIAGNOSIS_DATE") > pl.col("TREATMENT_ANCHOR_DATE"))
    )
    return set(post_adt[ID_COL].drop_nulls().to_list())


def compute_prostate_cohort(icds: pl.DataFrame, non_prostate_primary_mrns: set):
    """Return (prostate_mrns, excluded_mrns) from an exploded ICD dataframe.

    prostate_mrns : patients with any C61 code, minus those with a
                    non-prostate primary ICD.
    """
    codes = icds["DIAGNOSIS_ICD10_CD"].cast(pl.Utf8).str.to_uppercase().str.strip_chars()
    is_c61 = codes.str.starts_with('C61')
    c61_ids = (
        icds.filter(is_c61)[ID_COL].cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
    )
    c61_mrns = set(c61_ids.drop_nulls().to_list())

    excluded = c61_mrns & non_prostate_primary_mrns
    prostate_mrns = c61_mrns - excluded
    print(
        f"ICD-C61 prostate cohort: {len(c61_mrns)} patients; "
        f"excluded {len(excluded)} with a non-prostate-primary ICD; "
        f"retained {len(prostate_mrns)}."
    )
    return prostate_mrns, excluded


def load_and_explode_icd(icd_path) -> pl.DataFrame:
    """Load the raw OncDRS EHR_DIAGNOSIS.csv and normalize it to one ICD-10
    code per row (columns DFCI_MRN, START_DT, DIAGNOSIS_ICD10_CD,
    DIAGNOSIS_ICD10_NM) -- the shape every downstream consumer here expects.

    Raw EHR_DIAGNOSIS packs up to THREE codes per diagnosis row across paired
    columns DIAGNOSIS_ICD10_CD/_NM, _CD2/_NM2, _CD3/_NM3. This mirrors the
    unpacking in the embedding project's extract_ICD_times.py: melt the three
    code/name pairs into one long table so a C61 sitting in _CD2 or _CD3 is not
    silently missed (the old single-column read only saw _CD).

    A pre-derived source that already has one code per row (i.e. only
    DIAGNOSIS_ICD10_CD, no _CD2/_CD3) is passed through unchanged so this
    remains compatible with timestamped_icd_info.csv.gz-style inputs.
    """
    icds_lf = scan_source(icd_path)

    pair_cols = [
        ('DIAGNOSIS_ICD10_CD', 'DIAGNOSIS_ICD10_NM'),
        ('DIAGNOSIS_ICD10_CD2', 'DIAGNOSIS_ICD10_NM2'),
        ('DIAGNOSIS_ICD10_CD3', 'DIAGNOSIS_ICD10_NM3'),
    ]
    schema_cols = icds_lf.collect_schema().names()
    extra_pairs = [(c, n) for c, n in pair_cols[1:] if c in schema_cols]

    # Legacy / already-flat source: only the primary code column present.
    # Not the raw EHR_DIAGNOSES shape, so it doesn't get deduped on the
    # EHR_DIAGNOSES key here -- and there is nothing to melt below, so
    # deduping before vs. after the (skipped) melt is moot anyway.
    if not extra_pairs:
        return icds_lf.collect()

    # Raw EHR_DIAGNOSIS source: dedup on the canonical EHR_DIAGNOSES key
    # BEFORE the melt below. The melt fans DIAGNOSIS_ICD10_CD/_CD2/_CD3 out
    # into separate rows and destroys the multi-code key the dedup needs, so
    # deduping after the melt would be meaningless (each melted row only
    # carries one code column, not the CD/CD2/CD3 triple the key is defined
    # over).
    icds = apply_dedup(icds_lf, "EHR_DIAGNOSES").collect()

    # Raw EHR_DIAGNOSIS: melt CD/CD2/CD3 (+ names) into one code per row,
    # carrying every other (non-code) column along on each melted row.
    all_pair_cols = {col for pair in pair_cols for col in pair}
    carry_cols = [c for c in icds.columns if c not in all_pair_cols]

    parts = []
    for cd_col, nm_col in pair_cols:
        if cd_col not in icds.columns:
            continue
        select_exprs = [pl.col(c) for c in carry_cols]
        select_exprs.append(pl.col(cd_col).alias("DIAGNOSIS_ICD10_CD"))
        if nm_col in icds.columns:
            select_exprs.append(pl.col(nm_col).alias("DIAGNOSIS_ICD10_NM"))
        else:
            select_exprs.append(pl.lit(None, dtype=pl.Utf8).alias("DIAGNOSIS_ICD10_NM"))
        parts.append(icds.select(select_exprs))

    exploded = pl.concat(parts, how="vertical_relaxed")
    # Drop rows whose (secondary/tertiary) code slot was empty.
    exploded = exploded.with_columns(
        pl.col("DIAGNOSIS_ICD10_CD").cast(pl.Utf8).str.strip_chars().str.to_uppercase()
    )
    exploded = exploded.filter(~pl.col("DIAGNOSIS_ICD10_CD").is_in(['', 'NAN', 'NONE']))
    return exploded


# ---------------------------------------------------------------------------
# ICD inclusion/exclusion output + in-memory medications read
# ---------------------------------------------------------------------------

def filter_and_save(filename, outname, cohort_mrns, cols=None, table=None) -> pl.DataFrame:
    """Stream `filename` lazily via polars, keep only cohort_mrns rows
    (and `cols` columns, if given), recover dirty-numeric columns, and write
    the result to `outname`. See `data_preprocessing_common/fast_io.py` for
    the shared scan/filter/recover implementation; this wrapper only adds the
    column re-projection (to preserve the exact requested column order) and
    the `.write_csv()` so output paths/signatures stay stable.

    `table`, if given, names the OncDRS table (see `oncdrs_sources.TABLE_FILES`)
    so `scan_filter` can dedup intra-release duplicate rows before any `cols=`
    projection; see `fast_io.scan_filter` and `data_preprocessing_common.oncdrs_dedup`.
    """
    filtered = filter_cohort(filename, cohort_mrns, cols=cols, table=table)
    filtered.write_csv(outname)
    return filtered


def filter_cohort(filename, cohort_mrns, cols=None, table=None) -> pl.DataFrame:
    """Same as `filter_and_save` but in-memory only -- no `.write_csv()`.
    Used for tables that feed the outcomes cohort but are not themselves
    persisted (e.g. MEDICATIONS.csv). See `filter_and_save` for `table=`."""
    lf = fast_io.scan_filter(filename, cohort_mrns, cols=cols, table=table)
    filtered = lf.collect()
    # Exclude ID_COL from recover_numeric's generic Utf8->Float64 cast: MRNs
    # are all-digit, so they'd otherwise become Float64, which doesn't match
    # the Int64 DFCI_MRN used everywhere else in this file (cohort, icds_filtered,
    # etc.) and fails polars joins on dtype mismatch. Cast explicitly to Int64
    # instead, consistent with the rest of the pipeline.
    filtered = fast_io.recover_numeric(filtered, exclude=(fast_io.ID_COL,))
    filtered = filtered.with_columns(
        pl.col(fast_io.ID_COL).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
    )
    if cols:
        filtered = filtered.select(list(cols))
    return filtered


def compute_psa_eligible_mrns(labs_path: str, c61_mrns: set) -> set:
    """Return MRNs with at least five deduplicated broad-PSA measurements."""
    labs = filter_cohort(
        labs_path,
        c61_mrns,
        cols=[ID_COL, "TEST_TYPE_CD"],
        # Deduplicate on the canonical full LABS key before projection.
        table="LABS",
    ).with_columns(
        pl.col("TEST_TYPE_CD")
        .cast(pl.Utf8)
        .str.to_uppercase()
        .str.strip_chars()
        .alias("TEST_TYPE_CD")
    )
    return set(
        labs.filter(pl.col("TEST_TYPE_CD").is_in(sorted(BROAD_PSA_CODES)))
        .group_by(ID_COL)
        .agg(pl.len().alias("_PSA_COUNT"))
        .filter(pl.col("_PSA_COUNT") >= MIN_PSA_COUNT)[ID_COL]
        .drop_nulls()
        .to_list()
    )


def compute_medication_exposure_mrns(meds: pl.DataFrame, medication_names: set) -> set:
    """Return MRNs with any matching normalized preferred-medication name."""
    normalized_name = (
        pl.col("NCI_PREFERRED_MED_NM")
        .cast(pl.Utf8)
        .str.to_uppercase()
        .str.strip_chars()
    )
    return set(
        meds.filter(normalized_name.is_in(sorted(medication_names)))[ID_COL]
        .drop_nulls()
        .to_list()
    )


def compile_cohort_tables(
    icd_mrns,
    all_cohort_mrns,
    icds: pl.DataFrame,
    medications_path,
    out_dir,
):
    """Write the ICD record (scoped to the widest C61 cohort) and return a
    medications table in memory (not persisted), scoped to the union of every
    cohort (`all_cohort_mrns`) so it can feed the outcomes
    cohort builder for both cohort definitions below. No other
    cohort-filtered raw-table dumps are written here -- longitudinal_data_processing.py
    now reads+scopes the raw OncDRS health/labs tables itself, and the
    somatic table is read directly by compile_MRNs_for_manual_review.py when
    needed.

    `medications_path` and `out_dir` are passed in (rather than read from the
    module-level constants) so a run against a different OncDRS source writes
    to its own output root instead of clobbering the default one.
    """
    icd_mrn_set = set(int(m) for m in icd_mrns)

    mrn_num = icds[ID_COL].cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)
    icds_filtered = icds.filter(mrn_num.is_in(list(icd_mrn_set)))
    icds_filtered.write_csv(os.path.join(out_dir, 'prostate_icd_data.csv'))

    meds = filter_cohort(
        medications_path, set(int(m) for m in all_cohort_mrns), table="MEDICATIONS"
    )

    return meds


def build_icd_prostate_mrn_flags(
    c61_mrns: set,
    non_prostate_primary_mrns: set,
    post_adt_exclusion_cancer_mrns: set,
    dated_diagnosis_mrns: set,
    male_mrns: set,
    parpi_mrns: set,
    arpi_docetaxel_post_diagnosis_mrns: set,
    adt_post_diagnosis_mrns: set,
    platinum_pre_diagnosis_mrns: set,
    eligible_mrns: set,
    psa_eligible_mrns: set,
) -> pl.DataFrame:
    """Build one audit row for every ICD-C61 patient.

    Criterion sets are computed once in main() and reused here so the audit
    flags cannot drift from the actual cohort-membership calculation.
    """
    c61_mrns = set(int(m) for m in c61_mrns)
    cohort = pl.DataFrame({ID_COL: sorted(c61_mrns)}, schema={ID_COL: pl.Int64})

    return cohort.with_columns(
        pl.col(ID_COL)
        .is_in(sorted(c61_mrns & non_prostate_primary_mrns))
        .cast(pl.Int8)
        .alias("HAS_NON_PROSTATE_PRIMARY"),
        pl.col(ID_COL)
        .is_in(sorted(dated_diagnosis_mrns))
        .cast(pl.Int8)
        .alias("DATED_PROSTATE_DIAGNOSIS"),
        pl.col(ID_COL)
        .is_in(sorted(male_mrns))
        .cast(pl.Int8)
        .alias("MALE"),
        pl.col(ID_COL)
        .is_in(sorted(c61_mrns & post_adt_exclusion_cancer_mrns))
        .cast(pl.Int8)
        .alias("HAS_POST_ADT_EXCLUSION_CANCER"),
        pl.col(ID_COL)
        .is_in(sorted(parpi_mrns))
        .cast(pl.Int8)
        .alias("PARPI_EXPOSED"),
        pl.col(ID_COL)
        .is_in(sorted(arpi_docetaxel_post_diagnosis_mrns))
        .cast(pl.Int8)
        .alias("ARPI_DOCETAXEL_EXPOSED"),
        pl.col(ID_COL)
        .is_in(sorted(adt_post_diagnosis_mrns))
        .cast(pl.Int8)
        .alias("ADT_EXPOSED"),
        pl.col(ID_COL)
        .is_in(sorted(platinum_pre_diagnosis_mrns))
        .cast(pl.Int8)
        .alias("PLATINUM_BEFORE_DIAGNOSIS"),
        pl.col(ID_COL)
        .is_in(sorted(psa_eligible_mrns))
        .cast(pl.Int8)
        .alias("HAS_5_OR_MORE_PSA_TESTS"),
        pl.col(ID_COL)
        .is_in(sorted(eligible_mrns))
        .cast(pl.Int8)
        .alias("ELIGIBLE"),
    )


# ---------------------------------------------------------------------------
# ARPI/chemo-anchored survival cohort (prostate_arpi_survival_preprocessing.py)
# ---------------------------------------------------------------------------

def load_medications_for_survival(meds: pl.DataFrame) -> pl.DataFrame:
    """Parse the raw calendar MED_START_DT for the anchor + platinum drug rows
    already filtered to the prostate cohort by compile_cohort_tables. Uses the
    original date column directly (NOT the de-identified D_MED_START_DT offset),
    matching how longitudinal_data_processing.py reads MED_START_DT downstream.
    """
    keep_meds = {m.upper() for m in ARPI_ANCHOR_MEDS | ADT_ANCHOR_MEDS | PLATINUM_MEDS}
    out = meds.with_columns(
        pl.col('NCI_PREFERRED_MED_NM').cast(pl.Utf8).str.to_uppercase().str.strip_chars().alias('NCI_PREFERRED_MED_NM')
    )
    out = out.filter(pl.col('NCI_PREFERRED_MED_NM').is_in(list(keep_meds)))
    out = out.with_columns(parse_mixed_datetime_expr('MED_START_DT').alias('MED_START_DT'))
    out = out.filter(pl.col('MED_START_DT').is_not_null())
    return out


def compute_treatment_anchor(
    meds: pl.DataFrame,
    meds_set: set = ARPI_ANCHOR_MEDS,
    diagnosis_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Earliest anchor-drug date, optionally restricted to on/after diagnosis."""
    anchor = meds.filter(pl.col('NCI_PREFERRED_MED_NM').is_in(list(meds_set)))
    anchor = anchor.filter(pl.col('MED_START_DT').is_not_null())
    if diagnosis_df is not None:
        anchor = (
            anchor.join(diagnosis_df, on=ID_COL, how="inner")
            .filter(pl.col("MED_START_DT") >= pl.col("DIAGNOSIS_DATE"))
        )
    return (
        anchor.group_by(ID_COL)
        .agg(pl.col('MED_START_DT').min())
        .rename({'MED_START_DT': 'TREATMENT_ANCHOR_DATE'})
    )


def compute_first_platinum(meds: pl.DataFrame) -> pl.DataFrame:
    """Earliest platinum MED_START_DT (and drug name) per patient."""
    plat = meds.filter(pl.col('NCI_PREFERRED_MED_NM').is_in(list(PLATINUM_MEDS)))
    plat = plat.filter(pl.col('MED_START_DT').is_not_null())
    plat = plat.sort('MED_START_DT').unique(subset=[ID_COL], keep='first')
    return plat.select([ID_COL, 'NCI_PREFERRED_MED_NM', 'MED_START_DT']).rename(
        {
            'NCI_PREFERRED_MED_NM': 'PLATINUM_MED',
            'MED_START_DT': 'PLATINUM_DATE',
        }
    )


# Union endpoints built from the primary-subtype label components. Each
# component is (flag column, date column, date-precision column, source tag);
# the tag is what lands in {NAME}_DATE_SOURCE when that component dates the
# union. AVPC_OR_ADJACENT is independent of every NEPC column.
_NEPC_T1 = ("nepc_t1", "nepc_t1_date", "nepc_t1_date_precision", "nepc_t1")
_NEPC_T2 = ("nepc_t2", "nepc_t2_date", "nepc_t2_date_precision", "nepc_t2")
_NEPC_T3 = ("nepc_t3", "nepc_t3_date", "nepc_t3_date_precision", "nepc_t3")
UNION_ENDPOINTS = {
    "NEPC_T1": (_NEPC_T1,),
    "NEPC_T1_T2": (_NEPC_T1, _NEPC_T2),
    "NEPC_T1_T2_T3": (_NEPC_T1, _NEPC_T2, _NEPC_T3),
    "AVPC_OR_ADJACENT": (
        ("is_avpc", "avpc_date", "avpc_date_precision", "avpc"),
        ("is_avpc_adjacent", "avpc_adjacent_date",
         "avpc_adjacent_date_precision", "avpc_adjacent"),
    ),
}


def union_endpoint(components, name: str) -> list[pl.Expr]:
    """Expressions for a union endpoint ``name`` over label ``components``.

    ``components`` is a sequence of (flag, date, precision, tag) column/tag
    tuples. Returns ``{name}`` (1 if any flag is True; null flags count as not
    positive), ``{name}_DATE`` (the earliest parsed date among the *positive*
    components; a negative component's date is ignored), and
    ``{name}_DATE_SOURCE`` / ``{name}_DATE_PRECISION`` (the tag / precision of
    the component supplying that date; ties go to the first listed). A
    positive union whose positive components are all undated gets a null
    date here and is handled by the stated-dx fallback afterwards.
    """
    positive = [
        pl.col(flag).cast(pl.Boolean, strict=False).fill_null(False)
        for flag, *_ in components
    ]
    dated = [
        pl.when(is_pos).then(parse_mixed_datetime_expr(date_col))
        .otherwise(pl.lit(None, dtype=pl.Datetime))
        for is_pos, (_flag, date_col, _prec, _tag) in zip(positive, components)
    ]
    earliest = pl.min_horizontal(dated)
    source = pl.lit(None, dtype=pl.Utf8)
    precision = pl.lit(None, dtype=pl.Utf8)
    # Build the when-chain back to front so the first listed component wins ties.
    for date_expr, (_flag, _date, prec_col, tag) in reversed(list(zip(dated, components))):
        supplies = date_expr.is_not_null() & (date_expr == earliest)
        source = pl.when(supplies).then(pl.lit(tag)).otherwise(source)
        precision = (
            pl.when(supplies).then(pl.col(prec_col).cast(pl.Utf8)).otherwise(precision)
        )
    return [
        pl.any_horizontal(positive).cast(pl.Int64).alias(name),
        earliest.alias(f"{name}_DATE"),
        source.alias(f"{name}_DATE_SOURCE"),
        precision.alias(f"{name}_DATE_PRECISION"),
    ]


def primary_avpc_endpoint(labels: pl.DataFrame) -> pl.DataFrame:
    """Match Figure 2's default primary_label, including NEPC precedence.

    The strict runner and explicit A4 statement can date an AVPC primary
    label. Other adjacent criteria and NEPC dates cannot date this endpoint.
    An undated positive keeps AVPC=1/AVPC_DATE=null and is excluded from
    time-to-event analysis downstream, never silently treated as a control.
    Existing is_avpc and AVPC_OR_ADJACENT semantics are otherwise unchanged.
    """
    label = pl.col("primary_label").cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    labels = labels.with_columns(label.alias("primary_label"))
    known = {"prad", "conventional", "avpc", "avpc_adjacent",
             "nepc", "nepc_t1", "nepc_t2", "nepc_t3"}
    if labels.filter(label.is_not_null() & ~label.is_in(sorted(known))).height:
        raise ValueError("Unknown primary_label; rebuild the Figure 2 primary-subtype export")
    primary_positive = label.eq("avpc").fill_null(False)
    strict = pl.col("is_avpc").cast(pl.Boolean, strict=False).fill_null(False)
    explicit = pl.col("avpc_adj_a4_statement_met").cast(pl.Boolean, strict=False).fill_null(False)
    if labels.filter(primary_positive & ~(strict | explicit)).height:
        raise ValueError("AVPC primary_label lacks strict AVPC or explicit A4 evidence; rebuild labels")
    strict_date = pl.when(strict).then(parse_mixed_datetime_expr("avpc_date"))
    explicit_date = pl.when(explicit).then(parse_mixed_datetime_expr("avpc_adj_a4_statement_date"))
    date = pl.min_horizontal(strict_date, explicit_date)
    source = (pl.when(strict_date.is_not_null() & (strict_date == date))
              .then(pl.lit("avpc_runner"))
              .when(explicit_date.is_not_null() & (explicit_date == date))
              .then(pl.lit("avpc_adj_a4_statement")))
    return labels.with_columns(
        primary_positive.cast(pl.Int64).alias("AVPC"),
        pl.when(primary_positive).then(date).otherwise(pl.lit(None, dtype=pl.Datetime)).alias("AVPC_DATE"),
        pl.when(primary_positive).then(source).otherwise(pl.lit(None, dtype=pl.Utf8)).alias("avpc_date_source"),
    )


def load_subtype_labels(path) -> pl.DataFrame:
    """Load the LLM NEPC / AVPC / primary-subtype labels keyed by patient.

    Written by LLM_clinical_annotations notebooks/primary_subtype.ipynb, which
    full-joins the per-note pipelines' ``nepc_labels.parquet`` (tasks/nepc),
    ``avpc_labels.parquet`` (tasks/avpc) and ``avpc_adjacent_labels.parquet``
    into one row per patient and adds ``primary_label``. The AVPC endpoint matches Figure 2's default primary label, with NEPC
    tiers taking precedence. Dates use the earliest available strict-AVPC or
    validated explicit A4 statement date, not a generic adjacent or NEPC date:

      nepc_status == "nepc" -> NEPC                 (any gated NE finding)
      nepc_date             -> NEPC_DATE
      nepc_date_source      -> NEPC_DATE_SOURCE
      nepc_date_precision   -> NEPC_DATE_PRECISION
      nepc_review_status    -> NEPC_LABEL_SOURCE
      has_stated_nepc_dx    -> NEPC_STATED_DX       (strict tier, audit only)
      stated_nepc_dx_date   -> NEPC_STATED_DX_DATE  (also the date fallback)
      primary_label == avpc -> AVPC                 (same membership as Figure 2)
      earliest strict/A4   -> AVPC_DATE
      (derived)             -> AVPC_DATE_SOURCE     ("avpc_runner" / "avpc_adj_a4_statement")
      avpc_review_status    -> AVPC_LABEL_SOURCE
      n_avpc_criteria       -> AVPC_N_CRITERIA      (audit only)
      avpc_criteria         -> AVPC_CRITERIA        (comma-joined, audit only)
      primary_label         -> PRIMARY_LABEL        (AVPC endpoint definition and audit)

    Union endpoints over the NEPC pathology tiers (t1 definitive small-cell /
    large-cell / high-grade NE carcinoma; t2 poorly differentiated carcinoma
    with NE features; t3 adenocarcinoma with NE differentiation) and the AVPC
    arms, built by ``union_endpoint``:

      nepc_t1                     -> NEPC_T1           (+ _DATE/_DATE_SOURCE/
      nepc_t1 | nepc_t2           -> NEPC_T1_T2           _DATE_PRECISION)
      nepc_t1 | nepc_t2 | nepc_t3 -> NEPC_T1_T2_T3
      is_avpc | is_avpc_adjacent  -> AVPC_OR_ADJACENT  (independent of NEPC)
      avpc_adj_review_status      -> AVPC_ADJ_LABEL_SOURCE

    A union is positive when any component is True; its date is the earliest
    *dated* positive component, and its date source / precision are that
    component's (``*_DATE_SOURCE`` holds the component name, e.g. "nepc_t2").
    A null (unresolved) component counts as not positive, i.e. censored.

    ``date_source`` ("stated" vs the note-date fallback, which records earliest
    *documentation* rather than onset) and ``date_precision`` (partial stated
    dates are normalized upstream to the period start) ride through unfiltered
    for a downstream sensitivity analysis.

    A null label means that pipeline never read the patient's notes
    (review_status "failed" / "not_run"). Like a patient missing from the file,
    it is censored as 0 rather than dropped; the review status is kept in
    ``*_LABEL_SOURCE`` so a sensitivity analysis can exclude them.

    For NEPC and the unchanged union endpoints, a positive whose own date is
    missing or unparseable (for a union: none of
    its positive components is dated) falls back to
    ``stated_nepc_dx_date`` (the only stated-diagnosis date upstream; the AVPC
    runner records none of its own), with ``*_DATE_SOURCE`` set to
    ``STATED_DX_FALLBACK_SOURCE``. AVPC never uses that NEPC fallback. A positive still undated after any applicable fallback
    keeps its label (event = 1) and a null date, so its TT_* is null and it is
    excluded from that endpoint's analysis -- not censored as event-free, and
    still present for every other endpoint.

    Dates arrive as ISO ``YYYY-MM-DD`` *strings*, not a date type, so they are
    parsed here with the same permissive parser used for the OncDRS date columns.

    Returns an empty frame with the right schema when ``path`` is missing, so a
    run without the annotations mounted still produces the platinum cohort.
    """
    empty = pl.DataFrame(
        schema={
            ID_COL: pl.Int64,
            "NEPC_DATE": pl.Datetime,
            "NEPC": pl.Int64,
            "NEPC_DATE_SOURCE": pl.Utf8,
            "NEPC_DATE_PRECISION": pl.Utf8,
            "NEPC_LABEL_SOURCE": pl.Utf8,
            "NEPC_STATED_DX": pl.Int64,
            "NEPC_STATED_DX_DATE": pl.Datetime,
            "AVPC_DATE": pl.Datetime,
            "AVPC": pl.Int64,
            "AVPC_DATE_SOURCE": pl.Utf8,
            "AVPC_LABEL_SOURCE": pl.Utf8,
            "AVPC_N_CRITERIA": pl.Int64,
            "AVPC_CRITERIA": pl.Utf8,
            **{
                f"{name}{suffix}": dtype
                for name in UNION_ENDPOINTS
                for suffix, dtype in (
                    ("", pl.Int64),
                    ("_DATE", pl.Datetime),
                    ("_DATE_SOURCE", pl.Utf8),
                    ("_DATE_PRECISION", pl.Utf8),
                )
            },
            "AVPC_ADJ_LABEL_SOURCE": pl.Utf8,
            "PRIMARY_LABEL": pl.Utf8,
        }
    )
    if path is None:
        return empty
    if not os.path.exists(path):
        print(
            f"[subtype] labels not found at {path}; emitting null NEPC/AVPC "
            "columns. The platinum endpoint is unaffected; the nepc and avpc "
            "endpoints cannot be modelled from this cohort."
        )
        return empty

    labels = pl.read_parquet(path)
    required = {ID_COL, "nepc_status", "nepc_date", "is_avpc", "avpc_date",
                "primary_label", "avpc_adj_a4_statement_met", "avpc_adj_a4_statement_date"}
    required |= {
        col
        for components in UNION_ENDPOINTS.values()
        for flag, date_col, _precision, _tag in components
        for col in (flag, date_col)
    }
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(
            f"{path} is missing expected columns: {sorted(missing)}. Expected the "
            "primary_subtype_labels.parquet schema from LLM_clinical_annotations "
            "notebooks/prostate_subtype/primary_subtype.ipynb, including primary_label "
            "and explicit A4 statement flag/date fields. The NEPC tier (nepc_t1..t3) and "
            "AVPC-adjacent columns require labels built at or after "
            "LLM_clinical_annotations commit 1ee501e; re-run primary_subtype.ipynb."
        )

    # Match the upstream writer's exact-integer MRN handling: cast via Float64
    # would lose precision on long MRNs, and a string/float mismatch here would
    # silently drop every join match.
    labels = labels.with_columns(
        pl.col(ID_COL).cast(pl.Utf8, strict=False).str.strip_chars()
        .str.replace(r"\.0$", "").cast(pl.Int64, strict=False).alias(ID_COL)
    ).filter(pl.col(ID_COL).is_not_null())

    duplicates = labels.filter(pl.col(ID_COL).is_duplicated())
    if len(duplicates):
        raise ValueError(
            f"{path} contains {duplicates[ID_COL].n_unique()} duplicated MRNs; "
            "primary_subtype_labels is expected to be one row per patient."
        )

    for optional, dtype in (
        ("nepc_date_source", pl.Utf8),
        ("nepc_date_precision", pl.Utf8),
        ("nepc_review_status", pl.Utf8),
        ("has_stated_nepc_dx", pl.Boolean),
        ("stated_nepc_dx_date", pl.Utf8),
        ("avpc_review_status", pl.Utf8),
        ("n_avpc_criteria", pl.Int64),
        ("avpc_criteria", pl.Utf8),
        ("avpc_adj_review_status", pl.Utf8),
        ("nepc_t1_date_precision", pl.Utf8),
        ("nepc_t2_date_precision", pl.Utf8),
        ("nepc_t3_date_precision", pl.Utf8),
        ("avpc_adjacent_date_precision", pl.Utf8),
        ("avpc_date_precision", pl.Utf8),
    ):
        if optional not in labels.columns:
            labels = labels.with_columns(pl.lit(None, dtype=dtype).alias(optional))
    if isinstance(labels.schema["avpc_criteria"], pl.List):
        labels = labels.with_columns(
            pl.col("avpc_criteria").cast(pl.List(pl.Utf8)).list.join(",")
        )

    # Unread notes are not evidence of absence, but the endpoint contract is
    # "unscored = censored". Make the count visible since it is otherwise silent.
    for flag, status_col, name in (
        ("nepc_status", "nepc_review_status", "nepc"),
        ("is_avpc", "avpc_review_status", "avpc"),
        ("is_avpc_adjacent", "avpc_adj_review_status", "avpc_adjacent"),
    ):
        unresolved = labels.filter(pl.col(flag).is_null())
        if len(unresolved):
            counts = unresolved.group_by(status_col).len().sort("len", descending=True)
            summary = "; ".join(
                f"{row[0] if row[0] is not None else 'null'}={row[1]}"
                for row in counts.iter_rows()
            )
            print(
                f"[{name}] {len(unresolved)} patient(s) have no resolved label "
                f"({summary}); censoring them."
            )

    labels = labels.with_columns(
        parse_mixed_datetime_expr("nepc_date").alias("NEPC_DATE"),
        pl.col("nepc_status").cast(pl.Utf8).eq("nepc")
        .fill_null(False).cast(pl.Int64).alias("NEPC"),
        parse_mixed_datetime_expr("stated_nepc_dx_date").alias("NEPC_STATED_DX_DATE"),
        pl.col("has_stated_nepc_dx").cast(pl.Boolean, strict=False)
        .cast(pl.Int64).alias("NEPC_STATED_DX"),
        pl.col("n_avpc_criteria").cast(pl.Int64, strict=False).alias("AVPC_N_CRITERIA"),
    )
    labels = primary_avpc_endpoint(labels)
    for name, components in UNION_ENDPOINTS.items():
        labels = labels.with_columns(union_endpoint(components, name))

    # Positives whose own date is missing/unparseable fall back to the stated
    # NEPC diagnosis date (the only stated-diagnosis date upstream, used for
    # NEPC/union endpoints only; never AVPC). Anything still undated keeps event = 1 with a null date: the
    # null TT_* then excludes the patient from that endpoint's analysis rather
    # than counting them as event-free through follow-up.
    stated_dx_date = pl.col("NEPC_STATED_DX_DATE")
    for event, date_col, source_col, precision_col, name in (
        ("NEPC", "NEPC_DATE", "nepc_date_source", "nepc_date_precision", "nepc"),
        *(
            (name, f"{name}_DATE", f"{name}_DATE_SOURCE",
             f"{name}_DATE_PRECISION", name.lower())
            for name in UNION_ENDPOINTS
        ),
    ):
        needs_fallback = pl.col(event).eq(1) & pl.col(date_col).is_null()
        fillable = needs_fallback & stated_dx_date.is_not_null()
        n_undated = labels.filter(needs_fallback).height
        n_filled = labels.filter(fillable).height
        if n_undated:
            print(
                f"[{name}] {n_undated} positive label(s) have no parseable "
                f"{name}_date: {n_filled} dated from stated_nepc_dx_date; "
                f"{n_undated - n_filled} still undated and excluded from the "
                f"{name} endpoint."
            )
        updates = [
            pl.when(fillable).then(stated_dx_date)
            .otherwise(pl.col(date_col)).alias(date_col),
            pl.when(fillable).then(pl.lit(STATED_DX_FALLBACK_SOURCE))
            .otherwise(pl.col(source_col).cast(pl.Utf8)).alias(source_col),
        ]
        if precision_col is not None:
            # Upstream precision described the (absent) nepc_date, not the
            # stated diagnosis date, so it no longer applies.
            updates.append(
                pl.when(fillable).then(pl.lit(None, dtype=pl.Utf8))
                .otherwise(pl.col(precision_col).cast(pl.Utf8)).alias(precision_col)
            )
        labels = labels.with_columns(updates)

    return labels.select(
        [
            ID_COL,
            "NEPC_DATE",
            "NEPC",
            pl.col("nepc_date_source").cast(pl.Utf8).alias("NEPC_DATE_SOURCE"),
            pl.col("nepc_date_precision").cast(pl.Utf8).alias("NEPC_DATE_PRECISION"),
            pl.col("nepc_review_status").cast(pl.Utf8).alias("NEPC_LABEL_SOURCE"),
            "NEPC_STATED_DX",
            "NEPC_STATED_DX_DATE",
            "AVPC_DATE",
            "AVPC",
            pl.col("avpc_date_source").alias("AVPC_DATE_SOURCE"),
            pl.col("avpc_review_status").cast(pl.Utf8).alias("AVPC_LABEL_SOURCE"),
            "AVPC_N_CRITERIA",
            pl.col("avpc_criteria").cast(pl.Utf8).alias("AVPC_CRITERIA"),
            *(
                f"{name}{suffix}"
                for name in UNION_ENDPOINTS
                for suffix in ("", "_DATE", "_DATE_SOURCE", "_DATE_PRECISION")
            ),
            pl.col("avpc_adj_review_status").cast(pl.Utf8).alias("AVPC_ADJ_LABEL_SOURCE"),
            pl.col("primary_label").cast(pl.Utf8).alias("PRIMARY_LABEL"),
        ]
    )


def compute_platinum_pre_diagnosis_mrns(
    platinum_df: pl.DataFrame,
    diagnosis_df: pl.DataFrame,
) -> set:
    """Patients whose earliest carboplatin/cisplatin predates prostate diagnosis."""
    prior = (
        platinum_df.join(diagnosis_df, on=ID_COL, how="inner")
        .filter(pl.col("PLATINUM_DATE") < pl.col("DIAGNOSIS_DATE"))
    )
    return set(prior[ID_COL].drop_nulls().to_list())


def load_patient_status(path) -> pl.DataFrame:
    """Load birth date, sex, and death / last-alive info from the
    PT_INFO_STATUS_REGISTRATION table (`path` is the file itself -- raw
    OncDRS CSV or merged Parquet). All dates use the raw calendar columns
    (BIRTH_DT, HYBRID_DEATH_DT, DERIVED_LAST_ALIVE_DATE) directly -- NOT the
    de-identified D_BIRTH_DT offset.

    Returns a dataframe with:
        DFCI_MRN, BIRTH_DATE, GENDER, DEATH_DATE, LAST_CONTACT_DATE
    """
    # apply_dedup here is for cross-variant symmetry with profile_data (whose
    # merged parquet already went through the notebook's per-column coalesce)
    # -- it operates on raw source column names (BIRTH_DT, GENDER_NM, ...), so
    # it runs before the renamed/parsed columns built below. On the single
    # ALL_2025_03 release this reduces to plain drop_nulls().first() per
    # column (see oncdrs_dedup._apply_coalesce's docstring for why that's
    # exactly equivalent here, not just an approximation), so N source rows
    # should equal M unique MRNs below -- the "[patient-status] N -> M" print
    # is a free check of that.
    pt = apply_dedup(scan_source(path), "PT_INFO_STATUS_REGISTRATION").collect()

    # All dates are raw calendar strings.
    pt = pt.with_columns(
        parse_mixed_datetime_expr('BIRTH_DT').alias('BIRTH_DATE'),
        parse_mixed_datetime_expr('HYBRID_DEATH_DT').alias('DEATH_DATE'),
        parse_mixed_datetime_expr('DERIVED_LAST_ALIVE_DATE').alias('LAST_CONTACT_DATE'),
        pl.when(
            pl.col('GENDER_NM')
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .is_in(['', 'NAN', 'NONE', 'NULL'])
        )
        .then(None)
        .otherwise(pl.col('GENDER_NM').cast(pl.Utf8).str.strip_chars())
        .alias('GENDER'),
        # infer_schema_length=0 reads every column (including DFCI_MRN) as
        # Utf8; cast back to Int64 here so this frame's join key matches the
        # Int64 DFCI_MRN used everywhere else (e.g. build_survival_cohort's
        # `cohort` frame), instead of failing the join on dtype mismatch.
        pl.col(ID_COL).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False).alias(ID_COL),
    )

    # Merged PROFILE releases can contribute multiple status rows for one MRN,
    # including sparse rows from a newer pull. Collapse field-by-field before
    # joining to the cohort so an arbitrary null row cannot erase demographics.
    # Birth date and gender are stable patient attributes; death and last-contact
    # dates use the latest available date.
    #
    # This now runs on top of a frame apply_dedup() already coalesced above
    # (raw source column names), so it is NOT made redundant by that step --
    # it is doing different work on different columns:
    #   - it runs on RENAMED, PARSED columns (BIRTH_DATE, GENDER, DEATH_DATE,
    #     LAST_CONTACT_DATE, derived just above), where apply_dedup ran on raw
    #     source names (BIRTH_DT, GENDER_NM, ...);
    #   - because it runs after date parsing, it also collapses rows that
    #     differ only in date *formatting* (e.g. "2024-01-02" vs
    #     "2024-01-02 00:00:00" parse to the same datetime but are distinct
    #     Utf8 strings apply_dedup's exact/coalesce logic would treat as
    #     different) -- exactly the Utf8-vs-parsed normalization gap
    #     apply_dedup cannot close on its own;
    #   - its DEATH_DATE.max() / LAST_CONTACT_DATE.max() are more conservative
    #     than apply_dedup's generic drop_nulls().first() for those two
    #     fields specifically.
    status = (
        pt.filter(pl.col(ID_COL).is_not_null())
        .group_by(ID_COL)
        .agg(
            pl.col('BIRTH_DATE').drop_nulls().first().alias('BIRTH_DATE'),
            pl.col('GENDER').drop_nulls().first().alias('GENDER'),
            pl.col('DEATH_DATE').max().alias('DEATH_DATE'),
            pl.col('LAST_CONTACT_DATE').max().alias('LAST_CONTACT_DATE'),
        )
    )
    n_birth = int(status['BIRTH_DATE'].is_not_null().sum())
    n_gender = int(status['GENDER'].is_not_null().sum())
    print(
        "[patient-status] "
        f"{len(pt):,} source rows -> {len(status):,} unique MRNs; "
        f"birth date present={n_birth:,}; gender present={n_gender:,}"
    )
    if len(status) and (n_birth == 0 or n_gender == 0):
        missing_fields = [
            name
            for name, count in (("parsed BIRTH_DT", n_birth), ("GENDER_NM", n_gender))
            if count == 0
        ]
        raise ValueError(
            "PT_INFO_STATUS_REGISTRATION has no usable values for "
            f"{', '.join(missing_fields)} after parsing."
        )
    return status


def build_survival_cohort(
    prostate_mrns,
    anchor_df: pl.DataFrame,
    platinum_df: pl.DataFrame,
    status_df: pl.DataFrame,
    subtype_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Assemble the per-patient ARPI/chemo-anchored survival table."""
    cohort = pl.DataFrame({ID_COL: sorted(int(m) for m in prostate_mrns)})

    cohort = cohort.join(status_df, on=ID_COL, how='left')
    cohort = cohort.join(anchor_df, on=ID_COL, how='left')
    cohort = cohort.join(platinum_df, on=ID_COL, how='left')
    if subtype_df is None:
        subtype_df = load_subtype_labels(None)
    cohort = cohort.join(subtype_df, on=ID_COL, how='left')
    # Patients absent from the labels file were never scored; they are censored
    # for both endpoints, not missing-as-event. Their label source says so,
    # distinct from the review statuses of patients the pipelines did see.
    cohort = cohort.with_columns(
        pl.col('NEPC').fill_null(0).cast(pl.Int64),
        pl.col('AVPC').fill_null(0).cast(pl.Int64),
        pl.col('NEPC_LABEL_SOURCE').fill_null('missing_from_labels'),
        pl.col('AVPC_LABEL_SOURCE').fill_null('missing_from_labels'),
        pl.col('AVPC_ADJ_LABEL_SOURCE').fill_null('missing_from_labels'),
        *(pl.col(name).fill_null(0).cast(pl.Int64) for name in UNION_ENDPOINTS),
    )

    # AVPC_NEPC is the union of the two modeled endpoints (audit only, not a
    # model endpoint). Timing uses NEPC precedence: when NEPC fires, the event
    # is dated at NEPC_DATE regardless of whether AVPC was met earlier;
    # otherwise it is dated at AVPC_DATE. An arm still undated after the
    # stated-dx fallback leaves AVPC_NEPC_DATE (and so TT_AVPC_NEPC) null when
    # it is the dating arm, excluding the patient from the union as well.
    has_nepc_event = pl.col('NEPC').eq(1)
    has_avpc_event = pl.col('AVPC').eq(1)
    cohort = cohort.with_columns(
        (has_nepc_event | has_avpc_event).cast(pl.Int64).alias('AVPC_NEPC'),
        pl.when(has_nepc_event).then(pl.col('NEPC_DATE'))
        .when(has_avpc_event).then(pl.col('AVPC_DATE'))
        .otherwise(None)
        .alias('AVPC_NEPC_DATE'),
        # Only the NEPC arm carries date precision; the AVPC arm's source is
        # derived in load_subtype_labels (runner date vs stated-dx fallback).
        pl.when(has_nepc_event).then(pl.col('NEPC_DATE_SOURCE'))
        .when(has_avpc_event).then(pl.col('AVPC_DATE_SOURCE'))
        .otherwise(None)
        .alias('AVPC_NEPC_DATE_SOURCE'),
        pl.when(has_nepc_event).then(pl.col('NEPC_DATE_PRECISION'))
        .otherwise(None)
        .alias('AVPC_NEPC_DATE_PRECISION'),
        pl.when(has_nepc_event).then(pl.lit('nepc'))
        .when(has_avpc_event).then(pl.lit('avpc'))
        .otherwise(pl.lit('negative'))
        .alias('AVPC_NEPC_LABEL_SOURCE'),
    )

    cohort = cohort.with_columns(
        (
            (pl.col('TREATMENT_ANCHOR_DATE') - pl.col('BIRTH_DATE')).dt.total_days()
            / 365.2425
        ).alias('AGE')
    )

    cohort = cohort.with_columns(
        pl.col('DEATH_DATE').fill_null(pl.col('LAST_CONTACT_DATE')).alias('FOLLOW_UP_END_DATE')
    )

    cohort = cohort.with_columns(
        pl.col('DEATH_DATE').is_not_null().cast(pl.Int64).alias('DEATH')
    )
    cohort = cohort.with_columns(
        (pl.col('FOLLOW_UP_END_DATE') - pl.col('TREATMENT_ANCHOR_DATE')).dt.total_days().alias('TT_DEATH')
    )

    has_platinum = pl.col('PLATINUM_DATE').is_not_null()
    cohort = cohort.with_columns(has_platinum.cast(pl.Int64).alias('PLATINUM'))
    platinum_end = pl.when(has_platinum).then(pl.col('PLATINUM_DATE')).otherwise(pl.col('FOLLOW_UP_END_DATE'))
    cohort = cohort.with_columns(
        (platinum_end - pl.col('TREATMENT_ANCHOR_DATE')).dt.total_days().alias('TT_PLATINUM')
    )

    # NEPC mirrors platinum exactly: event date when the event occurred, else
    # censored at end of follow-up.
    has_nepc = pl.col('NEPC').eq(1)
    nepc_end = pl.when(has_nepc).then(pl.col('NEPC_DATE')).otherwise(pl.col('FOLLOW_UP_END_DATE'))
    cohort = cohort.with_columns(
        (nepc_end - pl.col('TREATMENT_ANCHOR_DATE')).dt.total_days().alias('TT_NEPC')
    )

    # AVPC_NEPC mirrors NEPC/platinum exactly: event date when the event
    # occurred, else censored at end of follow-up.
    has_avpc_nepc = pl.col('AVPC_NEPC').eq(1)
    avpc_nepc_end = (
        pl.when(has_avpc_nepc).then(pl.col('AVPC_NEPC_DATE')).otherwise(pl.col('FOLLOW_UP_END_DATE'))
    )
    cohort = cohort.with_columns(
        (avpc_nepc_end - pl.col('TREATMENT_ANCHOR_DATE')).dt.total_days().alias('TT_AVPC_NEPC')
    )

    # AVPC (Figure 2 primary_label == avpc; NEPC tiers take precedence)
    # mirrors AVPC_NEPC/NEPC/platinum exactly: event date when the event
    # occurred, else censored at end of follow-up.
    has_avpc = pl.col('AVPC').eq(1)
    avpc_end = pl.when(has_avpc).then(pl.col('AVPC_DATE')).otherwise(pl.col('FOLLOW_UP_END_DATE'))
    cohort = cohort.with_columns(
        (avpc_end - pl.col('TREATMENT_ANCHOR_DATE')).dt.total_days().alias('TT_AVPC')
    )

    no_anchor = pl.col('TREATMENT_ANCHOR_DATE').is_null()
    cohort = cohort.with_columns(
        pl.when(no_anchor).then(None).otherwise(pl.col('AGE')).alias('AGE'),
        pl.when(no_anchor).then(None).otherwise(pl.col('TT_DEATH')).alias('TT_DEATH'),
        pl.when(no_anchor).then(None).otherwise(pl.col('TT_PLATINUM')).alias('TT_PLATINUM'),
        pl.when(no_anchor).then(None).otherwise(pl.col('TT_NEPC')).alias('TT_NEPC'),
        pl.when(no_anchor).then(None).otherwise(pl.col('TT_AVPC_NEPC')).alias('TT_AVPC_NEPC'),
        pl.when(no_anchor).then(None).otherwise(pl.col('TT_AVPC')).alias('TT_AVPC'),
    )

    return cohort.select(
        [
            ID_COL,
            'GENDER',
            'AGE',
            'BIRTH_DATE',
            'TREATMENT_ANCHOR_DATE',
            'FOLLOW_UP_END_DATE',
            'DEATH_DATE',
            'LAST_CONTACT_DATE',
            'TT_DEATH',
            'DEATH',
            'PLATINUM_MED',
            'PLATINUM_DATE',
            'TT_PLATINUM',
            'PLATINUM',
            'NEPC_DATE',
            'TT_NEPC',
            'NEPC',
            'NEPC_DATE_SOURCE',
            'NEPC_DATE_PRECISION',
            'NEPC_LABEL_SOURCE',
            'NEPC_STATED_DX',
            'NEPC_STATED_DX_DATE',
            'AVPC_NEPC_DATE',
            'TT_AVPC_NEPC',
            'AVPC_NEPC',
            'AVPC_NEPC_DATE_SOURCE',
            'AVPC_NEPC_DATE_PRECISION',
            'AVPC_NEPC_LABEL_SOURCE',
            'AVPC_DATE',
            'TT_AVPC',
            'AVPC',
            'AVPC_DATE_SOURCE',
            'AVPC_LABEL_SOURCE',
            'AVPC_N_CRITERIA',
            'AVPC_CRITERIA',
            # Tier / adjacent union endpoints (federated transfer only; no
            # TT_* since the transfer derives durations from the dates).
            *(
                f'{name}{suffix}'
                for name in UNION_ENDPOINTS
                for suffix in ('', '_DATE', '_DATE_SOURCE', '_DATE_PRECISION')
            ),
            'AVPC_ADJ_LABEL_SOURCE',
            'PRIMARY_LABEL',
        ]
    )


def summarize_survival_cohort(cohort: pl.DataFrame, label="cohort"):
    n = len(cohort)
    n_anchor = cohort['TREATMENT_ANCHOR_DATE'].is_not_null().sum()
    print(f"\n=== Survival cohort summary ({label}) ===")
    print(f"Total eligible patients: {n}")
    print(f"With the {label.upper()} analysis anchor: {n_anchor}")
    anchored = cohort.filter(pl.col('TREATMENT_ANCHOR_DATE').is_not_null())
    print(
        "Anchored demographics present: "
        f"age={anchored['AGE'].is_not_null().sum():,}/{len(anchored):,}; "
        f"gender={anchored['GENDER'].is_not_null().sum():,}/{len(anchored):,}"
    )
    print(f"Deaths: {int(cohort['DEATH'].sum())}")
    print(f"Received platinum: {int(cohort['PLATINUM'].sum())}")
    with_times = cohort.filter(pl.col('TT_DEATH').is_not_null())
    if len(with_times):
        print(
            f"Median TT_DEATH (days): {with_times['TT_DEATH'].median():.0f}; "
            f"median TT_PLATINUM (days): {with_times['TT_PLATINUM'].median():.0f}"
        )

    if 'NEPC' in cohort.columns:
        n_nepc = int(cohort['NEPC'].sum())
        print(f"NEPC diagnosis: {n_nepc}")
        if n_nepc:
            nepc_times = cohort.filter(
                pl.col('NEPC').eq(1) & pl.col('TT_NEPC').is_not_null()
            )
            if len(nepc_times):
                print(
                    f"Median TT_NEPC among events (days): "
                    f"{nepc_times['TT_NEPC'].median():.0f}"
                )
            # Event provenance: "note_date" dates mean earliest documentation
            # rather than onset, and year/month precision was normalized to a
            # period start upstream. Both are reported here so the run log
            # records how much of the signal rests on each.
            for col, title in (
                ('NEPC_DATE_SOURCE', 'date source'),
                ('NEPC_DATE_PRECISION', 'date precision'),
                ('NEPC_LABEL_SOURCE', 'label source'),
            ):
                if col not in cohort.columns:
                    continue
                counts = (
                    cohort.filter(pl.col('NEPC').eq(1))
                    .group_by(col).len().sort('len', descending=True)
                )
                summary = "; ".join(
                    f"{row[0] if row[0] is not None else 'null'}={row[1]}"
                    for row in counts.iter_rows()
                )
                print(f"  NEPC events by {title}: {summary}")
        # Events at or before the anchor cannot be incident; make the count
        # visible here because the landmark filter drops them silently later.
        prevalent = cohort.filter(pl.col('NEPC').eq(1) & pl.col('TT_NEPC').le(0))
        if len(prevalent):
            print(
                f"  NOTE: {len(prevalent)} NEPC diagnoses fall at or before the "
                "anchor (prevalent, not incident); the t_nepc > 0 landmark "
                "filter will exclude them."
            )

    if 'AVPC_NEPC' in cohort.columns:
        n_avpc_nepc = int(cohort['AVPC_NEPC'].sum())
        print(f"AVPC_NEPC (AVPC or NEPC): {n_avpc_nepc}")
        if n_avpc_nepc:
            avpc_nepc_times = cohort.filter(
                pl.col('AVPC_NEPC').eq(1) & pl.col('TT_AVPC_NEPC').is_not_null()
            )
            if len(avpc_nepc_times):
                print(
                    f"Median TT_AVPC_NEPC among events (days): "
                    f"{avpc_nepc_times['TT_AVPC_NEPC'].median():.0f}"
                )
            # Event provenance: "note_date" dates mean earliest documentation
            # rather than onset, and year/month precision was normalized to a
            # period start upstream. Both are reported here so the run log
            # records how much of the signal rests on each.
            for col, title in (
                ('AVPC_NEPC_DATE_SOURCE', 'date source'),
                ('AVPC_NEPC_DATE_PRECISION', 'date precision'),
                ('AVPC_NEPC_LABEL_SOURCE', 'label source'),
            ):
                if col not in cohort.columns:
                    continue
                counts = (
                    cohort.filter(pl.col('AVPC_NEPC').eq(1))
                    .group_by(col).len().sort('len', descending=True)
                )
                summary = "; ".join(
                    f"{row[0] if row[0] is not None else 'null'}={row[1]}"
                    for row in counts.iter_rows()
                )
                print(f"  AVPC_NEPC events by {title}: {summary}")
        # Events at or before the anchor cannot be incident; make the count
        # visible here because the landmark filter drops them silently later.
        prevalent_avpc_nepc = cohort.filter(
            pl.col('AVPC_NEPC').eq(1) & pl.col('TT_AVPC_NEPC').le(0)
        )
        if len(prevalent_avpc_nepc):
            print(
                f"  NOTE: {len(prevalent_avpc_nepc)} AVPC_NEPC events fall at or "
                "before the anchor (prevalent, not incident); the "
                "t_avpc_nepc > 0 landmark filter will exclude them."
            )

    if 'AVPC' in cohort.columns:
        n_avpc = int(cohort['AVPC'].sum())
        print(f"AVPC (Figure 2 primary_label == avpc): {n_avpc}")
        if n_avpc:
            avpc_times = cohort.filter(
                pl.col('AVPC').eq(1) & pl.col('TT_AVPC').is_not_null()
            )
            if len(avpc_times):
                print(
                    f"Median TT_AVPC among events (days): "
                    f"{avpc_times['TT_AVPC'].median():.0f}"
                )
        if 'AVPC_LABEL_SOURCE' in cohort.columns:
            counts = cohort.group_by('AVPC_LABEL_SOURCE').len().sort('len', descending=True)
            summary = "; ".join(
                f"{row[0] if row[0] is not None else 'null'}={row[1]}"
                for row in counts.iter_rows()
            )
            print(f"  AVPC review status (all patients): {summary}")
        # Events at or before the anchor cannot be incident; make the count
        # visible here because the landmark filter drops them silently later.
        prevalent_avpc = cohort.filter(pl.col('AVPC').eq(1) & pl.col('TT_AVPC').le(0))
        if len(prevalent_avpc):
            print(
                f"  NOTE: {len(prevalent_avpc)} AVPC events fall at or before "
                "the anchor (prevalent, not incident); the t_avpc > 0 "
                "landmark filter will exclude them."
            )
    for name in UNION_ENDPOINTS:
        if name in cohort.columns:
            print(f"{name} (transfer endpoint): {int(cohort[name].sum())}")
    # Positives still undated after the stated-dx fallback have a null TT_*
    # and are excluded from that endpoint's analysis (not censored).
    for event_col, date_col in (
        ('NEPC', 'NEPC_DATE'), ('AVPC', 'AVPC_DATE'), ('AVPC_NEPC', 'AVPC_NEPC_DATE'),
        *((name, f'{name}_DATE') for name in UNION_ENDPOINTS),
    ):
        if event_col not in cohort.columns or date_col not in cohort.columns:
            continue
        n_excluded = cohort.filter(
            pl.col(event_col).eq(1) & pl.col(date_col).is_null()
        ).height
        if n_excluded:
            print(
                f"  NOTE: {n_excluded} {event_col} positive(s) have no event date "
                f"(even after the stated-dx fallback); excluded from the "
                f"{event_col} endpoint."
            )
    neg = cohort.filter(pl.col('TT_DEATH') < 0)
    if len(neg):
        print(
            f"WARNING: {len(neg)} patients have negative TT_DEATH "
            f"(follow-up end before anchor); inspect before analysis."
        )


def main():
    parser = argparse.ArgumentParser(
        description="Compile the COMPASS ADT-entry prostate cohort and its "
        "ARPI- and ADT-anchored survival outputs from the raw OncDRS pull.",
    )
    parser.add_argument(
        "--icd-source",
        type=str,
        default=os.path.join(ONCDRS_PATH, 'EHR_DIAGNOSIS.csv'),
        help="ICD source (CSV or Parquet, e.g. raw OncDRS EHR_DIAGNOSIS.csv) "
             "used to define the C61 cohort over the full patient universe.",
    )
    parser.add_argument(
        "--oncdrs-path",
        type=str,
        default=ONCDRS_PATH,
        help="OncDRS raw data pull directory. Only used to build the defaults "
             "for --medications-source and --patient-status-source.",
    )
    parser.add_argument(
        "--subtype-labels",
        type=str,
        default=SUBTYPE_LABELS_PATH,
        help="Per-patient primary-subtype labels "
             "(primary_subtype_labels.parquet from LLM_clinical_annotations "
             "notebooks/primary_subtype.ipynb, merging the tasks/nepc and "
             "tasks/avpc pipelines). Supplies NEPC/NEPC_DATE "
             "(nepc_status == 'nepc') for the 'nepc' endpoint, AVPC/AVPC_DATE "
             "(Figure 2 primary_label == avpc, dated from strict AVPC or explicit A4) for the "
             "'avpc' endpoint, and their union as AVPC_NEPC audit fields. "
             "Patients the pipelines failed on or never scored are censored "
             "(0). A missing file is not fatal: every label endpoint comes "
             "out 0 and only the platinum endpoint is usable.",
    )
    parser.add_argument(
        "--medications-source",
        type=str,
        default=None,
        help="Medications table (CSV or Parquet) supplying the anchor and "
             "platinum drugs. Defaults to <--oncdrs-path>/MEDICATIONS.csv.",
    )
    parser.add_argument(
        "--patient-status-source",
        type=str,
        default=None,
        help="Patient status table (CSV or Parquet) supplying birth date, sex, "
             "and death/last-alive dates. Defaults to "
             "<--oncdrs-path>/PT_INFO_STATUS_REGISTRATION.csv.",
    )
    parser.add_argument(
        "--labs-csv",
        type=str,
        default=os.path.join(ONCDRS_PATH, "OUTPT_LAB_RESULTS_LABS.csv"),
        help="Outpatient labs file (CSV or Parquet) used for the broad "
             "PSA-count flag.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=NEPC_PROJ_PATH,
        help="Directory to write all cohort CSVs.",
    )
    parser.add_argument(
        "--mrn-lists-dir",
        type=str,
        default=os.path.join(NEPC_PROJ_PATH, "mrn_lists"),
        help="Directory for cohort MRN lists and icd_prostate_mrn_flags.csv.",
    )
    parser.add_argument(
        "--survival-arms",
        nargs="+",
        choices=sorted(ANCHOR_MED_SETS),
        default=["arpi", "adt"],
        help="Survival cohorts to build (default: arpi adt). Local-run notebooks "
             "pass 'adt' so no ARPI cohort is generated.",
    )
    args = parser.parse_args()

    # Table defaults are derived from --oncdrs-path so the historical
    # single-release invocation keeps working with no new flags.
    if args.medications_source is None:
        args.medications_source = os.path.join(args.oncdrs_path, "MEDICATIONS.csv")
    if args.patient_status_source is None:
        args.patient_status_source = os.path.join(
            args.oncdrs_path, "PT_INFO_STATUS_REGISTRATION.csv"
        )

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. The single ICD-C61 cohort MRN set (every ICD-C61 patient, including
    #    those with a competing non-prostate primary). The non-prostate-
    #    primary exclusion is still computed, but only feeds the descriptive
    #    HAS_NON_PROSTATE_PRIMARY flag below -- it no longer gates cohort
    #    membership.
    icds = load_and_explode_icd(args.icd_source)
    non_prostate_primary_mrns = compute_non_prostate_primary_mrns(icds)
    prostate_excl_mrns, icd_excluded_mrns = compute_prostate_cohort(
        icds,
        non_prostate_primary_mrns,
    )
    all_cohort_mrns = prostate_excl_mrns | icd_excluded_mrns
    print(
        f"ICD-C61 cohort: {len(all_cohort_mrns)} patients "
        f"({len(icd_excluded_mrns)} with a competing non-prostate primary)."
    )

    # 2. ICD output + in-memory medications scoped to every ICD-C61 patient.
    meds = compile_cohort_tables(
        all_cohort_mrns,
        all_cohort_mrns,
        icds,
        args.medications_source,
        args.out_dir,
    )

    # 3. Apply the same seven entry/exclusion criteria as CAIA-COMPASS.
    #    First ADT anywhere anchors only the post-ADT cancer exclusion; cohort
    #    entry and the ADT analysis anchor require ADT on/after diagnosis.
    meds_for_survival = load_medications_for_survival(meds)
    first_diagnosis_df = compute_first_prostate_diagnosis(icds)
    dated_diagnosis_mrns = set(
        first_diagnosis_df[ID_COL].drop_nulls().to_list()
    )
    status_df = load_patient_status(args.patient_status_source)
    male_mrns = compute_male_mrns(status_df)
    psa_eligible_mrns = compute_psa_eligible_mrns(
        args.labs_csv, all_cohort_mrns
    )
    parpi_mrns = compute_medication_exposure_mrns(meds, PARPI_MEDS)

    selected_arms = set(args.survival_arms)
    anchor_df = (
        compute_treatment_anchor(
            meds_for_survival,
            meds_set=ARPI_ANCHOR_MEDS,
            diagnosis_df=first_diagnosis_df,
        )
        if "arpi" in selected_arms
        else None
    )
    arpi_docetaxel_anchor_df = compute_treatment_anchor(
        meds_for_survival,
        meds_set=ARPI_DOCETAXEL_MEDS,
        diagnosis_df=first_diagnosis_df,
    )
    arpi_docetaxel_post_diagnosis_mrns = set(
        arpi_docetaxel_anchor_df[ID_COL].drop_nulls().to_list()
    )
    adt_anchor_all_df = compute_treatment_anchor(
        meds_for_survival, meds_set=ADT_ANCHOR_MEDS
    )
    adt_anchor_df = compute_treatment_anchor(
        meds_for_survival,
        meds_set=ADT_ANCHOR_MEDS,
        diagnosis_df=first_diagnosis_df,
    )
    platinum_df = compute_first_platinum(meds_for_survival)
    platinum_pre_diagnosis_mrns = compute_platinum_pre_diagnosis_mrns(
        platinum_df, first_diagnosis_df
    )
    post_adt_exclusion_cancer_mrns = compute_post_adt_exclusion_cancer_mrns(
        icds,
        adt_anchor_all_df,
    )
    adt_post_diagnosis_mrns = set(
        adt_anchor_df[ID_COL].drop_nulls().to_list()
    )
    eligible_mrns = compute_eligible_mrns(
        c61_mrns=all_cohort_mrns,
        dated_diagnosis_mrns=dated_diagnosis_mrns,
        male_mrns=male_mrns,
        psa_eligible_mrns=psa_eligible_mrns,
        adt_post_diagnosis_mrns=adt_post_diagnosis_mrns,
        parpi_mrns=parpi_mrns,
        platinum_pre_diagnosis_mrns=platinum_pre_diagnosis_mrns,
        post_adt_exclusion_cancer_mrns=post_adt_exclusion_cancer_mrns,
    )
    eligible_platinum_df = platinum_df.filter(
        pl.col(ID_COL).is_in(sorted(eligible_mrns))
    )
    print(
        "CAIA-COMPASS criteria: "
        f"dated C61 diagnosis={len(all_cohort_mrns & dated_diagnosis_mrns)}; "
        f"male={len(all_cohort_mrns & male_mrns)}; "
        f">=5 PSA={len(all_cohort_mrns & psa_eligible_mrns)}; "
        f"ADT on/after diagnosis={len(all_cohort_mrns & adt_post_diagnosis_mrns)}; "
        f"PARPi exclusions={len(all_cohort_mrns & parpi_mrns)}; "
        f"pre-diagnosis platinum exclusions="
        f"{len(all_cohort_mrns & platinum_pre_diagnosis_mrns)}; "
        f"post-ADT specified-cancer exclusions="
        f"{len(all_cohort_mrns & post_adt_exclusion_cancer_mrns)}; "
        f"eligible={len(eligible_mrns)}.\n"
        f"ARPI anchor drug recipients: "
        f"{len(anchor_df) if anchor_df is not None else 'not requested'}; "
        f"post-diagnosis ADT anchor recipients: {len(adt_anchor_df)}; "
        f"eligible platinum recipients: {len(eligible_platinum_df)} "
        f"(of {len(platinum_df)} across ICD-C61)."
    )

    os.makedirs(args.mrn_lists_dir, exist_ok=True)

    platinum_mrn_list_path = os.path.join(
        args.mrn_lists_dir,
        "platinum_MRN_list.csv",
    )
    eligible_platinum_df.select(ID_COL).unique().sort(ID_COL).write_csv(
        platinum_mrn_list_path
    )
    print(
        f"Saved ADT-cohort platinum MRN list "
        f"({len(eligible_platinum_df)} patients) to "
        f"{platinum_mrn_list_path}"
    )

    platinum_any_path = os.path.join(args.mrn_lists_dir, "platinum_any_MRN_list.csv")
    platinum_df.select([ID_COL, "PLATINUM_DATE"]).sort(ID_COL).write_csv(
        platinum_any_path
    )
    print(
        f"Saved any-platinum MRN list ({len(platinum_df)} ICD-C61 patients) to "
        f"{platinum_any_path}"
    )

    icd_prostate_flags = build_icd_prostate_mrn_flags(
        all_cohort_mrns,
        non_prostate_primary_mrns,
        post_adt_exclusion_cancer_mrns,
        dated_diagnosis_mrns,
        male_mrns,
        parpi_mrns,
        arpi_docetaxel_post_diagnosis_mrns,
        adt_post_diagnosis_mrns,
        platinum_pre_diagnosis_mrns,
        eligible_mrns,
        psa_eligible_mrns,
    )
    icd_prostate_flags_path = os.path.join(
        args.mrn_lists_dir,
        "icd_prostate_mrn_flags.csv",
    )
    icd_prostate_flags.write_csv(icd_prostate_flags_path)
    print(
        f"Saved ICD-C61 MRN flags ({len(icd_prostate_flags)} patients) to "
        f"{icd_prostate_flags_path}"
    )

    # Selected arms inherit the same ADT-entry eligibility universe. The ARPI
    # arm additionally requires its own non-null analysis anchor.
    subtype_df = load_subtype_labels(args.subtype_labels)
    if len(subtype_df):
        print(
            f"Loaded {len(subtype_df)} primary-subtype labels "
            f"({int(subtype_df['NEPC'].sum())} NEPC positive, "
            f"{int(subtype_df['AVPC'].sum())} AVPC positive; "
            + ", ".join(
                f"{int(subtype_df[name].sum())} {name}" for name in UNION_ENDPOINTS
            )
            + ") from "
            f"{args.subtype_labels}"
        )

    if "arpi" in selected_arms:
        survival_cohort = build_survival_cohort(
            eligible_mrns, anchor_df, platinum_df, status_df, subtype_df
        )
        arpi_cohort = survival_cohort.filter(
            pl.col('TREATMENT_ANCHOR_DATE').is_not_null()
        )
        summarize_survival_cohort(arpi_cohort, label="arpi")

        arpi_out_path = os.path.join(
            args.out_dir, "prostate_arpi_survival_cohort_arpi.csv"
        )
        arpi_cohort.write_csv(arpi_out_path)
        print(f"Saved arpi survival cohort to {arpi_out_path}")

        arpi_mrn_list_path = os.path.join(args.mrn_lists_dir, "arpi_mrns.csv")
        arpi_cohort.select(ID_COL).unique().sort(ID_COL).write_csv(arpi_mrn_list_path)
        print(f"Saved arpi MRN list to {arpi_mrn_list_path}")

    if "adt" in selected_arms:
        adt_survival_cohort = build_survival_cohort(
            eligible_mrns, adt_anchor_df, platinum_df, status_df, subtype_df
        )
        adt_cohort = adt_survival_cohort.filter(
            pl.col('TREATMENT_ANCHOR_DATE').is_not_null()
        )
        summarize_survival_cohort(adt_cohort, label="adt")

        adt_out_path = os.path.join(
            args.out_dir, "prostate_adt_survival_cohort_adt.csv"
        )
        adt_cohort.write_csv(adt_out_path)
        print(f"Saved adt survival cohort to {adt_out_path}")

        adt_mrn_list_path = os.path.join(args.mrn_lists_dir, "adt_mrns.csv")
        adt_cohort.select(ID_COL).unique().sort(ID_COL).write_csv(adt_mrn_list_path)
        print(f"Saved adt MRN list to {adt_mrn_list_path}")


if __name__ == "__main__":
    main()
