"""Descriptive IHC/NEPC linkage for notebook 11; does not change its LR outcomes.

Diagnosis labels describe the full annotation record, not status at a landmark.
Only IHC is restricted to the LR window in the landmark tables. Missing reviews
are never reference negatives, and coarse diagnosis dates are not ordered.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from COMPASS.multivariable_models import ihc_lr as il

TIERS = ("t1", "t2", "t3", "t4")
NE_MARKERS = ("Synaptophysin", "Chromogranin", "INSM1", "CD56")
FLAGS = [*(f"nepc_{t}" for t in TIERS), "has_stated_nepc_dx"]
DATES = [*(f"nepc_{t}_date" for t in TIERS), "stated_nepc_dx_date"]
REQUIRED = [il.LOCAL_ID_COL, "nepc_review_status", "nepc_status", *FLAGS,
            *DATES, *(f"{c}_precision" for c in DATES)]
STRATA = ["cohort", "landmark_days", "population"]


def load_labels(source):
    """Read raw primary-subtype labels, preserving nulls and individual tiers.

    Stage-2 union endpoints cannot recover T2/T3 histories or T4. Require the
    current four-tier schema rather than manufacture negative missing columns.
    """
    labels = source.copy() if isinstance(source, pd.DataFrame) else pd.read_parquet(Path(source))
    missing = sorted(set(REQUIRED) - set(labels.columns))
    if missing:
        raise ValueError(f"Subtype labels lack {missing}; rebuild the four-tier NEPC labels "
                         "and primary_subtype_labels.parquet in LLM_clinical_annotations.")
    labels = labels[REQUIRED].copy()
    # Match upstream exact-integer handling; do not round-trip MRNs through floats.
    ids = labels[il.LOCAL_ID_COL].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    labels[il.LOCAL_ID_COL] = ids.astype("Int64")
    if labels[il.LOCAL_ID_COL].isna().any() or labels[il.LOCAL_ID_COL].duplicated().any():
        raise ValueError("Subtype labels require one nonmissing DFCI_MRN per patient.")
    for col in FLAGS:
        missing = labels[col].isna()
        labels[col] = il._as_bool(labels[col], col).astype("boolean").mask(missing)
    for col in DATES:
        labels[col] = il._dates(labels[col], col)
    labels["label_present"] = True
    return labels.rename(columns={il.LOCAL_ID_COL: il.ID_COL})


def enrich_specimens(specimens, raw):
    """Add testing status without changing original CSV positivity definitions.

    The existing phenotype string labels equivocal-only testing as negative;
    use marker calls instead. A discordant call in the legacy CSV is explicitly
    unresolved here if its original NE_any_pos flag was false.
    """
    cols = [il.SPECIMEN_ID_COL, "NE_stained", "ARaxis_any_pos", *NE_MARKERS]
    missing = sorted(set(cols[:3]) - set(raw.columns))
    if missing:
        raise ValueError(f"Specimen IHC table lacks overlap columns {missing}")
    # Extraction only writes marker columns observed anywhere in that batch.
    extra = raw.reindex(columns=cols).copy()
    extra[il.SPECIMEN_ID_COL] = extra[il.SPECIMEN_ID_COL].astype(str)
    out = specimens.merge(extra, on=il.SPECIMEN_ID_COL, validate="one_to_one", how="left")
    for col in ("NE_stained", "ARaxis_any_pos"):
        out[col] = il._as_bool(out[col], col) & out["path_matched"]
    calls = out[list(NE_MARKERS)].astype("string").apply(lambda c: c.str.strip().str.lower())
    called = calls.notna() & calls.ne("").fillna(False)
    only_negative = (calls.eq("negative").fillna(False) | ~called).all(axis=1) & called.any(axis=1)
    out["ne_tested"] = out["NE_stained"] & out["ihc_any"]
    out["ne_negative"] = out["ne_tested"] & ~out["ne_pos"] & only_negative
    out["ne_unresolved"] = out["ne_tested"] & ~out["ne_pos"] & ~out["ne_negative"]
    out["ne_ar_positive"] = out["ne_pos"] & out["ARaxis_any_pos"]
    out["ne_ar_unresolved"] = out["ne_pos"] & ~out["nepc_like"] & ~out["ne_ar_positive"]
    return out


def _diagnosis_columns(out):
    complete = out["nepc_review_status"].eq("ok").fillna(False)
    out["label_present"] = out["label_present"].eq(True)
    out["dx_status"] = np.select(
        [out["has_stated_nepc_dx"].eq(True).fillna(False).to_numpy(dtype=bool),
         (complete & out["has_stated_nepc_dx"].eq(False)).fillna(False).to_numpy(dtype=bool)],
        ["explicit_dx", "no_explicit_dx"], default="unknown")
    out["tier_group"] = "unknown_or_incomplete"
    out.loc[complete, "tier_group"] = "unclassified"
    # Highest observed tier; keep review status and all individual flags for audit.
    for tier in reversed(TIERS):
        positive = out[f"nepc_{tier}"].eq(True).fillna(False)
        if tier == "t4":
            positive &= complete
        out.loc[positive, "tier_group"] = tier
    out["no_definitive_or_explicit_dx"] = (
        complete & out["nepc_t1"].eq(False) & out["has_stated_nepc_dx"].eq(False)
    ).fillna(False)
    out["definitive_or_explicit_dx"] = (
        out["nepc_t1"].eq(True) | out["has_stated_nepc_dx"].eq(True)
    ).fillna(False)
    return out


def _timing(out, ihc_date, flag, dx_date, prefix, near_days):
    positive = out[flag].eq(True).fillna(False)
    dated = out[ihc_date].notna() & out[dx_date].notna()
    exact = out[f"{dx_date}_precision"].eq("day").fillna(False)
    valid = positive & dated & exact
    delta = (out[ihc_date] - out[dx_date]).dt.days.where(valid)
    status = pd.Series("diagnosis_unresolved", index=out.index)
    status.loc[out["nepc_review_status"].eq("ok") & out[flag].eq(False).fillna(False)] = "no_documented_diagnosis"
    status.loc[positive] = "diagnosis_date_missing_or_coarse"
    status.loc[valid & delta.lt(-near_days)] = "IHC_before_dx"
    status.loc[valid & delta.abs().le(near_days)] = "IHC_around_dx"
    status.loc[valid & delta.gt(near_days)] = "IHC_after_dx"
    status.loc[out[ihc_date].isna()] = "no_dated_IHC"
    out[f"{prefix}_days_ihc_minus_dx"] = delta
    out[f"{prefix}_timing"] = status


def _patient_frame(base, specimens, labels, near_days):
    out = base.merge(labels, on=il.ID_COL, how="left", validate="many_to_one")
    grouped = specimens.groupby(il.LOCAL_ID_COL)
    out["n_specimens_in_scope"] = out[il.ID_COL].map(grouped.size()).fillna(0).astype(int)
    flags = ("path_matched", "ihc_any", "ne_tested", "ne_pos", "nepc_like", "ne_negative",
             "ne_unresolved", "ne_ar_positive", "ne_ar_unresolved")
    for flag in flags:
        out[flag] = out[il.ID_COL].map(grouped[flag].any()).eq(True).fillna(False).astype(bool)
    for flag in ("ihc_any", "ne_pos", "nepc_like"):
        first = specimens.loc[specimens[flag]].groupby(il.LOCAL_ID_COL)["specimen_date"].min()
        out[f"first_{flag}_date"] = pd.to_datetime(out[il.ID_COL].map(first))
    out["ihc_state"] = np.select(
        [out["ne_pos"], out["ne_unresolved"], out["ne_negative"], out["ihc_any"]],
        ["NE_positive", "NE_tested_unresolved", "NE_tested_negative", "IHC_without_NE_testing"],
        default="no_observed_IHC")
    out = _diagnosis_columns(out)
    for flag, date, name in (("nepc_t1", "nepc_t1_date", "t1"),
                             ("has_stated_nepc_dx", "stated_nepc_dx_date", "explicit_dx")):
        for ihc in ("ihc_any", "ne_pos", "nepc_like"):
            _timing(out, f"first_{ihc}_date", flag, date, f"{ihc}_vs_{name}", near_days)
    return out


def build_linkage(frame, specimens, labels, anchors, members, *, max_days=il.MAX_FOLLOWUP_DAYS,
                  near_days=30):
    """Return overall OncoPanel and exact LR-population patient linkage tables.

    Overall includes every patient in the specimen table, including unmatched
    reports and undated IHC. LR tables match nonmissing-score populations, with
    future specimens dated in (ADT + landmark, ADT + max_days]. Diagnosis
    labels remain full-record in both tables. No future tier is a predictor.
    """
    if near_days < 0:
        raise ValueError("near_days must be nonnegative")
    if frame.duplicated([il.ID_COL, "landmark_days"]).any():
        raise ValueError("Duplicate patient x landmark rows")
    base = pd.DataFrame({il.ID_COL: specimens[il.LOCAL_ID_COL].drop_duplicates().to_numpy()})
    overall = _patient_frame(base, specimens, labels, near_days)
    overall["cohort"] = "all_oncopanel"
    overall["landmark_days"] = -1  # explicit sentinel: no landmark restriction
    overall["population"] = "all_oncopanel"
    il.validate_anchor_coverage(frame, anchors)
    dated = il.add_days_from_adt(specimens, anchors)
    rows = []
    for cohort, ids in members.items():
        for lm in sorted(frame["landmark_days"].unique()):
            base = frame.loc[frame["landmark_days"].eq(lm) & frame[il.RISK_COL].notna()].copy()
            if ids is not None:
                base = base[base[il.ID_COL].isin(ids)]
            future = dated[dated["days_from_adt"].gt(lm) & dated["days_from_adt"].le(max_days)]
            for population in ("ihc_any", "ne_pos", "nepc_like"):
                pop = il.outcome_population(base, population)
                linked = _patient_frame(pop, future, labels, near_days)
                linked["cohort"] = cohort
                linked["population"] = population
                # Ensure the linkage counts reproduce the existing LR labels.
                for flag, col in (("ihc_any", "ihc_future"), ("ne_pos", "ne_pos_future"),
                                  ("nepc_like", "nepc_like_future")):
                    if not linked[flag].eq(linked[col].astype(bool)).all():
                        raise ValueError(f"Overlap {flag} disagrees with LR frame at landmark {lm}")
                rows.append(linked)
    return overall, pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize(linked):
    """Counts/percentages, clinical contrasts, score distributions, and timing.

    Overlap rows partition each population. Clinical contrasts overlap and
    should not be summed. Negative diagnosis assertions require complete review.
    """
    keys = [*STRATA, "ihc_state", "tier_group", "dx_status"]
    overlap = linked.groupby(keys, dropna=False).size().rename("n").reset_index()
    overlap["population_n"] = overlap.groupby(STRATA)["n"].transform("sum")
    overlap["pct_population"] = 100 * overlap["n"] / overlap["population_n"]
    row_keys, col_keys = [*STRATA, "ihc_state"], [*STRATA, "tier_group", "dx_status"]
    overlap["pct_within_ihc_state"] = 100 * overlap["n"] / overlap.groupby(row_keys)["n"].transform("sum")
    overlap["pct_within_tier_dx"] = 100 * overlap["n"] / overlap.groupby(col_keys)["n"].transform("sum")
    groups, timing = [], []
    for tags, pop in linked.groupby(STRATA):
        tags = dict(zip(STRATA, tags))
        no_dx = pop["no_definitive_or_explicit_dx"]
        ne_features = pop["nepc_t2"].eq(True) | pop["nepc_t3"].eq(True)
        no_tiers = pop[["nepc_t1", "nepc_t2", "nepc_t3"]].eq(False).fillna(False).all(axis=1)
        masks = {
            "all_patients": pd.Series(True, index=pop.index),
            "any_IHC": pop["ihc_any"],
            "NE_tested": pop["ne_tested"],
            "NE_positive": pop["ne_pos"],
            "NEPC_like_IHC": pop["nepc_like"],
            "NE_positive_AR_axis_positive": pop["ne_ar_positive"],
            "NE_positive_AR_axis_unresolved": pop["ne_ar_unresolved"],
            "IHC_and_definitive_or_explicit_dx": pop["ihc_any"] & pop["definitive_or_explicit_dx"],
            "IHC_without_definitive_or_explicit_dx": pop["ihc_any"] & no_dx,
            "IHC_with_T2_T3_without_dx": pop["ihc_any"] & ne_features & no_dx,
            "NE_positive_with_T2_T3_without_dx": pop["ne_pos"] & ne_features & no_dx,
            "NE_positive_without_T1_T3_or_dx": pop["ne_pos"] & no_tiers & no_dx,
            "IHC_without_documented_NE_evidence_or_dx": pop["ihc_any"] & ~pop["ne_pos"] & no_dx & pop["nepc_status"].eq("non_nepc"),
            "dx_without_observed_NE_positive_IHC": pop["definitive_or_explicit_dx"] & ~pop["ne_pos"],
            "NE_positive_with_T4_discordance": pop["ne_pos"] & pop["tier_group"].eq("t4"),
            "missing_labels": ~pop["label_present"],
            "incomplete_review": ~pop["nepc_review_status"].eq("ok").fillna(False),
        }
        for name, mask in masks.items():
            sub = pop[mask.fillna(False)]
            score = sub[il.RISK_COL].dropna() if il.RISK_COL in sub else pd.Series(dtype=float)
            groups.append({**tags, "group": name, "n": len(sub), "population_n": len(pop),
                           "pct_population": 100 * len(sub) / len(pop), "n_scored": len(score),
                           "score_q25": score.quantile(.25), "score_median": score.median(),
                           "score_q75": score.quantile(.75)})
        for col in (c for c in pop if c.endswith("_timing")):
            for category, n in pop[col].value_counts().items():
                timing.append({**tags, "comparison": col, "timing": category, "n": n,
                               "population_n": len(pop)})
    return overlap, pd.DataFrame(groups), pd.DataFrame(timing)
