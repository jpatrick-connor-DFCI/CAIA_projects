"""Retrospective NEPC tier-restricted validation of the frozen no-DFCI score.

Unwanted tiers are excluded over the entire recorded history, not just at the
landmark. This conditions on future ascertainment and is a sensitivity analysis.
The cumulative tier dates isolate the requested events after these exclusions.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from COMPASS.multivariable_models import ihc_survival as survival
from survival_common import federated_endpoint_transfer as fet

CONTRASTS = {
    "t1_t2_t3": ((1, 2, 3), "Tiers 1–3 vs non-NEPC"),
    "t2_t3_no_t1": ((2, 3), "Tiers 2+3 vs non-NEPC; exclude tier 1"),
    "t1_only": ((1,), "Tier 1 only vs non-NEPC; exclude tiers 2/3"),
    "t2_only": ((2,), "Tier 2 only vs non-NEPC; exclude tiers 1/3"),
    "t3_no_t1_t2": ((3,), "Tier 3 only vs non-NEPC; exclude tiers 1/2"),
    # The retired mirror S6a of Supplementary Figure S8 (S6 before 2026-12-16): drop the least specific tier instead of the most specific.
    "t1_t2_no_t3": ((1, 2), "Tiers 1+2 vs non-NEPC; exclude tier 3"),
}
TIER_FLAGS = ["nepc_t1", "nepc_t2", "nepc_t3"]
DEFAULT_TIER_LABELS = Path("/data/gusev/USERS/jpconnor/data/LLM_annotations/LLM_primary_subtype/primary_subtype_labels.parquet")
FLAGS = ["NEPC", "NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3"]
LABEL_COLUMNS = ["DFCI_MRN", *FLAGS, "NEPC_T1_T2_T3_DATE"]
SCORE_ENDPOINT = "nepc_t1_t2_t3"


def read_tier_labels(source):
    """Read original flags: cumulative unions cannot identify overlapping tiers."""
    columns = ["DFCI_MRN", *TIER_FLAGS]
    if isinstance(source, pd.DataFrame):
        d = source.copy()
    elif str(source).endswith((".parquet", ".pq")):
        d = pd.read_parquet(source, columns=columns)
    else:
        d = pd.read_csv(source, usecols=columns)
    if set(columns)-set(d):
        raise ValueError("Individual tier flags are required; use primary_subtype_labels.parquet, not cumulative unions")
    d = d[columns].copy()
    d["DFCI_MRN"] = pd.to_numeric(d.DFCI_MRN, errors="raise").astype(int)
    if d.DFCI_MRN.duplicated().any():
        raise ValueError("Duplicate primary-subtype patient labels")
    for col in TIER_FLAGS:
        d[col] = pd.to_numeric(d[col], errors="raise").astype(float)
        if not d[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Nonbinary individual tier flag: {col}")
    return d.rename(columns={"DFCI_MRN": "person_id"})


def patient_labels(local, tier_labels=None):
    missing = set(LABEL_COLUMNS) - set(local)
    if missing:
        raise ValueError(f"Tier validation requires Stage-2 columns: {sorted(missing)}")
    d = local[LABEL_COLUMNS].copy()
    d["DFCI_MRN"] = pd.to_numeric(d.DFCI_MRN, errors="raise").astype(int)
    for col in FLAGS:
        d[col] = pd.to_numeric(d[col], errors="raise")
        if not d[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Nonbinary tier indicator: {col}")
    raw_date = d.NEPC_T1_T2_T3_DATE
    d["NEPC_T1_T2_T3_DATE"] = pd.to_datetime(raw_date, format="mixed", errors="coerce")
    if (raw_date.notna() & d.NEPC_T1_T2_T3_DATE.isna()).any():
        raise ValueError("Unparseable NEPC tier event date")
    if d.groupby("DFCI_MRN").nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting patient-level NEPC labels/dates")
    d = d.drop_duplicates("DFCI_MRN").rename(columns={"DFCI_MRN": "person_id"})
    if ((d.NEPC_T1 > d.NEPC_T1_T2) | (d.NEPC_T1_T2 > d.NEPC_T1_T2_T3)).any():
        raise ValueError("NEPC tier unions are not nested")
    if tier_labels is None:
        if not set(TIER_FLAGS).issubset(local):
            raise ValueError("Individual tier flags are required; supply primary-subtype tier_labels")
        tier_labels = local[["DFCI_MRN", *TIER_FLAGS]].drop_duplicates()
    d = d.merge(read_tier_labels(tier_labels), on="person_id", how="left", validate="one_to_one")
    known = d[TIER_FLAGS+FLAGS].notna().all(axis=1)
    for col, flags in (("NEPC_T1", TIER_FLAGS[:1]), ("NEPC_T1_T2", TIER_FLAGS[:2]),
                       ("NEPC_T1_T2_T3", TIER_FLAGS)):
        if (d.loc[known, col] != d.loc[known, flags].eq(1).any(axis=1).astype(int)).any():
            raise ValueError("Individual tier labels disagree with Stage-2 unions; use matching label exports or rebuild Stage 1/2")
    return d


def build_audit(scores, local, followup, landmarks=(0, 180), max_days=3650, tier_labels=None):
    """Re-use raw frozen union-endpoint scores; rebuild target-specific follow-up.

    Non-NEPC means broad NEPC=0 AND pathology-tier union=0. Untiered broad
    NEPC and missing labels are excluded, never assigned to the controls.

    Follow-up uses the Figure 5b transfer rules (federated_scoring
    derive_analysis_columns/make_outcome): an event is timed at its date, a
    non-event is censored at LAST_CONTACT_DATE (the OncDRS last-alive date, so
    death and loss to follow-up are one censoring event), anything at or
    before the landmark leaves the risk set, and follow-up is censored
    ``max_days`` after the landmark. With the tiers 1-3 contrast the only
    difference from Figure 5b is therefore the control definition.
    """
    required = {"person_id", "landmark_days", "risk_score", "endpoint", "model_family", "config"}
    if required - set(scores):
        raise ValueError(f"Missing transfer score columns: {sorted(required-set(scores))}")
    d = scores.loc[scores.endpoint.eq(SCORE_ENDPOINT) & scores.model_family.eq("xgboost_cox") &
                   scores.config.eq("both") & scores.landmark_days.isin(landmarks)].copy()
    if "evaluation_horizon_days" in d:
        d = d[d.evaluation_horizon_days.isna()]
    if d.empty or set(d.landmark_days) != set(landmarks):
        raise ValueError("Missing frozen XGBoost union-NEPC scores; rerun notebook 04 for all requested landmarks")
    d = d[["person_id", "landmark_days", "risk_score"]]
    d["person_id"] = pd.to_numeric(d.person_id, errors="raise").astype(int)
    d["risk_score"] = pd.to_numeric(d.risk_score, errors="raise")
    if d.duplicated(["person_id", "landmark_days"]).any() or followup.person_id.duplicated().any():
        raise ValueError("Duplicate score/follow-up identities")
    d = d.merge(patient_labels(local, tier_labels), on="person_id", how="left", validate="many_to_one")
    d = d.merge(followup, on="person_id", how="left", validate="many_to_one")
    d["landmark_date"] = d.anchor_date + pd.to_timedelta(d.landmark_days, unit="D")
    d["admin_end_date"] = d.landmark_date + pd.Timedelta(days=max_days)
    d["target_date"] = d.NEPC_T1_T2_T3_DATE.where(d.NEPC_T1_T2_T3.eq(1))
    rows = []
    for outcome, (included, _) in CONTRASTS.items():
        a = d.copy()
        a["outcome"] = outcome
        selected = [f"nepc_t{x}" for x in included]
        excluded = [c for c in TIER_FLAGS if c not in selected]
        other_tier = a[excluded].eq(1).any(axis=1)
        a["case_history"] = a[selected].eq(1).any(axis=1) & ~other_tier
        a["non_nepc_control"] = a.NEPC.eq(0) & a.NEPC_T1_T2_T3.eq(0)
        # A case's time is its event date, a control's its last contact.
        a["end_date"] = a.target_date.where(a.case_history, a.last_contact_date)
        a["exclusion_reason"] = np.select([
            a[FLAGS+TIER_FLAGS].isna().any(axis=1), other_tier,
            ~(a.case_history | a.non_nepc_control), ~np.isfinite(a.risk_score),
            a.anchor_date.isna() | (a.non_nepc_control & a.last_contact_date.isna()),
            a.case_history & a.target_date.isna(),
            a.case_history & a.target_date.le(a.landmark_date),
            a.end_date.le(a.landmark_date),
        ], ["missing_labels", "other_tier", "untiered_nepc", "missing_score", "missing_followup",
            "undated_event", "prior_event", "no_followup_after_landmark"], default="")
        a["eligible"] = a.exclusion_reason.eq("")
        a["admin_censored"] = a.eligible & a.end_date.gt(a.admin_end_date)
        # Only the follow-up cap can censor a case before its event date.
        a["event_after_censor"] = a.case_history & a.admin_censored
        a["event"] = (a.eligible & a.case_history & ~a.admin_censored).astype(int)
        a["stop_date"] = a.end_date.where(~a.admin_censored, a.admin_end_date)
        a["censor_reason"] = np.select([a.event.eq(1), a.admin_censored], ["", "administrative"],
                                       default="last_contact")
        a["duration_days"] = ((a.stop_date - a.landmark_date).dt.total_seconds()/86400).where(a.eligible)
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def run(scores, local, followup, *, landmarks=(0, 180), n_bootstrap=200, seed=0, tier_labels=None):
    if n_bootstrap < 0:
        raise ValueError("Bootstrap count must be nonnegative")
    audit = build_audit(scores, local, followup, landmarks, tier_labels=tier_labels)
    # Reuse Cox/count calculations; discrimination is evaluated separately on
    # the manuscript's week grid, not by averaging four fixed-horizon AUCs.
    summary, _, counts = survival.run_survival(
        audit, {"all": None}, horizons_days=survival.HORIZONS_DAYS,
        min_events=1, n_bootstrap=0, seed=seed, alpha=.05)
    summary = summary.drop(columns=["raw_c", "raw_c_lo", "raw_c_hi", "c_bootstrap_valid"])
    # The shared survival engine also supports specimen-IHC exclusions; those
    # are not part of these diagnosis-tier populations.
    counts = counts.drop(columns=["excluded_ne_pos_ar_neg_before_ar_marker_neg"], errors="ignore")
    for reason in ("missing_labels", "other_tier", "untiered_nepc"):
        extra = audit.assign(excluded=audit.exclusion_reason.eq(reason)).groupby(
            ["landmark_days", "outcome"]).excluded.sum()
        counts[f"excluded_{reason}"] = [int(extra.loc[(r.landmark_days, r.outcome)]) for r in counts.itertuples()]
    for name, mask in (("n_case_history", audit.eligible & audit.case_history),
                       ("n_non_nepc_controls", audit.eligible & audit.non_nepc_control)):
        extra = audit.assign(value=mask).groupby(["landmark_days", "outcome"]).value.sum()
        counts[name] = [int(extra.loc[(r.landmark_days, r.outcome)]) for r in counts.itertuples()]
    auc = []
    for (lm, outcome), candidate in audit.groupby(["landmark_days", "outcome"], sort=False):
        pop = candidate[candidate.eligible]
        auc.append(dict(cohort="all", landmark_days=lm, outcome=outcome,
                        **survival.mean_auc_row(pop["duration_days"], pop["event"], pop["risk_score"],
                                                n_bootstrap=n_bootstrap, seed=seed)))
    return {"summary": summary, "auc": pd.DataFrame(auc), "counts": counts, "patient_audit": audit}


def export(result, directory, *, n_bootstrap, seed, sources=()):
    """Publish aggregate checksums last; keep the audit under the protected data root."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "auc", "counts"):
        result[name].to_csv(directory / f"{name}.csv", index=False)
    result["patient_audit"].to_parquet(directory / "patient_audit.parquet", index=False)
    def checksum(path, algorithm):
        digest = hashlib.new(algorithm)
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        return digest.hexdigest()
    metadata = {
        "schema_version": 2, "status": "complete", "model_family": "xgboost_cox", "config": "both",
        "score_endpoint": SCORE_ENDPOINT, "landmarks": sorted(result["summary"].landmark_days.unique().tolist()),
        "contrasts": {key: label for key, (_, label) in CONTRASTS.items()},
        "exclusion_window": "entire recorded history; retrospective sensitivity",
        "controls": "NEPC=0 and NEPC_T1_T2_T3=0; missing/untiered NEPC excluded",
        "event_date": "NEPC_T1_T2_T3_DATE after excluding all unwanted tiers",
        "tier_membership": "original individual flags; mixed-tier patients excluded from each single-tier comparison",
        "population": "union-NEPC endpoint scored patients at risk at each ADT landmark",
        "censoring": "Figure 5b transfer rules: events at their date; non-events at last contact (OncDRS last-alive date: death and loss to follow-up censor alike); event or censoring at/before the landmark excluded; censored at landmark +3650 days",
        "auc_method": "KM-weighted IPCW mean AUC(t), manuscript federated week grid (event-time quartiles, at most 25 points); cohort-specific windows",
        "auc_bootstrap": "fixed full-sample grid; censoring/support gates re-estimated per patient resample; >=10 valid draws for CI",
        "n_bootstrap": int(n_bootstrap), "seed": int(seed),
        "cox": "full eligible population; score only, HR per SD; nominal Wald p<0.05",
        "analysis_code": [{"name": Path(p).name, "sha256": checksum(p, "sha256")}
                          for p in (__file__, survival.__file__, fet.__file__)],
        "sources": [{"name": Path(p).name, "sha256": checksum(p, "sha256")} for p in sources],
        "files": [{"name": f"{name}.csv", "md5": checksum(directory/f"{name}.csv", "md5")}
                  for name in ("summary", "auc", "counts")],
    }
    temporary = directory / "figure_manifest.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2))
    temporary.replace(directory / "figure_manifest.json")
