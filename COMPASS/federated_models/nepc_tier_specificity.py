"""Retrospective NEPC tier-restricted validation of the frozen no-DFCI score.

Higher tiers are excluded over the entire recorded history, not just at the
landmark. This conditions on future ascertainment and is a sensitivity analysis.
The cumulative tier dates isolate the requested events after these exclusions.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from COMPASS.multivariable_models import ihc_survival as survival

CONTRASTS = {
    "t2_t3_no_t1": ("NEPC_T1", "Tiers 2+3 vs non-NEPC; exclude tier 1"),
    "t3_no_t1_t2": ("NEPC_T1_T2", "Tier 3 vs non-NEPC; exclude tiers 1/2"),
}
FLAGS = ["NEPC", "NEPC_T1", "NEPC_T1_T2", "NEPC_T1_T2_T3"]
LABEL_COLUMNS = ["DFCI_MRN", *FLAGS, "NEPC_T1_T2_T3_DATE"]
SCORE_ENDPOINT = "nepc_t1_t2_t3"


def patient_labels(local):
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
    return d


def build_audit(scores, local, followup, landmarks=(0, 180), max_days=3650):
    """Re-use raw frozen union-endpoint scores; rebuild target-specific follow-up.

    Non-NEPC means broad NEPC=0 AND pathology-tier union=0. Untiered broad
    NEPC and missing labels are excluded, never assigned to the controls.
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
    d = d.merge(patient_labels(local), on="person_id", how="left", validate="many_to_one")
    d = d.merge(followup, on="person_id", how="left", validate="many_to_one")
    d["landmark_date"] = d.anchor_date + pd.to_timedelta(d.landmark_days, unit="D")
    d["admin_end_date"] = d.anchor_date + pd.Timedelta(days=max_days)
    d["censor_date"] = d[["last_contact_date", "death_date", "admin_end_date"]].min(axis=1)
    d["censor_reason"] = "last_contact"
    d.loc[d.censor_date.eq(d.admin_end_date), "censor_reason"] = "administrative"
    d.loc[d.censor_date.eq(d.death_date), "censor_reason"] = "death"
    d["target_date"] = d.NEPC_T1_T2_T3_DATE.where(d.NEPC_T1_T2_T3.eq(1))
    rows = []
    for outcome, (higher, _) in CONTRASTS.items():
        a = d.copy()
        a["outcome"] = outcome
        a["case_history"] = a.NEPC_T1_T2_T3.eq(1) & a[higher].eq(0)
        a["non_nepc_control"] = a.NEPC.eq(0) & a.NEPC_T1_T2_T3.eq(0)
        a["exclusion_reason"] = np.select([
            a[FLAGS].isna().any(axis=1), a[higher].eq(1),
            ~(a.case_history | a.non_nepc_control), ~np.isfinite(a.risk_score),
            a.anchor_date.isna() | a.last_contact_date.isna(),
            a.censor_date.le(a.landmark_date), a.case_history & a.target_date.isna(),
            a.case_history & a.target_date.le(a.landmark_date),
        ], ["missing_labels", "higher_tier", "untiered_nepc", "missing_score", "missing_followup",
            "no_followup_after_landmark", "undated_event", "prior_event"], default="")
        a["eligible"] = a.exclusion_reason.eq("")
        a["event_after_censor"] = a.case_history & a.target_date.gt(a.censor_date)
        a["event"] = (a.eligible & a.case_history & a.target_date.le(a.censor_date)).astype(int)
        a["stop_date"] = a.censor_date.where(a.event.eq(0), a.target_date)
        a["duration_days"] = ((a.stop_date - a.landmark_date).dt.total_seconds()/86400).where(a.eligible)
        rows.append(a)
    return pd.concat(rows, ignore_index=True)


def run(scores, local, followup, *, landmarks=(0, 180), n_bootstrap=200, seed=0):
    audit = build_audit(scores, local, followup, landmarks)
    summary, auc, counts = survival.run_survival(
        audit, {"all": None}, horizons_days=survival.HORIZONS_DAYS,
        min_events=1, n_bootstrap=n_bootstrap, seed=seed, alpha=.05)
    summary = summary.drop(columns=["raw_c", "raw_c_lo", "raw_c_hi", "c_bootstrap_valid"])
    # The shared survival engine also supports specimen-IHC exclusions; those
    # are not part of these diagnosis-tier populations.
    counts = counts.drop(columns=["excluded_nepc_before_ar_low"], errors="ignore")
    for reason in ("missing_labels", "higher_tier", "untiered_nepc"):
        extra = audit.assign(excluded=audit.exclusion_reason.eq(reason)).groupby(
            ["landmark_days", "outcome"]).excluded.sum()
        counts[f"excluded_{reason}"] = [int(extra.loc[(r.landmark_days, r.outcome)]) for r in counts.itertuples()]
    for name, mask in (("n_case_history", audit.eligible & audit.case_history),
                       ("n_non_nepc_controls", audit.eligible & audit.non_nepc_control)):
        extra = audit.assign(value=mask).groupby(["landmark_days", "outcome"]).value.sum()
        counts[name] = [int(extra.loc[(r.landmark_days, r.outcome)]) for r in counts.itertuples()]
    return {"summary": summary, "auc": auc, "counts": counts, "patient_audit": audit}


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
        "schema_version": 1, "status": "complete", "model_family": "xgboost_cox", "config": "both",
        "score_endpoint": SCORE_ENDPOINT, "landmarks": sorted(result["summary"].landmark_days.unique().tolist()),
        "contrasts": {key: label for key, (_, label) in CONTRASTS.items()},
        "exclusion_window": "entire recorded history; retrospective sensitivity",
        "controls": "NEPC=0 and NEPC_T1_T2_T3=0; missing/untiered NEPC excluded",
        "event_date": "NEPC_T1_T2_T3_DATE after excluding higher tiers",
        "population": "union-NEPC endpoint scored patients at risk at each ADT landmark",
        "censoring": "min(last contact, death, ADT +3650 days); event wins same-day ties",
        "horizons_days": list(survival.HORIZONS_DAYS), "n_bootstrap": int(n_bootstrap), "seed": int(seed),
        "cox": "full eligible population; score only, HR per SD; nominal Wald p<0.05",
        "analysis_code": [{"name": Path(p).name, "sha256": checksum(p, "sha256")}
                          for p in (__file__, survival.__file__)],
        "sources": [{"name": Path(p).name, "sha256": checksum(p, "sha256")} for p in sources],
        "files": [{"name": f"{name}.csv", "md5": checksum(directory/f"{name}.csv", "md5")}
                  for name in ("summary", "auc", "counts")],
    }
    temporary = directory / "figure_manifest.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2))
    temporary.replace(directory / "figure_manifest.json")
