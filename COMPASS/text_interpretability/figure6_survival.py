"""Time to the same four documented IHC/lineage outcomes used by candidate Figure 6.

The starting population is all scored patients, never a tested-only subset.
Unlike the original OncoPanel survival analysis, prior positives remain eligible:
the event is the first post-landmark finding, not the first-ever finding.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .figure6 import PREDICTION_OUTCOMES, bh, date_only

FOLLOWUP_COLUMNS = ["DFCI_MRN", "TREATMENT_ANCHOR_DATE", "LAST_CONTACT_DATE", "DEATH"]
OPTIONAL_COLUMNS = ["DEATH_DATE", "death_date", "t_death"]
EXCLUSIONS = ("missing_score", "missing_anchor", "missing_followup", "no_followup_after_landmark", "undated_event")


def load_followup(source, ids=None):
    """Patient follow-up, using the original IHC survival module's death hierarchy.

    Actual death date wins, then ADT + t_death, then last contact for recorded
    deaths. Stage-2 t_death may itself be a last-contact fallback. No pathology
    date substitutes for follow-up. Explicit malformed/conflicting data fail.
    """
    columns = FOLLOWUP_COLUMNS + OPTIONAL_COLUMNS
    if isinstance(source, pd.DataFrame):
        frame = source[[c for c in columns if c in source]].copy()
    elif Path(source).suffix in (".parquet", ".pq"):
        import pyarrow.parquet as pq
        names = pq.ParquetFile(source).schema.names
        frame = pd.read_parquet(source, columns=[c for c in columns if c in names])
    else:
        frame = pd.read_csv(source, usecols=lambda c: c in columns)
    missing = set(FOLLOWUP_COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Follow-up missing columns: {sorted(missing)}")
    frame["DFCI_MRN"] = pd.to_numeric(frame.DFCI_MRN, errors="raise").astype("int64")
    if ids is not None:
        frame = frame[frame.DFCI_MRN.isin(ids)].copy()
    for c in ("TREATMENT_ANCHOR_DATE", "LAST_CONTACT_DATE", "DEATH_DATE", "death_date"):
        if c in frame:
            raw = frame[c]
            parsed = date_only(raw)
            if (raw.notna() & raw.astype(str).str.strip().ne("") & parsed.isna()).any():
                raise ValueError(f"Unparseable follow-up date: {c}")
            frame[c] = parsed
    death_map = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}
    frame["DEATH"] = frame.DEATH.astype(str).str.strip().str.lower().map(death_map)
    if frame.DEATH.isna().any():
        raise ValueError("Missing or invalid DEATH indicator")
    if "t_death" in frame:
        frame["t_death"] = pd.to_numeric(frame.t_death, errors="raise")
        if np.isinf(frame.t_death).any():
            raise ValueError("Nonfinite t_death")
    if frame.groupby("DFCI_MRN").nunique().gt(1).any().any():
        raise ValueError("Conflicting patient-level follow-up values")
    out = frame.groupby("DFCI_MRN").first().reset_index().rename(columns={
        "TREATMENT_ANCHOR_DATE": "anchor_date", "LAST_CONTACT_DATE": "last_contact_date", "DEATH": "death_recorded"})
    death = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    source_name = pd.Series("none", index=out.index)
    candidates = [(c, out[c]) for c in ("DEATH_DATE", "death_date") if c in out]
    if "t_death" in out:
        candidates.append(("t_death", out.anchor_date + pd.to_timedelta(out.t_death, unit="D")))
    candidates.append(("last_contact_fallback", out.last_contact_date))
    for name, values in candidates:
        use = out.death_recorded & death.isna() & values.notna()
        death.loc[use], source_name.loc[use] = values.loc[use], name
    out["death_date"], out["death_date_source"] = death, source_name
    return out[["DFCI_MRN", "anchor_date", "last_contact_date", "death_recorded", "death_date", "death_date_source"]]


def build_survival_frame(patients, followup, *, max_days=3650):
    """Patient × landmark × outcome audit; events on the censor date count.

    Missing/nonpositive follow-up and undated qualifying reports are excluded
    explicitly. Everyone else remains, including patients with no pathology or
    prior positives. Score scaling remains the full-scored landmark scaling.
    """
    if patients.duplicated(["DFCI_MRN", "landmark_days"]).any() or followup.DFCI_MRN.duplicated().any():
        raise ValueError("Duplicate patient/landmark or follow-up keys")
    if patients.empty or max_days <= patients.landmark_days.max():
        raise ValueError("Empty population or follow-up cap at/before a landmark")
    base = patients.merge(followup, on="DFCI_MRN", how="left", validate="many_to_one")
    base["landmark_date"] = base.anchor_date + pd.to_timedelta(base.landmark_days, unit="D")
    base["admin_end_date"] = base.anchor_date + pd.Timedelta(days=max_days)
    base["censor_date"] = base[["last_contact_date", "death_date", "admin_end_date"]].min(axis=1)
    base["censor_date"] = base.censor_date.where(base.last_contact_date.notna())
    base["censor_reason"] = "last_contact"
    base.loc[base.censor_date.eq(base.admin_end_date), "censor_reason"] = "administrative_cap"
    base.loc[base.death_recorded.eq(True) & base.censor_date.eq(base.death_date), "censor_reason"] = "death"
    rows = []
    columns = ["DFCI_MRN", "landmark_days", "risk_score", "risk_z", "anchor_date", "landmark_date",
               "last_contact_date", "death_recorded", "death_date", "death_date_source",
               "admin_end_date", "censor_date", "censor_reason"]
    for outcome in PREDICTION_OUTCOMES:
        p = base[columns].copy()
        p["outcome"] = outcome
        p["first_future_event_date"] = pd.to_datetime(base[f"first_{outcome}_date"])
        if p.first_future_event_date.le(p.landmark_date).any():
            raise ValueError("A future IHC event is at/before the prediction landmark")
        p["prior_event"] = base[f"prior_{outcome}"].to_numpy(bool)
        p["undated_event"] = base[f"undated_{outcome}"].to_numpy(bool)
        p["event_after_censor"] = p.first_future_event_date.gt(p.censor_date)
        p["exclusion_reason"] = np.select([
            ~np.isfinite(p.risk_score) | ~np.isfinite(p.risk_z), p.anchor_date.isna(),
            p.last_contact_date.isna(), p.censor_date.le(p.landmark_date), p.undated_event],
            EXCLUSIONS, default="")
        p["eligible"] = p.exclusion_reason.eq("")
        p["event"] = (p.eligible & p.first_future_event_date.le(p.censor_date)).astype(int)
        p["stop_date"] = p.first_future_event_date.where(p.event.eq(1), p.censor_date)
        p["duration_days"] = (p.stop_date - p.landmark_date).dt.total_seconds() / 86400
        p.loc[~p.eligible, "stop_date"] = pd.NaT
        p.loc[~p.eligible, "duration_days"] = np.nan
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


def _cox(pop, min_events):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning
    out = dict(hr_per_sd=np.nan, hr_low=np.nan, hr_high=np.nan, p_wald=np.nan,
               p_lrt=np.nan, cox_converged=False, cox_note="")
    if len(pop) < 2 or pop.event.sum() < min_events:
        return {**out, "cox_note": f"fewer than {min_events} events or fewer than 2 patients"}
    if pop.risk_z.std(ddof=0) == 0:
        return {**out, "cox_note": "constant score"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = CoxPHFitter().fit(pop[["duration_days", "event", "risk_z"]], "duration_days", "event")
        s = model.summary.loc["risk_z"]
        values = s[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].to_numpy(float)
        if not np.isfinite(values).all() or abs(s["coef"]) > 15:
            return {**out, "cox_note": "nonfinite or extreme estimate; suppressed"}
        out.update(hr_per_sd=values[0], hr_low=values[1], hr_high=values[2], p_wald=values[3],
                   p_lrt=float(model.log_likelihood_ratio_test().p_value), cox_converged=True)
    except (ConvergenceError, ConvergenceWarning, ValueError, np.linalg.LinAlgError) as exc:
        out["cox_note"] = f"Cox fit suppressed: {exc}"
    return out


def _concordance(duration, event, score):
    from lifelines.utils import concordance_index
    try:
        return float(concordance_index(duration, -score, event))  # larger risk predicts earlier event
    except ZeroDivisionError:
        return np.nan


def survival_summary(audit, *, min_events=5, n_bootstrap=500, seed=0):
    """Full-population Cox association and frozen-score Harrell C, per landmark.

    Cox CI is model-based; C-index CI resamples patients within event/censor strata.
    No refit score or in-sample Cox-transformed prediction enters the C-index.
    """
    if min_events < 1 or n_bootstrap < 0:
        raise ValueError("Invalid minimum events or bootstrap count")
    rows = []
    for (lm, outcome), candidate in audit.groupby(["landmark_days", "outcome"], sort=True):
        pop = candidate[candidate.eligible]
        duration, event, score = (pop[c].to_numpy() for c in ("duration_days", "event", "risk_score"))
        c = _concordance(duration, event, score) if len(pop) else np.nan
        draws, rng = [], np.random.default_rng(seed)
        strata = [np.flatnonzero(event == value) for value in (0, 1)]
        if np.isfinite(c):
            for _ in range(n_bootstrap):
                idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata if len(s)])
                value = _concordance(duration[idx], event[idx], score[idx])
                if np.isfinite(value):
                    draws.append(value)
        lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) >= 10 else (np.nan, np.nan)
        row = dict(landmark_days=lm, outcome=outcome, population="all_scored",
                   n_scored=len(candidate), n=len(pop), events=int(pop.event.sum()),
                   censored=int(pop.event.eq(0).sum()), n_prior_positive_retained=int(pop.prior_event.sum()),
                   n_event_after_censor=int(pop.event_after_censor.sum()),
                   n_death_censored=int((pop.event.eq(0) & pop.censor_reason.eq("death")).sum()),
                   c_index=c, c_low=lo, c_high=hi, n_bootstrap_valid=len(draws),
                   c_note="" if len(draws) >= 10 else "C-index or bootstrap CI unavailable",
                   **_cox(pop, min_events))
        row.update({f"excluded_{r}": int(candidate.exclusion_reason.eq(r).sum()) for r in EXCLUSIONS})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["q_bh"] = out.groupby("landmark_days").p_lrt.transform(bh)
    return out
