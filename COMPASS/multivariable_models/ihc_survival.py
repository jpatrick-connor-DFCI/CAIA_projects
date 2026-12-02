"""Landmark time to observed OncoPanel IHC; raw-score metrics and full-cohort Cox.

No score training, validation split, or cross-validation. Death ends follow-up;
this is a cause-specific analysis, not a competing-risk cumulative incidence.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from COMPASS.multivariable_models import ihc_lr as il
from survival_common import federated_endpoint_transfer as fet
from survival_common.stratified_bootstrap import stratified_indices

STRATA = ["cohort", "landmark_days", "outcome"]
FOLLOWUP_REQUIRED = [il.LOCAL_ID_COL, il.ANCHOR_SOURCE_COL, "LAST_CONTACT_DATE", "DEATH"]
FOLLOWUP_OPTIONAL = ["t_death", "DEATH_DATE", "death_date"]
HORIZONS_DAYS = (365, 730, 1095, 1825)


def load_followup(source):
    """Collapse repeated Stage-2 rows; reject conflicting patient-level dates.

    Stage 2 exports t_death in days from ADT (true death date, or upstream
    last-contact fallback). Only use it as death information when DEATH is true.
    """
    wanted = FOLLOWUP_REQUIRED + FOLLOWUP_OPTIONAL
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    elif str(source).endswith((".parquet", ".pq")):
        import pyarrow.parquet as pq
        cols = set(pq.ParquetFile(source).schema.names)
        frame = pd.read_parquet(source, columns=[c for c in wanted if c in cols])
    else:
        frame = pd.read_csv(Path(source), usecols=lambda c: c in wanted, low_memory=False)
    missing = sorted(set(FOLLOWUP_REQUIRED) - set(frame))
    if missing:
        raise ValueError(f"Follow-up table lacks {missing}")
    frame = frame[[c for c in wanted if c in frame]].copy()
    frame[il.LOCAL_ID_COL] = pd.to_numeric(frame[il.LOCAL_ID_COL], errors="raise").astype(int)
    for col in (il.ANCHOR_SOURCE_COL, "LAST_CONTACT_DATE", "DEATH_DATE", "death_date"):
        if col in frame:
            frame[col] = il._dates(frame[col], col)
    if frame["DEATH"].isna().any():
        raise ValueError("Follow-up table has missing DEATH indicators")
    frame["DEATH"] = il._as_bool(frame["DEATH"], "DEATH")
    if "t_death" in frame:
        frame["t_death"] = pd.to_numeric(frame["t_death"], errors="raise")
        if np.isinf(frame["t_death"]).any():
            raise ValueError("Nonfinite t_death")
    grouped = frame.groupby(il.LOCAL_ID_COL)
    if grouped.nunique().gt(1).any().any():
        raise ValueError("Conflicting patient-level follow-up dates or DEATH indicators")
    out = grouped.first().reset_index().rename(columns={
        il.LOCAL_ID_COL: il.ID_COL, il.ANCHOR_SOURCE_COL: "anchor_date",
        "LAST_CONTACT_DATE": "last_contact_date", "DEATH": "death_recorded"})
    death = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    source_name = pd.Series("none", index=out.index)
    # Prefer actual dates if the input includes them. Stage-2 normally supplies t_death.
    candidates = [(c, out[c]) for c in ("DEATH_DATE", "death_date") if c in out]
    if "t_death" in out:
        candidates.append(("t_death", out["anchor_date"] + pd.to_timedelta(out["t_death"], unit="D")))
    candidates.append(("last_contact_fallback", out["last_contact_date"]))
    for name, values in candidates:
        use = out["death_recorded"] & death.isna() & values.notna()
        death.loc[use], source_name.loc[use] = values.loc[use], name
    out["death_date"], out["death_date_source"] = death, source_name
    return out[[il.ID_COL, "anchor_date", "last_contact_date", "death_recorded",
                "death_date", "death_date_source"]]


def build_survival_frame(scores, specimens, followup, landmarks, *, max_days=il.MAX_FOLLOWUP_DAYS):
    """Patient x landmark x outcome audit, including excluded rows and reasons.

    IHC-any permits prior workups: its endpoint is the first *post-landmark*
    workup, not necessarily the first ever. NE outcomes and AR marker-negative retain LR
    prior-event exclusions. Any undated qualifying specimen makes event timing
    unresolved for that outcome, even if another positive specimen is dated.
    """
    if scores.duplicated([il.ID_COL, "landmark_days"]).any() or followup[il.ID_COL].duplicated().any():
        raise ValueError("Duplicate score or follow-up keys")
    anchors = followup.set_index(il.ID_COL)["anchor_date"]
    il.validate_anchor_coverage(scores, anchors)
    base = scores.loc[scores["landmark_days"].isin(landmarks),
                      [il.ID_COL, "landmark_days", il.RISK_COL]].merge(
                          followup, on=il.ID_COL, how="left", validate="many_to_one")
    base["landmark_date"] = base["anchor_date"] + pd.to_timedelta(base["landmark_days"], unit="D")
    base["admin_end_date"] = base["anchor_date"] + pd.Timedelta(days=max_days)
    # Missing last contact is not replaced by the administrative cap.
    base["censor_date"] = base[["last_contact_date", "death_date", "admin_end_date"]].min(axis=1)
    base["censor_date"] = base["censor_date"].where(base["last_contact_date"].notna())
    base["censor_reason"] = "last_contact"
    base.loc[base["censor_date"].eq(base["admin_end_date"]), "censor_reason"] = "administrative_cap"
    base.loc[base["death_recorded"].eq(True) & base["censor_date"].eq(base["death_date"]), "censor_reason"] = "death"
    spec = il.add_days_from_adt(specimens, anchors)
    masks = {"ihc_any": spec["ihc_any"], "ne_marker_pos": spec["ne_marker_pos"],
             "ne_pos_ar_neg": spec["ne_pos_ar_neg"], "ne_marker_pos_wo_ne_pos_ar_neg": spec["ne_marker_pos"], "ar_marker_neg": spec["ar_marker_neg"]}
    rows = []
    for outcome, mask in masks.items():
        qualifying = spec.loc[mask & spec["path_matched"]]
        undated_ids = set(qualifying.loc[qualifying["specimen_date"].isna(), il.LOCAL_ID_COL])
        for lm in landmarks:
            pop = base[base["landmark_days"].eq(lm)].copy()
            if pop.empty:
                continue
            future = qualifying[qualifying["days_from_adt"].gt(lm)]
            first = future.groupby(il.LOCAL_ID_COL)["specimen_date"].min()
            # Keep earliest candidate even beyond follow-up/cap, to audit conflicts.
            pop["first_future_event_date"] = pd.to_datetime(pop[il.ID_COL].map(first))
            prior_ids = set(qualifying.loc[qualifying["days_from_adt"].le(lm), il.LOCAL_ID_COL])
            pop["prior_event"] = pop[il.ID_COL].isin(prior_ids) if outcome != "ihc_any" else False
            pop["undated_event"] = pop[il.ID_COL].isin(undated_ids)
            # Same rule as the LR: NE+/AR- IHC before (or with) the first AR marker-negative specimen in the window.
            pop["ne_pos_ar_neg_before_ar_marker_neg"] = (pop[il.ID_COL].isin(il.ne_pos_ar_neg_before_ar_marker_neg_ids(spec, lm, max_days))
                                         if outcome == "ar_marker_neg" else False)
            pop["ne_pos_ar_neg_before_ne_marker_pos"] = (pop[il.ID_COL].isin(il.ne_pos_ar_neg_before_ne_marker_pos_ids(spec, lm, max_days))
                                         if outcome == "ne_marker_pos_wo_ne_pos_ar_neg" else False)
            pop["event_after_censor"] = pop["first_future_event_date"].gt(pop["censor_date"])
            pop["exclusion_reason"] = np.select(
                [~np.isfinite(pop[il.RISK_COL]), pop["last_contact_date"].isna(),
                 pop["censor_date"].le(pop["landmark_date"]), pop["prior_event"], pop["undated_event"],
                 pop["ne_pos_ar_neg_before_ar_marker_neg"], pop["ne_pos_ar_neg_before_ne_marker_pos"]],
                ["missing_score", "missing_followup", "no_followup_after_landmark", "prior_event", "undated_event",
                 "ne_pos_ar_neg_before_ar_marker_neg", "ne_pos_ar_neg_before_ne_marker_pos"],
                default="")
            pop["eligible"] = pop["exclusion_reason"].eq("")
            pop["event"] = (pop["eligible"] & pop["first_future_event_date"].le(pop["censor_date"])).astype(int)
            pop["stop_date"] = pop["first_future_event_date"].where(pop["event"].eq(1), pop["censor_date"])
            pop["duration_days"] = (pop["stop_date"] - pop["landmark_date"]).dt.total_seconds() / 86400
            pop.loc[~pop["eligible"], ["stop_date", "duration_days"]] = [pd.NaT, np.nan]
            pop["outcome"] = outcome
            rows.append(pop)
    if not rows:
        raise ValueError("No scored patients at the requested survival landmarks")
    return pd.concat(rows, ignore_index=True)


def _concordance(duration, event, score):
    try:
        return fet.harrell_c(duration, event, score)
    except ZeroDivisionError:
        return np.nan  # no comparable pairs


def _auc(duration, event, score, horizon):
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    if not len(duration) or not (event & (duration <= horizon)).any() or not (duration > horizon).any():
        return np.nan, "no observed cases by horizon or controls beyond horizon"
    y = Surv.from_arrays(event.astype(bool), duration.astype(float))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            value = float(cumulative_dynamic_auc(y, y, score, np.array([horizon], dtype=float))[0][0])
        return value, "" if np.isfinite(value) else "nonfinite IPCW AUC"
    except (ValueError, ArithmeticError) as exc:
        return np.nan, f"IPCW support: {exc}"


def _cox(pop, min_events, alpha):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning
    out = dict(hr_per_sd=np.nan, hr_lo=np.nan, hr_hi=np.nan, p_wald=np.nan,
               p_lrt=np.nan, significant=pd.NA, cox_converged=False, cox_note="")
    if len(pop) < 2 or pop["event"].sum() < min_events:
        out["cox_note"] = f"fewer than {min_events} events or fewer than 2 patients"
        return out
    sd = pop[il.RISK_COL].std(ddof=0)
    if not sd > 0:
        out["cox_note"] = "constant risk score"
        return out
    design = pop[["duration_days", "event"]].copy()
    design["risk_z"] = (pop[il.RISK_COL] - pop[il.RISK_COL].mean()) / sd
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = CoxPHFitter().fit(design, "duration_days", "event")
        s = model.summary.loc["risk_z"]
        values = s[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].to_numpy(float)
        if not np.isfinite(values).all() or abs(s["coef"]) > il.nsl.MAX_ABS_COEF:
            out["cox_note"] = "nonfinite or extreme Cox estimate; suppressed"
            return out
        out.update(hr_per_sd=values[0], hr_lo=values[1], hr_hi=values[2], p_wald=values[3],
                   p_lrt=float(model.log_likelihood_ratio_test().p_value),
                   significant=bool(values[3] < alpha), cox_converged=True)
    except (ConvergenceError, ConvergenceWarning, ValueError, np.linalg.LinAlgError) as exc:
        out["cox_note"] = f"Cox fit suppressed: {exc}"
    return out


def run_survival(audit, members, *, horizons_days=HORIZONS_DAYS, min_events=1,
                 n_bootstrap=200, seed=0, alpha=.05):
    """Raw Harrell C / IPCW AUC(t), and unpenalized Cox HR on each full population.

    Patient bootstrap re-estimates censoring weights; no Cox models are refit
    for discrimination CIs. Cox confidence intervals are model-based Wald CIs.
    At least 10 finite bootstrap replicates are required for a percentile CI.
    """
    if min_events < 1 or n_bootstrap < 0 or not 0 < alpha < 1:
        raise ValueError("Invalid min_events, bootstrap count, or alpha")
    horizons = tuple(sorted(set(float(h) for h in horizons_days)))
    if not horizons or not all(np.isfinite(h) and h > 0 for h in horizons):
        raise ValueError("Survival horizons must be positive finite days")
    summaries, auc_rows, counts = [], [], []
    for cohort, ids in members.items():
        for (lm, outcome), candidate in audit.groupby(["landmark_days", "outcome"], sort=False):
            if ids is not None:
                candidate = candidate[candidate[il.ID_COL].isin(ids)]
            pop = candidate[candidate["eligible"]]
            tags = dict(cohort=cohort, landmark_days=lm, outcome=outcome)
            duration = pop["duration_days"].to_numpy(float)
            event = pop["event"].to_numpy(bool)
            score = pop[il.RISK_COL].to_numpy(float)
            count = {**tags, "n_scored": len(candidate), "n": len(pop), "events": int(event.sum()),
                     "censored": int((~event).sum()),
                     "n_event_after_censor": int(pop["event_after_censor"].sum()),
                     "n_death_censored": int((pop["event"].eq(0) & pop["censor_reason"].eq("death")).sum())}
            for reason in ("missing_score", "missing_followup", "no_followup_after_landmark", "prior_event", "undated_event",
                           "ne_pos_ar_neg_before_ar_marker_neg", "ne_pos_ar_neg_before_ne_marker_pos"):
                count[f"excluded_{reason}"] = int(candidate["exclusion_reason"].eq(reason).sum())
            counts.append(count)
            c = _concordance(duration, event, score)
            aucs = [_auc(duration, event, score, h) for h in horizons]
            draws = np.full((n_bootstrap, 1 + len(horizons)), np.nan)
            rng = np.random.default_rng(seed)
            if len(pop) and event.any():
                for b in range(n_bootstrap):
                    idx = stratified_indices(event, rng)  # keeps the event count
                    d, e, r = duration[idx], event[idx], score[idx]
                    if np.isfinite(c):
                        draws[b, 0] = _concordance(d, e, r)
                    for j, h in enumerate(horizons):
                        if np.isfinite(aucs[j][0]):
                            draws[b, j + 1] = _auc(d, e, r, h)[0]
            lo, hi = fet._ci(draws[:, 0])
            summaries.append({**tags, "n": len(pop), "events": int(event.sum()),
                              "raw_c": c, "raw_c_lo": lo, "raw_c_hi": hi,
                              "c_bootstrap_valid": int(np.isfinite(draws[:, 0]).sum()),
                              **_cox(pop, min_events, alpha)})
            for j, (h, (value, note)) in enumerate(zip(horizons, aucs)):
                lo, hi = fet._ci(draws[:, j + 1])
                auc_rows.append({**tags, "horizon_days": h, "n": len(pop),
                                 "n_cases": int((event & (duration <= h)).sum()),
                                 "n_controls": int((duration > h).sum()),
                                 "raw_auc": value, "raw_auc_lo": lo, "raw_auc_hi": hi,
                                 "auc_bootstrap_valid": int(np.isfinite(draws[:, j + 1]).sum()), "note": note})
    summary = pd.DataFrame(summaries)
    if len(summary):
        summary["significant"] = summary["significant"].astype("boolean")
    return summary, pd.DataFrame(auc_rows), pd.DataFrame(counts)


MEAN_AUC_COLUMNS = ["n", "events", "mean_auc", "mean_auc_lo", "mean_auc_hi", "auc_bootstrap_valid",
                    "n_auc_horizons_requested", "n_auc_horizons_valid", "auc_start_days", "auc_end_days", "note"]


def mean_auc_row(duration, event, risk, *, n_bootstrap=200, seed=0):
    """Raw-score survival-weighted IPCW mean AUC(t) on the manuscript week grid.

    Same estimator as the federated transfer figures (fet.mean_auc on
    fet.auc_horizon_grid); not the arithmetic mean of fixed-horizon AUCs.
    """
    duration, event, risk = (np.asarray(x, dtype=float) for x in (duration, event, risk))
    event = event.astype(bool)
    grid = fet.auc_horizon_grid(duration, event)
    valid = fet.valid_horizons(duration, grid)
    value = fet.mean_auc(duration, event, risk, grid)
    draws = (fet.bootstrap_mean_auc(duration, event, {"raw": risk}, grid, n_bootstrap, seed)["raw"]
             if np.isfinite(value) and n_bootstrap else np.full(n_bootstrap, np.nan))
    lo, hi = fet._ci(draws)
    unit = fet.DEFAULT_AUC_TIME_UNIT_DAYS
    return dict(n=len(duration), events=int(event.sum()), mean_auc=value, mean_auc_lo=lo, mean_auc_hi=hi,
                auc_bootstrap_valid=int(np.isfinite(draws).sum()),
                n_auc_horizons_requested=len(grid), n_auc_horizons_valid=len(valid),
                auc_start_days=float(valid.min() * unit) if len(valid) else np.nan,
                auc_end_days=float(valid.max() * unit) if len(valid) else np.nan,
                note="" if np.isfinite(value) else
                "mean AUC unavailable: no events, insufficient horizon support or IPCW failure")


def run_mean_auc(audit, members, *, n_bootstrap=200, seed=0):
    """Mean AUC(t) per cohort x landmark x outcome on the run_survival populations."""
    if n_bootstrap < 0:
        raise ValueError("Bootstrap count must be nonnegative")
    rows = []
    for cohort, ids in members.items():
        for (lm, outcome), candidate in audit.groupby(["landmark_days", "outcome"], sort=False):
            if ids is not None:
                candidate = candidate[candidate[il.ID_COL].isin(ids)]
            pop = candidate[candidate["eligible"]]
            rows.append({"cohort": cohort, "landmark_days": lm, "outcome": outcome,
                         **mean_auc_row(pop["duration_days"], pop["event"], pop[il.RISK_COL],
                                        n_bootstrap=n_bootstrap, seed=seed)})
    return pd.DataFrame(rows, columns=[*STRATA, *MEAN_AUC_COLUMNS])
