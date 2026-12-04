"""Transport federated platinum models to local NEPC / AVPC endpoints.

The federated bundles (caia-project-compass/rhino_scripts) are trained on time
to platinum only -- NEPC and AVPC are not annotated at the federated sites.
DFCI has fine-grained LLM-derived NEPC and AVPC labels and dates, so this module
asks: does the platinum-trained risk score also rank patients by time to NEPC
and time to AVPC on the full local ADT cohort?

Default endpoints (``DEFAULT_ENDPOINTS``): pure NEPC (pathology tier t1), NEPC
t1 or t2, NEPC t1, t2 or t3, strict AVPC, strict AVPC or AVPC-adjacent, the
union of NEPC t1-t3 and AVPC (``nepc_or_avpc``, derived here from those two
columns), and platinum.  The broad ``nepc`` endpoint stays in ``ENDPOINT_SOURCES`` but is not
run by default.

Pipeline:

1. Read the Stage-2 ADT long frame (``longitudinal_prediction_data_adt.csv``)
   and map each local canonical ``LAB_NAME`` to the OMOP concept name the
   federated features are named after (``OMOP_to_DFCI_lab_ids.csv``).
2. For each endpoint, write that endpoint's event date into the federated
   chain's event slot (``platinum_start_date``) and build every landmark frame
   with :mod:`federated_scoring`, which is parity-tested against rhino_scripts.
   Reusing that chain unchanged means the features, the strict pre-landmark
   filter, the incident gate (events at/before the landmark are dropped) and
   the 3650-day administrative censoring are identical across endpoints.
3. Score every bundle model with the pooled preprocessing (never refit).
4. Evaluate: Harrell's C and IPCW cumulative/dynamic mean AUC(t), each with a
   patient bootstrap CI and the paired gain of the full model over the
   age-only baseline; Uno's C, per-horizon AUC(t), and a Cox slope of the
   endpoint on the standardized risk score.  AUC(t) is graded as in the
   federated runs: a week grid rebuilt on each (endpoint, landmark) cohort
   with the federated rule, the same support filter and coverage gates, and
   DeepHit scored on CIF(h) per week with a Kaplan-Meier-weighted mean.
   Censoring weights come from the local cohort (there is no training split).
   Checklists keep their own fixed day horizon; the federated runs score no
   checklist AUC(t).

Death is not a competing event here: NEPC/AVPC follow-up ends at last contact,
which is the death date for patients who died.  Platinum is scored alongside as
the reference (the model's own endpoint at a new site), which is what makes the
NEPC/AVPC numbers interpretable.

CLI::

    python -m survival_common.federated_endpoint_transfer \\
        --bundle xgboost_federated_model_adt.json \\
                 cox_federated_elasticnet_model_adt.json \\
        --data /data/gusev/USERS/jpconnor/data/CAIA/COMPASS/longitudinal_prediction_data_adt.csv \\
        --output-dir federated_transfer_adt/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from survival_common import federated_scoring as fs
from survival_common.stratified_bootstrap import stratified_indices
from survival_common.federated_inference import (
    SURVIVAL_TREE_FAMILY, BundleError, FederatedSurvivalTree, deephit_survival, load_bundle,
    model_identity, predict_checklist, predict_cif, predict_risk,
)
from survival_common.helper import (
    DEFAULT_AUC_TIME_UNIT_DAYS, MIN_IPCW_TIMELINE_COVERAGE, MIN_IPCW_VALID_HORIZONS,
    compute_horizon_grid,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAB_MAPPING = (
    REPO_ROOT / "data_preprocessing_common" / "resources" / "lab_mappings"
    / "OMOP_to_DFCI_lab_ids.csv"
)
DEFAULT_DATA = Path(
    "/data/gusev/USERS/jpconnor/data/CAIA/COMPASS/longitudinal_prediction_data_adt.csv"
)

LOCAL_ID_COL = "DFCI_MRN"
LOCAL_COLUMNS = {
    LOCAL_ID_COL: fs.ID_COL,
    "AGE_AT_TREATMENTSTART": fs.AGE_COL,
    "DIAGNOSIS_DATE": fs.DIAGNOSIS_DATE_COL,
    "TREATMENT_ANCHOR_DATE": fs.ANCHOR_DATE_COL,
    "LAST_CONTACT_DATE": fs.LAST_FOLLOWUP_DATE_COL,
    "LAB_DATE": fs.MEASUREMENT_DATE_COL,
    "LAB_NAME": fs.LAB_NAME_COL,
    "LAB_VALUE": fs.LAB_VALUE_COL,
}

# (event indicator, event date) in the local long frame.  PLATINUM_DATE is
# back-filled with LAST_CONTACT_DATE for non-events upstream, so every date is
# masked by its indicator before use.
ENDPOINT_SOURCES = {
    "platinum": ("PLATINUM", "PLATINUM_DATE"),
    # Broad NEPC (any gated NE finding). Kept resolvable for old outputs and
    # ad-hoc runs; no longer a default transfer endpoint.
    "nepc": ("NEPC", "NEPC_DATE"),
    # NEPC pathology tiers: t1 definitive small-cell / large-cell / high-grade
    # NE carcinoma; t2 poorly differentiated carcinoma with NE features; t3
    # adenocarcinoma with NE differentiation.  Unions dated at the earliest
    # dated positive tier (Stage 1, compile_COMPASS_cohort_data.union_endpoint).
    "nepc_t1": ("NEPC_T1", "NEPC_T1_DATE"),
    "nepc_t1_t2": ("NEPC_T1_T2", "NEPC_T1_T2_DATE"),
    "nepc_t1_t2_t3": ("NEPC_T1_T2_T3", "NEPC_T1_T2_T3_DATE"),
    # Strict AVPC (the AVPC runner's is_avpc), and strict AVPC OR AVPC-adjacent.
    # Both independent of NEPC status.
    "avpc": ("AVPC", "AVPC_DATE"),
    "avpc_or_adjacent": ("AVPC_OR_ADJACENT", "AVPC_OR_ADJACENT_DATE"),
    # Aggressive-subtype union: NEPC tiers 1-3 OR AVPC. Not a Stage-2 column
    # (Stage 1's AVPC_NEPC uses broad NEPC with NEPC-first dating); derived from
    # its components by add_derived_endpoints().
    "nepc_or_avpc": ("NEPC_OR_AVPC", "NEPC_OR_AVPC_DATE"),
}
# Derived endpoint -> component endpoints. Positive if any component is positive;
# dated at the earliest *dated* positive component (as Stage 1's tier unions),
# so a prevalent component makes the union prevalent. A positive union whose
# positive components are all undated stays undated and is excluded downstream.
DERIVED_ENDPOINTS = {"nepc_or_avpc": ("nepc_t1_t2_t3", "avpc")}
DEFAULT_ENDPOINTS = (
    "nepc_t1", "nepc_t1_t2", "nepc_t1_t2_t3", "avpc", "avpc_or_adjacent", "nepc_or_avpc",
    "platinum",
)
# Display labels for the transfer endpoints (tables / plot titles).
ENDPOINT_LABELS = {
    "platinum": "Platinum",
    "nepc": "NEPC (broad)",
    "nepc_t1": "NEPC (t1)",
    "nepc_t1_t2": "NEPC (t1\u2013t2)",
    "nepc_t1_t2_t3": "NEPC (t1\u2013t3)",
    "avpc": "AVPC",
    "avpc_or_adjacent": "AVPC + adjacent",
    "nepc_or_avpc": "NEPC or AVPC",
}
# Checklist model horizons to evaluate (days).  Every other family is graded on
# the federated week grid instead (auc_horizon_grid).
DEFAULT_HORIZONS_DAYS = (365, 730, 1095, 1825)

EVENT_COL = "event"
DURATION_COL = "duration_days"

# Pooled-vs-local mean ratio outside this band flags a likely unit mismatch.
UNIT_RATIO_BAND = (1 / 3, 3.0)
UNIT_CHECK_STATS = ("mean", "min", "max", "last")


# --------------------------------------------------------------------------- #
# Local frame -> federated long schema
# --------------------------------------------------------------------------- #
def load_lab_mapping(path=DEFAULT_LAB_MAPPING) -> dict[str, str]:
    """Local canonical lab name -> OMOP concept name used by the federated side."""
    m = pd.read_csv(path)
    m = m[m["mapping_status"].eq("mapped")]
    return dict(zip(
        m["collapsed_measurement"].astype(str).str.strip(),
        m["omop_measurement_name"].astype(str).str.strip(),
    ))


def _source_endpoints(endpoint: str) -> tuple[str, ...]:
    """Stage-2 endpoints whose columns ``endpoint`` is built from."""
    return DERIVED_ENDPOINTS.get(endpoint, (endpoint,))


def add_derived_endpoints(local: pd.DataFrame, endpoints=None) -> pd.DataFrame:
    """Add the flag/date columns of derived endpoints from their components.

    Works row-wise, so it is valid on the long Stage-2 frame (patient-level
    fields repeat on every row). Existing derived columns are left untouched.
    """
    names = DERIVED_ENDPOINTS if endpoints is None else [e for e in endpoints if e in DERIVED_ENDPOINTS]
    out = local
    for name in names:
        flag_col, date_col = ENDPOINT_SOURCES[name]
        if flag_col in out.columns and date_col in out.columns:
            continue
        positive, dates = [], []
        for comp in DERIVED_ENDPOINTS[name]:
            c_flag, c_date = ENDPOINT_SOURCES[comp]
            if c_flag not in out.columns or c_date not in out.columns:
                raise ValueError(f"{name} needs {c_flag}/{c_date} in the local frame")
            pos = pd.to_numeric(out[c_flag], errors="coerce").fillna(0).eq(1)
            positive.append(pos)
            dates.append(pd.to_datetime(out[c_date], errors="coerce", format="mixed").where(pos))
        if out is local:
            out = local.copy()
        out[flag_col] = pd.concat(positive, axis=1).any(axis=1).astype(int)
        out[date_col] = pd.concat(dates, axis=1).min(axis=1)
    return out


def read_local_frame(path, endpoints) -> pd.DataFrame:
    """Read only the columns the transfer needs from the (large) Stage-2 CSV."""
    wanted = set(LOCAL_COLUMNS)
    for ep in endpoints:
        for source in _source_endpoints(ep):
            wanted.update(ENDPOINT_SOURCES[source])
    path = str(path)
    if path.endswith((".parquet", ".pq")):
        df = pd.read_parquet(path)
        df = df[[c for c in df.columns if c in wanted]]
    else:
        df = pd.read_csv(path, usecols=lambda c: c in wanted, low_memory=False)
    missing = sorted(wanted - set(df.columns))
    if missing:
        raise ValueError(
            f"{path} is missing {missing}. NEPC/AVPC columns are only written when "
            "Stage 1 ran with the primary-subtype labels mounted; the NEPC-tier "
            "(NEPC_T1*) and AVPC_OR_ADJACENT columns additionally need Stage 1 "
            "and Stage 2 rebuilt from labels at/after LLM_clinical_annotations "
            "1ee501e."
        )
    return add_derived_endpoints(df, endpoints)


def to_federated_long(
    local: pd.DataFrame,
    endpoint: str,
    lab_mapping: dict[str, str],
) -> tuple[pd.DataFrame, dict]:
    """Rename to the COMPASS long schema, with ``endpoint`` in the event slot.

    ``age_at_anchor`` is passed directly (local AGE is age at the ADT anchor);
    ``age_at_diagnosis`` is deliberately absent so the federated derivation
    does not recompute it.  Labs without an OMOP mapping cannot match any
    federated feature and are dropped.
    """
    event_col, date_col = ENDPOINT_SOURCES[endpoint]
    local = add_derived_endpoints(local, [endpoint])
    df = local.rename(columns=LOCAL_COLUMNS)

    event = pd.to_numeric(local[event_col], errors="coerce").fillna(0).eq(1)
    event_date = pd.to_datetime(local[date_col], errors="coerce", format="mixed")
    df[fs.PLATINUM_DATE_COL] = event_date.where(event)

    for col in (fs.DIAGNOSIS_DATE_COL, fs.ANCHOR_DATE_COL,
                fs.LAST_FOLLOWUP_DATE_COL, fs.MEASUREMENT_DATE_COL):
        df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")

    raw_names = df[fs.LAB_NAME_COL].astype(str).str.strip()
    mapped = raw_names.map(lab_mapping)
    stats = {
        "endpoint": endpoint,
        "n_rows": int(len(df)),
        "n_rows_unmapped_lab": int(mapped.isna().sum()),
        "unmapped_labs": sorted(raw_names[mapped.isna()].unique().tolist())[:50],
        "n_patients": int(df[fs.ID_COL].nunique()),
        "n_patients_event": int(df.loc[event.to_numpy(), fs.ID_COL].nunique()),
        "n_patients_event_undated": int(
            df.loc[(event & event_date.isna()).to_numpy(), fs.ID_COL].nunique()
        ),
    }
    # A positive with no event date (still undated after Stage 1's stated-dx
    # fallback) has no event time: exclude the patient from this endpoint
    # rather than letting the null date read as censored.
    undated = (event & event_date.isna()).to_numpy()
    df, mapped = df.loc[~undated], mapped.loc[~undated]
    df[fs.LAB_NAME_COL] = mapped
    # Unmapped lab rows are blanked, not dropped: dropping could remove a
    # patient whose only rows are unmapped, which would change the cohort.
    df.loc[mapped.isna(), fs.LAB_VALUE_COL] = np.nan

    keep = [fs.ID_COL, fs.AGE_COL, fs.DIAGNOSIS_DATE_COL, fs.ANCHOR_DATE_COL,
            fs.PLATINUM_DATE_COL, fs.LAST_FOLLOWUP_DATE_COL,
            fs.MEASUREMENT_DATE_COL, fs.LAB_NAME_COL, fs.LAB_VALUE_COL]
    return fs.derive_analysis_columns(df[keep]), stats


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def unit_check(wide: pd.DataFrame, model: dict) -> pd.DataFrame:
    """Compare local raw feature means with the bundle's pooled impute means.

    The federated site converts units in its own OMOP pipeline and DFCI in
    ``dfci_labs.py``; a mismatch (mg/dL vs mmol/L, say) is invisible to the
    model and shifts every score.  A mean off by more than ~3x is flagged.
    """
    pre = model["preprocessing"]
    if "covariate_cols" not in pre:
        return pd.DataFrame(columns=["covariate", "local_mean", "pooled_mean",
                                     "mean_ratio", "unit_flag"])
    impute = dict(pre.get("impute_means") or {})
    source = dict(pre.get("source_cols") or {})
    rows = []
    for col in pre["covariate_cols"]:
        if col.endswith("__missing") or col.rsplit("__", 1)[-1] not in UNIT_CHECK_STATS:
            continue
        pooled = impute.get(col)
        src = source.get(col, col)
        if pooled is None or src not in wide.columns:
            continue
        local = float(pd.to_numeric(wide[src], errors="coerce").mean())
        ratio = local / pooled if pooled not in (0, 0.0) else np.nan
        flag = bool(
            np.isfinite(ratio)
            and not (UNIT_RATIO_BAND[0] <= abs(ratio) <= UNIT_RATIO_BAND[1])
        )
        rows.append({"covariate": col, "local_mean": local,
                     "pooled_mean": float(pooled), "mean_ratio": ratio,
                     "unit_flag": flag})
    return pd.DataFrame(
        rows, columns=["covariate", "local_mean", "pooled_mean", "mean_ratio", "unit_flag"]
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def harrell_c(duration, event, risk) -> float:
    from lifelines.utils import concordance_index

    event = np.asarray(event)
    if event.sum() < 1 or len(event) < 2:
        return float("nan")
    return float(concordance_index(duration, -np.asarray(risk), event_observed=event))


def to_auc_units(duration) -> np.ndarray:
    """Days -> whole AUC(t) time units, ``ceil(days / 7)`` as in rhino_scripts."""
    return np.ceil(np.asarray(duration, dtype=float) / float(DEFAULT_AUC_TIME_UNIT_DAYS))


def auc_horizon_grid(duration, event, *,
                     max_followup_days=fs.DEFAULT_MAX_FOLLOWUP_DAYS) -> np.ndarray:
    """The federated AUC(t) grid (weeks), rebuilt on this cohort's events.

    Same rule as the federated apps: integer weeks between the 25th and 75th
    percentile event week, thinned to 25 points and kept strictly inside the
    administrative censoring cap. Empty when the cohort has no event.
    """
    frame = pd.DataFrame({"duration": duration, "event": event})
    try:
        return compute_horizon_grid(frame, duration_col="duration", event_col="event",
                                    admin_censor_days=max_followup_days)
    except ValueError:
        return np.zeros(0)


def valid_horizons(duration, grid) -> np.ndarray:
    """Grid weeks the sample supports, behind the federated coverage gates.

    A week must lie strictly between the shortest and longest follow-up
    (in weeks), at least 2 must survive, and they must cover at least half
    the grid; otherwise nothing is scored.  Depends on durations only, so
    every score on one sample shares the same horizons.
    """
    units = to_auc_units(duration)
    grid = np.asarray(grid, dtype=float)
    if not units.size or not grid.size:
        return np.zeros(0)
    valid = grid[(grid > units.min()) & (grid < units.max())]
    if len(valid) < MIN_IPCW_VALID_HORIZONS:
        return np.zeros(0)
    if len(valid) / len(grid) < MIN_IPCW_TIMELINE_COVERAGE:
        return np.zeros(0)
    return valid


def _auc_t(units, event, score, grid, valid) -> tuple[np.ndarray, float]:
    """Per-horizon AUC and their mean, scored the way the federated apps do.

    A 1-D score (Cox, XGBoost) is one sksurv call whose mean is sksurv's.  A
    2-D score (DeepHit CIF(h), one column per grid week) is one call per
    horizon on that week's column, and the mean uses sksurv's Kaplan-Meier
    weighting; it is NaN unless every horizon scored.
    """
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.nonparametric import SurvivalFunctionEstimator
    from sksurv.util import Surv

    y = Surv.from_arrays(event=event, time=units)
    score = np.asarray(score, dtype=float)
    auc_t = np.full(len(valid), np.nan)
    if score.ndim == 1:
        try:
            auc, mean = cumulative_dynamic_auc(y, y, score, valid)
            return np.asarray(auc, dtype=float), float(mean)
        except (ValueError, ArithmeticError):
            return auc_t, float("nan")
    columns = np.searchsorted(np.asarray(grid, dtype=float), valid)
    for i, (h, col) in enumerate(zip(valid, columns)):
        try:
            auc_t[i] = float(np.asarray(
                cumulative_dynamic_auc(y, y, score[:, col], np.array([h]))[0]).reshape(-1)[0])
        except (ValueError, ArithmeticError):
            pass
    if not np.isfinite(auc_t).all():
        return auc_t, float("nan")
    s = SurvivalFunctionEstimator().fit(y).predict_proba(valid)
    d = -np.diff(np.r_[1.0, s])
    return auc_t, float((auc_t * d).sum() / (1.0 - s[-1]))


def mean_auc(duration, event, score, grid) -> float:
    """IPCW cumulative/dynamic mean AUC(t) on the week ``grid``.

    Censoring is estimated on this sample.  ``score`` is 1-D, or for DeepHit
    a CIF(h) matrix with one column per grid week.  NaN when the sample fails
    :func:`valid_horizons`' gates.
    """
    event = np.asarray(event).astype(bool)
    valid = valid_horizons(duration, grid)
    if not valid.size or not event.any():
        return float("nan")
    return _auc_t(to_auc_units(duration), event, score, grid, valid)[1]


def estimable_horizons(duration, event, horizons_days) -> list:
    """Day horizons with an event at or before them and follow-up beyond them."""
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event).astype(bool)
    if not len(duration):
        return []
    return [h for h in horizons_days
            if (event & (duration <= h)).any() and h < duration.max()]


def fixed_horizon_mean_auc(duration, event, risk, horizons_days) -> float:
    """Mean AUC(t) over fixed day horizons; the checklist path only.

    The federated runs score no checklist AUC(t), so checklists keep their
    own model horizon.  NaN when any horizon is inestimable here.
    """
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv

    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event).astype(bool)
    horizons = list(horizons_days)
    if not horizons or estimable_horizons(duration, event, horizons) != horizons:
        return float("nan")
    y = Surv.from_arrays(event=event, time=duration)
    try:
        return float(cumulative_dynamic_auc(
            y, y, np.asarray(risk, dtype=float), np.asarray(horizons, dtype=float))[1])
    except Exception:
        return float("nan")


def _bootstrap(duration, event, risks: dict[str, np.ndarray], n_boot: int, seed: int, metric):
    rng = np.random.default_rng(seed)
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=int)
    n = len(duration)
    out = {k: np.full(n_boot, np.nan) for k in risks}
    for b in range(n_boot):
        # Stratified by event status: every draw keeps the observed event count.
        idx = stratified_indices(event, rng)
        if event[idx].sum() < 1:
            continue
        for k, r in risks.items():
            out[k][b] = metric(duration[idx], event[idx], np.asarray(r)[idx])
    return out


def bootstrap_c(duration, event, risks: dict[str, np.ndarray], n_boot: int, seed: int):
    """Patient-bootstrap Harrell's C for each score, resampling rows jointly.

    Joint resampling makes the paired differences between scores valid.
    Draws are stratified by event status (events and censored resampled
    separately), so each keeps the observed event count.
    Returns ``{name: array of n_boot C values}``.
    """
    return _bootstrap(duration, event, risks, n_boot, seed, harrell_c)


def bootstrap_mean_auc(duration, event, risks: dict[str, np.ndarray], grid,
                       n_boot: int, seed: int):
    """Patient-bootstrap mean AUC(t), resampling rows jointly as in bootstrap_c.

    The grid is fixed (built on the full sample); the support filter, the
    coverage gates and censoring are reapplied in each resample.  The valid
    horizons depend on durations only, so paired scores share them.  The
    same seed draws the same resamples as bootstrap_c.
    """
    grid = np.asarray(grid, dtype=float)
    return _bootstrap(duration, event, risks, n_boot, seed,
                      lambda d, e, r: mean_auc(d, e, r, grid))


def bootstrap_fixed_horizon_mean_auc(duration, event, risks: dict[str, np.ndarray],
                                     horizons_days, n_boot: int, seed: int):
    """:func:`bootstrap_mean_auc` for the fixed day horizons of a checklist."""
    horizons = list(horizons_days)
    return _bootstrap(duration, event, risks, n_boot, seed,
                      lambda d, e, r: fixed_horizon_mean_auc(d, e, r, horizons))


def _ci(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def cox_slope(duration, event, risk) -> dict:
    """Hazard ratio of the endpoint per SD of the transported risk score."""
    from lifelines import CoxPHFitter

    risk = np.asarray(risk, dtype=float)
    sd = risk.std()
    out = {"hr_per_sd": np.nan, "hr_per_sd_lo": np.nan,
           "hr_per_sd_hi": np.nan, "hr_per_sd_p": np.nan}
    if np.asarray(event).sum() < 2 or not sd > 0:
        return out
    df = pd.DataFrame({"T": duration, "E": event, "z": (risk - risk.mean()) / sd})
    try:
        cph = CoxPHFitter().fit(df, "T", "E")
    except Exception:
        return out
    s = cph.summary.loc["z"]
    out.update({
        "hr_per_sd": float(s["exp(coef)"]),
        "hr_per_sd_lo": float(s["exp(coef) lower 95%"]),
        "hr_per_sd_hi": float(s["exp(coef) upper 95%"]),
        "hr_per_sd_p": float(s["p"]),
    })
    return out


def ipcw_metrics(duration, event, risk, grid, *, auc_score=None) -> tuple[dict, pd.DataFrame]:
    """Uno's C and AUC(t) on the federated week grid, censoring from this cohort.

    External validation has no training cohort to borrow a censoring
    distribution from, so the local cohort supplies it.  ``risk`` (1-D) gives
    Uno's C; ``auc_score`` (default ``risk``) gives AUC(t) and may be DeepHit's
    CIF(h) matrix, which also yields Brier(t) on ``1 - CIF(h)`` and the
    integrated Brier.  Rows are written only for horizons that pass
    :func:`valid_horizons`; when the gates fail every metric is NaN.
    """
    columns = ["horizon_time_unit", "horizon_days", "auc", "n_cases"]
    grid = np.asarray(grid, dtype=float)
    summary = {"uno_c": np.nan, "mean_auc": np.nan,
               "n_auc_horizons_requested": int(grid.size),
               "n_auc_horizons_valid": 0, "note": ""}
    try:
        from sksurv.metrics import brier_score, concordance_index_ipcw
        from sksurv.util import Surv
    except ModuleNotFoundError:
        summary["note"] = "sksurv not installed"
        return summary, pd.DataFrame(columns=columns)

    units = to_auc_units(duration)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=float)
    score = risk if auc_score is None else np.asarray(auc_score, dtype=float)
    deephit = score.ndim == 2
    if deephit:
        summary["ibs"] = np.nan
        columns.append("brier")
    valid = valid_horizons(duration, grid)
    if not event.any():
        summary["note"] = "no events"
        return summary, pd.DataFrame(columns=columns)
    if not valid.size:
        summary["note"] = ("no horizon grid" if not grid.size
                           else "AUC(t) coverage gates failed")
        return summary, pd.DataFrame(columns=columns)
    summary["n_auc_horizons_valid"] = int(valid.size)

    y = Surv.from_arrays(event=event, time=units)
    try:
        summary["uno_c"] = float(concordance_index_ipcw(y, y, risk, tau=float(valid.max()))[0])
    except Exception as exc:
        summary["note"] += f"uno_c: {exc}; "
    auc_t, summary["mean_auc"] = _auc_t(units, event, score, grid, valid)
    auc_df = pd.DataFrame({
        "horizon_time_unit": valid.astype(int),
        "horizon_days": (valid * DEFAULT_AUC_TIME_UNIT_DAYS).astype(int),
        "auc": auc_t,
        "n_cases": [int((event & (units <= h)).sum()) for h in valid],
    })
    if deephit:
        cols = np.searchsorted(grid, valid)
        brier_t = np.full(len(valid), np.nan)
        for i, (h, col) in enumerate(zip(valid, cols)):
            try:
                surv = (1.0 - np.clip(score[:, col], 0.0, 1.0)).reshape(-1, 1)
                brier_t[i] = float(np.asarray(
                    brier_score(y, y, surv, np.array([h]))[1]).reshape(-1)[0])
            except (ValueError, ArithmeticError):
                pass
        auc_df["brier"] = brier_t
        if np.isfinite(brier_t).all():
            summary["ibs"] = float(np.trapezoid(brier_t, valid) / (valid[-1] - valid[0]))
    return summary, auc_df


def fixed_horizon_ipcw_metrics(duration, event, risk, horizons_days) -> tuple[dict, pd.DataFrame]:
    """Uno's C and AUC(t) at fixed day horizons; the checklist path only.

    Horizons with no event before them, or at/after the last follow-up, are
    inestimable and skipped.
    """
    empty = pd.DataFrame(columns=["horizon_days", "auc", "n_cases"])
    try:
        from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
        from sksurv.util import Surv
    except ModuleNotFoundError:
        return {"uno_c": np.nan, "mean_auc": np.nan, "note": "sksurv not installed"}, empty

    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=float)
    y = Surv.from_arrays(event=event, time=duration)

    ok = estimable_horizons(duration, event, horizons_days)
    summary = {"uno_c": np.nan, "mean_auc": np.nan, "note": ""}
    if not ok:
        summary["note"] = "no estimable horizon"
        return summary, empty

    try:
        summary["uno_c"] = float(concordance_index_ipcw(y, y, risk, tau=max(ok))[0])
    except Exception as exc:
        summary["note"] += f"uno_c: {exc}; "
    try:
        auc, mean_auc = cumulative_dynamic_auc(y, y, risk, np.asarray(ok, dtype=float))
        summary["mean_auc"] = float(mean_auc)
        auc_df = pd.DataFrame({
            "horizon_days": ok,
            "auc": auc,
            "n_cases": [int((event & (duration <= h)).sum()) for h in ok],
        })
    except Exception as exc:
        summary["note"] += f"auc: {exc}; "
        auc_df = empty
    return summary, auc_df


def ipcw_brier(duration, event, probability, horizon_days) -> float:
    """Brier score using the local cohort's censoring distribution."""
    if horizon_days not in estimable_horizons(duration, event, [horizon_days]):
        return float("nan")
    try:
        from sksurv.metrics import brier_score
        from sksurv.util import Surv

        y = Surv.from_arrays(event=np.asarray(event, dtype=bool),
                             time=np.asarray(duration, dtype=float))
        survival = 1.0 - np.asarray(probability, dtype=float)
        return float(brier_score(y, y, survival, np.asarray([horizon_days], dtype=float))[1][0])
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def evaluate_transfer(
    local: pd.DataFrame,
    bundles: dict[str, dict],
    *,
    endpoints=DEFAULT_ENDPOINTS,
    lab_mapping: dict[str, str],
    exclusion: str = "none",
    landmarks: tuple[int, ...] | None = None,
    horizons_days=DEFAULT_HORIZONS_DAYS,
    n_bootstrap: int = 200,
    seed: int = 0,
    max_followup_days: int | None = fs.DEFAULT_MAX_FOLLOWUP_DAYS,
    baseline_fallback: dict[str, str] | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame | list]:
    """Score every bundle model on every endpoint and evaluate it.

    Each (endpoint, landmark) frame is built once and shared by every bundle
    and config, so the full and baseline models are compared on the same
    patients and their bootstrap is paired. Harrell's C and mean AUC(t) share
    the same resamples, and the baseline difference ``delta_auc_vs_baseline``
    is paired.

    AUC(t) follows the federated runs: the week grid is rebuilt on each
    (endpoint, landmark) frame (:func:`auc_horizon_grid`) and gated by
    :func:`valid_horizons`.  DeepHit gets one row per model: ``risk_score``
    and the C-index use CIF_total, as the federated C does, and AUC(t) scores
    CIF(h) at each grid week.  A survival tree's risk is its leaf rate and its
    AUC(t) scores the leaf KM failure ``1 - S_leaf(t)`` per grid week (the
    federated grading); its score rows carry the ``leaf`` id.  ``horizons_days`` only selects the checklist
    models to evaluate, each at its own model horizon.

    ``baseline_fallback`` maps a bundle stem that ships no age-only model to
    a donor stem whose ``baseline`` it is compared against (``baseline_bundle``
    names the one used). An age-only model's discrimination depends only on
    how it ranks age, so the donor family's age model stands in for the
    missing one.
    """
    unknown = {s for pair in (baseline_fallback or {}).items() for s in pair} - set(bundles)
    if unknown:
        raise ValueError(f"baseline_fallback names unknown bundles: {sorted(unknown)}")
    all_landmarks = sorted({
        int(m["landmark_days"]) for b in bundles.values() for m in b["models"]
    })
    if landmarks is not None:
        all_landmarks = [lm for lm in all_landmarks if lm in landmarks]

    scores, metrics, auc_rows, coverage, units, prep_stats = [], [], [], [], [], []

    for endpoint in endpoints:
        long_df, stats = to_federated_long(local, endpoint, lab_mapping)
        long_df, excl = fs.apply_exclusion(long_df, exclusion)
        stats["exclusion"] = excl
        prep_stats.append(stats)
        if verbose:
            print(
                f"\n[transfer] endpoint={endpoint}: {stats['n_patients']:,} patients, "
                f"{stats['n_patients_event']:,} with an event "
                f"({stats['n_patients_event_undated']:,} undated -> excluded); "
                f"exclusion={exclusion} kept {excl['n_patients_after']:,}"
            )

        for lm in all_landmarks:
            wide, lm_stats = fs.build_landmark_frame(
                long_df, lm, max_followup_days=max_followup_days
            )
            if wide.empty:
                continue
            duration = wide[fs.DURATION_COL].to_numpy(dtype=float)
            event = wide[fs.EVENT_COL].to_numpy(dtype=int)
            # Risk-set attrition for this endpoint and landmark; the counts
            # reconcile exactly: n_cohort - every n_excluded_* = n_patients.
            attrition = {
                "n_cohort": int(stats["n_patients"]),
                "n_excluded_undated_event": int(stats["n_patients_event_undated"]),
                "n_excluded_cohort_exclusion": int(excl["n_patients_excluded"]),
                "n_excluded_no_anchor_or_age": int(excl["n_patients_after"])
                - int(lm_stats["n_patients_before"]),
                "n_excluded_event_or_censor_by_landmark": int(
                    lm_stats["n_dropped_non_positive_duration"]),
            }
            if attrition["n_cohort"] - sum(v for k, v in attrition.items()
                                           if k.startswith("n_excluded_")) != len(wide):
                raise RuntimeError(f"Risk-set attrition does not reconcile for {endpoint} "
                                   f"at landmark {lm}: {attrition}, n_patients={len(wide)}")
            if verbose:
                print(
                    f"[transfer]   landmark {lm}d: {len(wide):,} at risk, "
                    f"{int(event.sum()):,} incident events "
                    f"(dropped {lm_stats['n_dropped_non_positive_duration']:,} with "
                    f"event/censoring at or before the landmark)"
                )

            grid = auc_horizon_grid(duration, event, max_followup_days=max_followup_days)
            # The key includes the exported arm and model horizon; a checklist
            # also carries its evaluation horizon.  ``auc_scores`` holds what
            # AUC(t) scores: the risk itself, or DeepHit's CIF(h) on the grid.
            risks: dict[tuple, np.ndarray] = {}
            auc_scores: dict[tuple, np.ndarray] = {}
            details: dict[tuple, tuple[dict, dict, np.ndarray | None, np.ndarray | None]] = {}
            ids = wide[fs.ID_COL].tolist()
            for stem, bundle in bundles.items():
                for model in bundle["models"]:
                    if int(model["landmark_days"]) != lm:
                        continue
                    config = str(model.get("config"))
                    _, _, arm, model_horizon = model_identity(bundle, model)
                    family = bundle.get("model_family")
                    if model_horizon is not None and model_horizon not in horizons_days:
                        continue
                    predictions = []
                    extra_cols: dict[str, np.ndarray] = {}
                    if family == "dynamic_deephit":
                        if model["preprocessing"].get("input_kind") == "age":
                            got, cif = predict_cif(wide, model, ids=ids, age_col=fs.AGE_COL)
                        else:
                            got, cif = predict_cif(long_df, model, ids=ids,
                                                   cohort=wide, age_col=fs.AGE_COL)
                        if got != ids:
                            raise BundleError("DeepHit predictions are not aligned to landmark patients")
                        cif_h = (1.0 - deephit_survival(
                            cif, model, grid * DEFAULT_AUC_TIME_UNIT_DAYS).to_numpy(dtype=float)
                                 if grid.size else np.zeros((len(ids), 0)))
                        predictions.append((None, np.asarray(cif)[:, -1], None, None, cif_h))
                    elif family == "predictive_checklist":
                        pred = predict_checklist(wide, model)
                        score = pred["score"].to_numpy(dtype=float)
                        predictions.append((model_horizon, score,
                                            pred["probability"].to_numpy(dtype=float),
                                            pred["flag"].to_numpy(dtype=int), score))
                    elif family == SURVIVAL_TREE_FAMILY:
                        # Risk (and C) is the leaf rate; AUC(t) scores the leaf
                        # KM failure 1 - S_leaf(t) at each grid week, as the
                        # federated run grades the tree.
                        tree = FederatedSurvivalTree.from_model(model)
                        leaf = tree.apply(wide)
                        rate = {lid: float(lf["rate"]) for lid, lf in tree.leaves.items()}
                        risk = np.array([rate[int(k)] for k in leaf])
                        fail = (1.0 - tree.survival_at(leaf, grid * DEFAULT_AUC_TIME_UNIT_DAYS)
                                .to_numpy(dtype=float) if grid.size else np.zeros((len(ids), 0)))
                        extra_cols = {"leaf": leaf}
                        predictions.append((None, risk, None, None, fail))
                    else:
                        risk = predict_risk(wide, bundle, model, age_col=fs.AGE_COL)
                        predictions.append((None, risk, None, None, risk))

                    for evaluation_horizon, risk, probability, flag, auc_score in predictions:
                        key = (stem, config, arm, model_horizon, evaluation_horizon)
                        if key in risks:
                            raise BundleError(f"duplicate transfer model identity: {key}")
                        risks[key] = risk
                        auc_scores[key] = auc_score
                        details[key] = (bundle, model, probability, flag)
                        block = pd.DataFrame({
                            "endpoint": endpoint, "bundle": stem,
                            "model_family": family, "landmark_days": lm,
                            "config": config, "training_arm": arm,
                            "model_horizon_days": model_horizon,
                            "evaluation_horizon_days": evaluation_horizon,
                            fs.ID_COL: ids, "risk_score": risk,
                            DURATION_COL: duration, EVENT_COL: event,
                        })
                        if probability is not None:
                            block["probability"] = probability
                        if flag is not None:
                            block["flag"] = flag
                        for name, values in extra_cols.items():
                            block[name] = values
                        scores.append(block)
                    if endpoint == endpoints[0]:
                        cov = fs.covariate_coverage(wide, model)
                        cov.insert(0, "config", config)
                        cov.insert(0, "training_arm", arm)
                        cov.insert(0, "model_horizon_days", model_horizon)
                        cov.insert(0, "landmark_days", lm)
                        cov.insert(0, "bundle", stem)
                        coverage.append(cov)
                        uc = unit_check(wide, model)
                        uc.insert(0, "config", config)
                        uc.insert(0, "training_arm", arm)
                        uc.insert(0, "model_horizon_days", model_horizon)
                        uc.insert(0, "landmark_days", lm)
                        uc.insert(0, "bundle", stem)
                        units.append(uc)

            keyed = {str(k): r for k, r in risks.items()}
            boot = bootstrap_c(
                duration, event, keyed, n_bootstrap, seed,
            ) if n_bootstrap > 0 else {}
            boot_auc = {}
            if n_bootstrap > 0:
                for key, score in auc_scores.items():
                    if key[-1] is not None:
                        boot_auc[str(key)] = bootstrap_fixed_horizon_mean_auc(
                            duration, event, {str(key): score}, [key[-1]],
                            n_bootstrap, seed,
                        )[str(key)]
                    else:
                        boot_auc[str(key)] = bootstrap_mean_auc(
                            duration, event, {str(key): score}, grid, n_bootstrap, seed,
                        )[str(key)]

            def _mean_auc(identity):
                if identity[-1] is not None:
                    return fixed_horizon_mean_auc(duration, event, auc_scores[identity],
                                                  [identity[-1]])
                return mean_auc(duration, event, auc_scores[identity], grid)

            for identity, risk in risks.items():
                stem, config, arm, model_horizon, evaluation_horizon = identity
                bundle, model, probability, flag = details[identity]
                row = {
                    "endpoint": endpoint, "bundle": stem,
                    "model_family": bundle.get("model_family"),
                    "analysis_label": bundle.get("analysis_label"),
                    "trained_endpoint": bundle.get("endpoint", "platinum"),
                    "landmark_days": lm, "config": config,
                    "training_arm": arm, "model_horizon_days": model_horizon,
                    "evaluation_horizon_days": evaluation_horizon,
                    "n_patients": int(len(wide)), "n_events": int(event.sum()),
                    **attrition,
                    "n_admin_censored": int(lm_stats["n_admin_censored"]),
                    "median_followup_days": float(np.median(duration)),
                    "c_index": harrell_c(duration, event, risk),
                }
                key = str(identity)
                if key in boot:
                    row["c_index_lo"], row["c_index_hi"] = _ci(boot[key])
                base_identity = (stem, "baseline", arm, model_horizon, evaluation_horizon)
                if base_identity not in risks and arm == "dynamic":
                    base_identity = (stem, "baseline", "landmark", model_horizon,
                                     evaluation_horizon)
                donor = (baseline_fallback or {}).get(stem)
                if base_identity not in risks and donor is not None:
                    base_identity = (donor, "baseline", arm, model_horizon, evaluation_horizon)
                base_key = str(base_identity)
                if config != "baseline" and base_identity in risks:
                    row["baseline_bundle"] = base_identity[0]
                    row["c_index_baseline"] = harrell_c(
                        duration, event, risks[base_identity]
                    )
                    row["delta_c_vs_baseline"] = row["c_index"] - row["c_index_baseline"]
                    if key in boot and base_key in boot:
                        diff = boot[key] - boot[base_key]
                        row["delta_c_lo"], row["delta_c_hi"] = _ci(diff)
                row.update(cox_slope(duration, event, risk))
                if evaluation_horizon is not None:
                    ipcw, auc_df = fixed_horizon_ipcw_metrics(duration, event, risk,
                                                              [evaluation_horizon])
                else:
                    ipcw, auc_df = ipcw_metrics(duration, event, risk, grid,
                                                auc_score=auc_scores[identity])
                row.update(ipcw)
                if probability is not None and evaluation_horizon is not None:
                    row["brier"] = ipcw_brier(duration, event, probability,
                                               evaluation_horizon)
                if key in boot_auc:
                    row["mean_auc_lo"], row["mean_auc_hi"] = _ci(boot_auc[key])
                if config != "baseline" and base_identity in risks:
                    row["mean_auc_baseline"] = _mean_auc(base_identity)
                    row["delta_auc_vs_baseline"] = row["mean_auc"] - row["mean_auc_baseline"]
                    if key in boot_auc and base_key in boot_auc:
                        diff = boot_auc[key] - boot_auc[base_key]
                        row["delta_auc_lo"], row["delta_auc_hi"] = _ci(diff)
                metrics.append(row)
                if not auc_df.empty:
                    auc_df.insert(0, "training_arm", arm)
                    auc_df.insert(0, "model_horizon_days", model_horizon)
                    auc_df.insert(0, "evaluation_horizon_days", evaluation_horizon)
                    auc_df.insert(0, "config", config)
                    auc_df.insert(0, "landmark_days", lm)
                    auc_df.insert(0, "bundle", stem)
                    auc_df.insert(0, "endpoint", endpoint)
                    auc_rows.append(auc_df)

                if verbose:
                    ci = (
                        f" [{row['c_index_lo']:.3f}, {row['c_index_hi']:.3f}]"
                        if np.isfinite(row.get("c_index_lo", np.nan)) else ""
                    )
                    delta = row.get("delta_c_vs_baseline")
                    extra = (
                        f", vs age-only {delta:+.3f}" if delta is not None
                        and np.isfinite(delta) else ""
                    )
                    auc_ci = (
                        f" [{row['mean_auc_lo']:.3f}, {row['mean_auc_hi']:.3f}]"
                        if np.isfinite(row.get("mean_auc_lo", np.nan)) else ""
                    )
                    d_auc = row.get("delta_auc_vs_baseline")
                    auc_extra = (
                        f", vs age-only {d_auc:+.3f}" if d_auc is not None
                        and np.isfinite(d_auc) else ""
                    )
                    print(
                        f"[transfer]     {stem} {config} {arm or ''} {evaluation_horizon or ''}: C={row['c_index']:.3f}{ci}"
                        f"{extra}; mean AUC(t)={row['mean_auc']:.3f}{auc_ci}{auc_extra}"
                        f", HR/SD={row['hr_per_sd']:.2f}"
                    )

    def _cat(frames):
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    return {
        "scores": _cat(scores),
        "metrics": pd.DataFrame(metrics),
        "auc_t": _cat(auc_rows),
        "coverage": _cat(coverage),
        "unit_check": _cat(units),
        "prep_stats": prep_stats,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Evaluate federated platinum models on local NEPC/AVPC endpoints."
    )
    ap.add_argument("--bundle", required=True, nargs="+", help="model bundle JSON(s)")
    ap.add_argument("--data", default=str(DEFAULT_DATA),
                    help="Stage-2 ADT long frame (longitudinal_prediction_data_adt.csv)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--endpoints", nargs="+", default=list(DEFAULT_ENDPOINTS),
                    choices=sorted(ENDPOINT_SOURCES))
    ap.add_argument("--lab-mapping", default=str(DEFAULT_LAB_MAPPING))
    ap.add_argument("--exclusion", default="none",
                    choices=["none", "pre_anchor_castrate"],
                    help="'none' is the full ADT cohort; match the bundle's analysis_label")
    ap.add_argument("--landmarks", default="", help="comma-separated; default all in bundles")
    ap.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS_DAYS)),
                    help="checklist model horizons to evaluate, days after the landmark; "
                         "other families use the federated week grid")
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-followup-days", type=int, default=fs.DEFAULT_MAX_FOLLOWUP_DAYS)
    args = ap.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    bundles = {}
    for path in args.bundle:
        bundle = load_bundle(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in bundles:
            raise BundleError(
                f"duplicate bundle filename {stem!r}; give the files distinct names "
                "before combining them in one transfer run"
            )
        label = str(bundle.get("analysis_label") or "")
        if ("noprecastrate" in label) != (args.exclusion == "pre_anchor_castrate"):
            print(
                f"[transfer] WARNING: {stem} has analysis_label={label!r} but "
                f"--exclusion={args.exclusion}; the cohort arms do not match"
            )
        bundles[stem] = bundle

    local = read_local_frame(args.data, args.endpoints)
    print(f"[transfer] read {len(local):,} rows, "
          f"{local[LOCAL_ID_COL].nunique():,} patients from {args.data}")

    landmarks = (
        tuple(int(x) for x in args.landmarks.split(",") if x.strip())
        if args.landmarks.strip() else None
    )
    horizons = tuple(float(h) for h in args.horizons.split(",") if h.strip())

    res = evaluate_transfer(
        local, bundles,
        endpoints=tuple(args.endpoints),
        lab_mapping=load_lab_mapping(args.lab_mapping),
        exclusion=args.exclusion, landmarks=landmarks, horizons_days=horizons,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
        max_followup_days=args.max_followup_days,
    )

    for name in ("scores", "metrics", "auc_t", "coverage", "unit_check"):
        frame = res[name]
        if frame.empty:
            continue
        out = os.path.join(args.output_dir, f"transfer_{name}.csv")
        frame.to_csv(out, index=False)
        print(f"[transfer] wrote {len(frame):,} rows -> {out}")

    flagged = res["unit_check"]
    if not flagged.empty and flagged["unit_flag"].any():
        bad = flagged.loc[flagged["unit_flag"], "covariate"].unique()
        print(
            f"[transfer] WARNING: {len(bad)} covariate(s) differ from the pooled "
            f"mean by >3x, likely a unit mismatch: {', '.join(sorted(bad)[:10])}"
        )

    with open(os.path.join(args.output_dir, "transfer_run.json"), "w") as fh:
        json.dump({
            "data": args.data,
            "bundles": {s: {"path": p, "model_family": b.get("model_family"),
                            "analysis_label": b.get("analysis_label"),
                            "xgboost_version": b.get("xgboost_version")}
                        for p, (s, b) in zip(args.bundle, bundles.items())},
            "endpoints": args.endpoints,
            "exclusion": args.exclusion,
            "landmarks": list(landmarks) if landmarks else None,
            "horizons_days": list(horizons),
            "auc_grid": "federated week grid rebuilt per endpoint and landmark",
            "n_bootstrap": args.n_bootstrap,
            "seed": args.seed,
            "max_followup_days": args.max_followup_days,
            "prep_stats": res["prep_stats"],
        }, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
