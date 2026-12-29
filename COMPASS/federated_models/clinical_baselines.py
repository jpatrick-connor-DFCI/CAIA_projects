"""Transferred COMPASS XGBoost score against local clinical baselines (Supplementary Figure S9).

Two analysis sets, each comparing the frozen no-DFCI XGBoost score with a Cox model
on age and one local clinical variable in the same patients:

    gleason   ADT clock, patients with a valid (2-10) Gleason score available
              before the landmark: Age + Gleason.
    somatic   sequencing clock (time zero = report date of the specimen closest
              to ADT start), sequenced patients: Age + TSG count, the number of
              TP53 / RB1 / PTEN with any alteration (0-3).

Every local model is endpoint-trained: fit directly to the endpoint it is
scored on (platinum, NEPC t1-t3 or AVPC) with stratified 5-fold
cross-validation, so each patient is scored by a model that did not see them.
The combined model adds the transferred score to the baseline's inputs; the
score is a fixed number computed at the other sites and only its weight is fit
here. Discrimination is the mean AUC(t) on the federated week grid with a
bootstrap stratified by event status; resamples are shared across the three
models of a cell, so differences are paired.

Notebook 04 calls ``run`` with the scores and clinical frames it already holds
(``res``, ``res_seq``, ``clinical``, ``clinical_seq``) and ``export`` writes the
aggregate table and figure_manifest.json that figures/reviewer_supplements.R
renders.

The alternative S9 (figures/alt_figure_run.R) adds two tables from ``run_detail``,
written by ``export_detail`` to their own folder (``clinical_baselines_detail/``):

    clinical_adjusted_hazard.csv   hazard ratio per SD of the transferred score in a
                                   Cox model with the baseline's inputs, and the
                                   likelihood-ratio test for adding the score
    clinical_risk_grid.csv         5-year cumulative incidence from day 180 in each
                                   clinical group x score third
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import federated_clinical_comparison as fcc  # noqa: E402  (puts the repo root on sys.path)
from survival_common import federated_endpoint_transfer as fet  # noqa: E402

FIGURE = "S9_clinical_baselines"
OUTPUT_SUBDIR = "clinical_baselines"
TABLE_FILE = "clinical_baselines.csv"
FAMILY = "xgboost_cox"
CONFIG = "both"
ENDPOINTS = ("platinum", "nepc_t1_t2_t3", "avpc")
LANDMARKS = (0, 180)
N_FOLDS, PENALIZER = 5, 0.01
N_BOOTSTRAP = 1000
GLEASON_RANGE = (2, 10)

SCORE = "compass"
# analysis set -> clock, baseline label and baseline inputs
SETS = {
    "gleason": {"clock": "adt", "baseline": "Age + Gleason", "inputs": ("age", "gleason")},
    "somatic": {"clock": "sequencing", "baseline": "Age + TSG count", "inputs": ("age", "tsg_count")},
}
MODELS = ("compass", "baseline", "combined")
# Alternative S9 detail.
DETAIL_FIGURE = "S9_clinical_baselines_detail"
DETAIL_SUBDIR = "clinical_baselines_detail"
HAZARD_FILE, GRID_FILE = "clinical_adjusted_hazard.csv", "clinical_risk_grid.csv"
HAZARD_COLUMNS = ["analysis_set", "clock", "endpoint", "landmark_days", "n", "events", "hazard_ratio", "lower", "upper",
                  "p_lrt", "note"]
GRID_COLUMNS = ["analysis_set", "clock", "endpoint", "landmark_days", "horizon_days", "clinical_group", "score_third",
                "n", "events", "probability", "lower", "upper"]
GRID_LANDMARK, GRID_HORIZON, GRID_MIN_PATIENTS = 180, 1825, 10      # the Figure 5 landmark and horizon
SCORE_THIRDS = ("Low", "Middle", "High")
# analysis set -> grouped input, right-closed bin edges and labels
GRID_GROUPS = {
    "gleason": ("gleason", (-np.inf, 7, 8, 10), ("\u22647", "8", "9\u201310")),
    "somatic": ("tsg_count", (-np.inf, 0, 1, 3), ("0", "1", "2\u20133")),
}
COLUMNS = [
    "analysis_set", "clock", "endpoint", "landmark_days", "model", "label", "n", "events",
    "mean_auc", "lower", "upper", "harrell_c", "delta", "delta_lower", "delta_upper", "p_boot",
    "gain_over_baseline", "gain_lower", "gain_upper", "gain_p_boot", "note",
]


def model_labels(name: str) -> dict[str, str]:
    baseline = SETS[name]["baseline"]
    return {"compass": "COMPASS XGBoost", "baseline": baseline, "combined": f"{baseline} + COMPASS"}


# --------------------------------------------------------------------------- #
# Analysis sets
# --------------------------------------------------------------------------- #
def _by_person(frame: pd.DataFrame) -> pd.DataFrame:
    ids = pd.to_numeric(frame[fcc.ID_COL], errors="raise").astype("int64")
    return frame.set_index(pd.Index(ids, name=fcc.ID_COL), verify_integrity=True)


def analysis_frame(name: str, scores: pd.DataFrame, clinical: pd.DataFrame, endpoint: str,
                   landmark: int, *, family: str = FAMILY, config: str = CONFIG) -> pd.DataFrame:
    """One row per patient of an analysis set: outcome, transferred score and baseline inputs.

    ``scores`` and ``clinical`` are on the set's clock (fet.evaluate_transfer
    scores and fcc.build_clinical_features). Rows keep the order of ``scores``,
    which fixes the cross-validation folds.
    """
    rows = scores[scores["endpoint"].eq(endpoint) & scores["landmark_days"].eq(landmark)
                  & scores["model_family"].eq(family) & scores["config"].eq(config)]
    if rows.empty:
        raise ValueError(f"{name}: no {family} {config!r} scores for {endpoint} at day {landmark}")
    try:
        rows = _by_person(rows)
    except ValueError as exc:
        raise ValueError(f"{name} {endpoint} day {landmark}: expected one {family} model; select one bundle") from exc
    d = pd.DataFrame({
        "event": pd.to_numeric(rows[fcc.EVENT_COL]),
        "duration_days": pd.to_numeric(rows[fcc.DURATION_COL]),
        SCORE: pd.to_numeric(rows["risk_score"]),
    })
    if d.isna().any().any() or not d["event"].isin([0, 1]).all() or (d["duration_days"] <= 0).any():
        raise ValueError(f"{name} {endpoint} day {landmark}: invalid scores, durations or events")
    d["event"] = d["event"].astype(int)
    c = _by_person(clinical[clinical["landmark_days"].eq(landmark)]).reindex(d.index)
    d["age"] = pd.to_numeric(c[fcc.AGE_COL], errors="coerce")
    if name == "gleason":
        g = pd.to_numeric(c[fcc.GLEASON_FEATURE], errors="coerce")
        keep = g.between(*GLEASON_RANGE) & g.eq(np.floor(g))
        return d[keep].assign(gleason=g[keep])
    if name == "somatic":
        status = c[list(fcc.TRIO_FEATURES)].apply(pd.to_numeric, errors="coerce")
        if c[fcc.HAS_SEQUENCING].isna().any() or status.isna().any().any():
            raise ValueError(f"somatic {endpoint} day {landmark}: a sequencing-clock patient has no specimen; "
                             "pass the sequencing-anchored scores and clinical frame")
        return d.assign(tsg_count=status.gt(0).sum(axis=1).astype(float))   # altered genes (0-3), not variants
    raise ValueError(f"Unknown analysis set: {name}")


# --------------------------------------------------------------------------- #
# Cross-validated local models
# --------------------------------------------------------------------------- #
def cox_scorer(train: pd.DataFrame, cols: list[str], penalizer: float = PENALIZER):
    """A function scoring new rows with a penalized Cox fit on ``train`` (median imputation, z-scaled)."""
    from lifelines import CoxPHFitter

    med = train[cols].median()
    if med.isna().any():
        raise ValueError(f"No observed {list(med.index[med.isna()])} in a training fold")
    x = train[cols].fillna(med)
    mu, sd = x.mean(), x.std(ddof=0).replace(0, 1.0)
    z = ((x - mu) / sd).assign(T=train["duration_days"].to_numpy(), E=train["event"].to_numpy())
    beta = CoxPHFitter(penalizer=penalizer).fit(z, "T", "E").params_.loc[cols].to_numpy()
    return lambda d: ((d[cols].fillna(med) - mu) / sd).to_numpy(float) @ beta


def out_of_fold_score(d: pd.DataFrame, cols, *, n_folds: int = N_FOLDS, penalizer: float = PENALIZER,
                      seed: int = 0) -> pd.Series:
    """Each patient is scored by a model fit to this endpoint in the other folds (stratified by event)."""
    from sklearn.model_selection import StratifiedKFold

    cols = list(cols)
    out = pd.Series(np.nan, index=d.index)
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for fit_rows, held_rows in folds.split(d, d["event"]):
        out.iloc[held_rows] = cox_scorer(d.iloc[fit_rows], cols, penalizer)(d.iloc[held_rows])
    return out


def _paired(diff: np.ndarray) -> tuple[float, float, float]:
    """Paired bootstrap interval and two-sided p-value for a difference in mean AUC(t)."""
    diff = diff[np.isfinite(diff)]
    tail = min((diff <= 0).sum(), (diff >= 0).sum())
    p = min(1.0, 2 * (tail + 1) / (len(diff) + 1)) if len(diff) >= 10 else np.nan
    return (*fet._ci(diff), p)


def compare_cell(d: pd.DataFrame, inputs, *, n_folds: int = N_FOLDS, penalizer: float = PENALIZER,
                 n_bootstrap: int = N_BOOTSTRAP, seed: int = 0) -> list[dict]:
    """Rows for the transferred score, the baseline and the combined model in one analysis cell.

    ``delta`` is the transferred score's mean AUC(t) minus the row's;
    ``gain_over_baseline`` the combined model's minus its baseline's. There is
    no event-count threshold. Keep the counts and reason if an estimate
    is undefined or a fit fails.
    """
    base = {"n": len(d), "events": int(d["event"].sum())}
    rows = {m: {"model": m, **base} for m in MODELS}
    if not base["events"]:
        for row in rows.values():
            row["note"] = "no events"
        return list(rows.values())
    risks = {SCORE: d[SCORE].to_numpy(float)}
    for model, cols in (("baseline", list(inputs)), ("combined", [*inputs, SCORE])):
        try:
            scored = out_of_fold_score(d, cols, n_folds=n_folds, penalizer=penalizer, seed=seed)
        except Exception as exc:        # a fold that cannot be fit leaves the model out, visibly
            rows[model]["note"] = f"not fit ({type(exc).__name__}: {exc})"
            continue
        if scored.isna().any():
            rows[model]["note"] = "not fit (missing out-of-fold scores)"
            continue
        risks[model] = scored.to_numpy(float)
    t, e = d["duration_days"].to_numpy(float), d["event"].to_numpy(int)
    grid = fet.auc_horizon_grid(t, e)
    # A sparse resample may have no cases by an early horizon, yielding 0/0
    # in the ROC calculation. _ci and _paired use only finite draws.
    with np.errstate(invalid="ignore"):
        boot = fet.bootstrap_mean_auc(t, e, risks, grid, n_bootstrap, seed) if n_bootstrap else {}
    point = {m: fet.mean_auc(t, e, r, grid) for m, r in risks.items()}
    for model in risks:
        row = rows[model]
        row["mean_auc"] = point[model]
        try:
            row["harrell_c"] = fet.harrell_c(t, e, risks[model])
        except ZeroDivisionError:  # no comparable pairs
            row["harrell_c"] = np.nan
        if not np.isfinite(point[model]):
            row["note"] = "mean AUC(t) unavailable on the follow-up grid"
            continue
        if n_bootstrap:
            row["lower"], row["upper"] = fet._ci(boot[model])
        if model != SCORE and np.isfinite(point[SCORE]):
            row["delta"] = point[SCORE] - point[model]
            if n_bootstrap:
                row["delta_lower"], row["delta_upper"], row["p_boot"] = _paired(boot[SCORE] - boot[model])
    if all(np.isfinite(point.get(m, np.nan)) for m in ("combined", "baseline")):
        row = rows["combined"]
        row["gain_over_baseline"] = point["combined"] - point["baseline"]
        if n_bootstrap:
            row["gain_lower"], row["gain_upper"], row["gain_p_boot"] = _paired(boot["combined"] - boot["baseline"])
    return list(rows.values())


def run(scores_adt: pd.DataFrame, scores_seq: pd.DataFrame, clinical: pd.DataFrame,
        clinical_seq: pd.DataFrame, *, endpoints=ENDPOINTS, landmarks=LANDMARKS, family: str = FAMILY,
        n_folds: int = N_FOLDS, penalizer: float = PENALIZER,
        n_bootstrap: int = N_BOOTSTRAP, seed: int = 0) -> pd.DataFrame:
    """The S9 table: analysis set x endpoint x landmark x model (transferred score, baseline, combined)."""
    sources = {"adt": (scores_adt, clinical), "sequencing": (scores_seq, clinical_seq)}
    out = []
    for name, spec in SETS.items():
        scores, clin = sources[spec["clock"]]
        labels = model_labels(name)
        for endpoint in endpoints:
            for landmark in landmarks:
                d = analysis_frame(name, scores, clin, endpoint, int(landmark), family=family)
                for row in compare_cell(d, spec["inputs"], n_folds=n_folds, penalizer=penalizer,
                                        n_bootstrap=n_bootstrap, seed=seed):
                    out.append({"analysis_set": name, "clock": spec["clock"], "endpoint": endpoint,
                                "landmark_days": int(landmark), "label": labels[row["model"]], **row})
    return pd.DataFrame(out).reindex(columns=COLUMNS)


# --------------------------------------------------------------------------- #
# Alternative S9 detail: adjusted hazard ratio and risk grid
# --------------------------------------------------------------------------- #
def adjusted_hazard(d: pd.DataFrame, inputs) -> dict:
    """Hazard ratio per SD of the transferred score, adjusted for the baseline's inputs.

    One unpenalized Cox model on every patient of the cell (inputs median-imputed
    as in the baseline). ``p_lrt`` is the likelihood-ratio test against the model
    without the score. Keep the counts and reason if a fit fails.
    """
    from lifelines import CoxPHFitter
    from scipy.stats import chi2

    row = {"n": len(d), "events": int(d["event"].sum())}
    if not row["events"]:
        return {**row, "note": "no events"}
    cols = list(inputs)
    x = d[cols].fillna(d[cols].median()).assign(
        score=(d[SCORE] - d[SCORE].mean()) / d[SCORE].std(ddof=0), T=d["duration_days"], E=d["event"])
    try:
        full = CoxPHFitter().fit(x, "T", "E")
        base = CoxPHFitter().fit(x.drop(columns="score"), "T", "E")
    except Exception as exc:
        return {**row, "note": f"not fit ({type(exc).__name__}: {exc})"}
    s = full.summary.loc["score"]
    statistic = max(2 * (full.log_likelihood_ - base.log_likelihood_), 0.0)
    return {**row, "hazard_ratio": float(s["exp(coef)"]), "lower": float(s["exp(coef) lower 95%"]),
            "upper": float(s["exp(coef) upper 95%"]), "p_lrt": float(chi2.sf(statistic, 1))}


def risk_grid(d: pd.DataFrame, name: str, *, horizon: int = GRID_HORIZON,
              min_patients: int = GRID_MIN_PATIENTS) -> list[dict]:
    """Cumulative incidence at ``horizon`` in each clinical group x score third of one analysis cell.

    Thirds of the transferred score are cut within the cell (ties broken by row
    order). A cell with fewer than ``min_patients`` patients keeps its counts only.
    """
    from reviewer_v3 import event_probability

    column, edges, labels = GRID_GROUPS[name]
    group = pd.cut(d[column], edges, labels=labels)
    third = pd.qcut(d[SCORE].rank(method="first"), 3, labels=SCORE_THIRDS)
    rows = []
    for g in labels:
        for s in SCORE_THIRDS:
            cell = d[(group == g) & (third == s)]
            row = {"clinical_group": g, "score_third": s, "n": len(cell), "events": int(cell["event"].sum())}
            if len(cell) >= min_patients:
                p = event_probability(cell.assign(cell=0), "cell", horizon).iloc[0]
                row.update(probability=p["probability"], lower=p["lower"], upper=p["upper"])
            rows.append(row)
    return rows


def run_detail(scores_adt: pd.DataFrame, scores_seq: pd.DataFrame, clinical: pd.DataFrame,
               clinical_seq: pd.DataFrame, *, endpoints=ENDPOINTS, landmarks=LANDMARKS,
               family: str = FAMILY) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(adjusted hazard, risk grid) on the analysis cells of ``run``; the grid at ``GRID_LANDMARK`` only."""
    sources = {"adt": (scores_adt, clinical), "sequencing": (scores_seq, clinical_seq)}
    hazard, grid = [], []
    for name, spec in SETS.items():
        scores, clin = sources[spec["clock"]]
        for endpoint in endpoints:
            for landmark in landmarks:
                key = {"analysis_set": name, "clock": spec["clock"], "endpoint": endpoint, "landmark_days": int(landmark)}
                d = analysis_frame(name, scores, clin, endpoint, int(landmark), family=family)
                hazard.append({**key, **adjusted_hazard(d, spec["inputs"])})
                if int(landmark) == GRID_LANDMARK:
                    grid += [{**key, "horizon_days": GRID_HORIZON, **row} for row in risk_grid(d, name)]
    return pd.DataFrame(hazard).reindex(columns=HAZARD_COLUMNS), pd.DataFrame(grid).reindex(columns=GRID_COLUMNS)


def export_detail(out_dir, hazard: pd.DataFrame, grid: pd.DataFrame, **metadata) -> dict:
    """Write the two detail tables, then figure_manifest.json (md5 per file) last."""
    from reviewer_v3 import write_figure_manifest

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hazard.to_csv(out_dir / HAZARD_FILE, index=False)
    grid.to_csv(out_dir / GRID_FILE, index=False)
    return write_figure_manifest(
        out_dir, [HAZARD_FILE, GRID_FILE], figure=DETAIL_FIGURE, config=CONFIG, model_family=FAMILY,
        landmarks=sorted(int(x) for x in hazard["landmark_days"].unique()), endpoints=list(dict.fromkeys(hazard["endpoint"])),
        grid_landmark=GRID_LANDMARK, grid_horizon_days=GRID_HORIZON, grid_min_patients=GRID_MIN_PATIENTS,
        grid_groups={k: list(v[2]) for k, v in GRID_GROUPS.items()}, score_thirds=list(SCORE_THIRDS), **metadata)


def export(out_dir, table: pd.DataFrame, *, n_bootstrap: int, seed: int, n_folds: int = N_FOLDS,
           penalizer: float = PENALIZER, **metadata) -> dict:
    """Write the aggregate table, then figure_manifest.json (md5 per file) last.

    Pass the settings ``run`` was called with; the figure caption quotes them.
    """
    from reviewer_v3 import write_figure_manifest   # federated_models/ is on sys.path (set above)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / TABLE_FILE, index=False)
    return write_figure_manifest(
        out_dir, [TABLE_FILE], figure=FIGURE, landmarks=sorted(int(x) for x in table["landmark_days"].unique()),
        config=CONFIG, model_family=FAMILY, endpoints=list(dict.fromkeys(table["endpoint"])),
        analysis_sets={k: {"clock": v["clock"], "baseline": v["baseline"]} for k, v in SETS.items()},
        n_bootstrap=int(n_bootstrap), seed=int(seed), n_folds=int(n_folds), penalizer=float(penalizer),
        min_events=0, **metadata)
