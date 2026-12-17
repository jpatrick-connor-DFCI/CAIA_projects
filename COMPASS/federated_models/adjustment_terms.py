"""Elastic-net Cox / XGBoost with and without adjustment terms at inference.

rhino_data_v3 ships, next to each regular model folder, a refit fitted with
``adjust_only_mode="drop"`` in ``<pool>/<family>_wo_adjustment_terms/``.  The
adjustment terms (lab ``n_observations`` counts, ``__missing`` indicators and
static covariates) are fit during training and then dropped, so the shipped
bundle's ``covariate_cols`` hold only the predictors and it scores with the
ordinary :mod:`survival_common.federated_inference` path.

Since 2026-12-16 these refits are the **primary** elastic-net Cox and XGBoost
models everywhere (``PRIMARY = "without"``): Figure 4 (federated), notebook 04's
transfer run (Figure 5, S6/S6a, S7-S9, Figure 6 and every reader of
``transfer_scores.csv``).  The regular models, which keep the adjustment terms at
inference, are the comparator in Supplementary Figure S10 only.  Dynamic DeepHit
and the predictive checklists have no refit and are used as delivered.

=========================  ==========  ========
refit delivered            w_DFCI      no_DFCI
=========================  ==========  ========
elastic-net Cox            cluster*    yes
XGBoost                    yes         yes
=========================  ==========  ========

* On the cluster, not in the local 2026-12-16 copy. A missing pool x family keeps
  its S10 row empty (``delivered=False``, an empty placeholder slot); Figure 4 and
  notebook 04 refuse to fall back to the regular model.

Notebook 04 (last section) uses this module to

* compile the federated held-out test metrics of both versions for both training
  pools (``federated_heldout_metrics.csv``),
* score the no-DFCI regular (comparator) models on the DFCI cohort with the same
  frames, seed and bootstrap as the Figure 5 run, next to the primary models'
  rows (``transfer_metrics.csv``), and
* compare the two on the same bootstrap resamples (``transfer_paired_delta.csv``),

then writes ``figure_manifest.json`` for ``figures/reviewer_supplements.R``.
Only aggregate rows are written; patient scores stay in memory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from survival_common import federated_endpoint_transfer as fet
from survival_common import federated_scoring as fs

WO_SUFFIX = "_wo_adjustment_terms"
# Which version is the primary model ("without" = the *_wo_adjustment_terms refits).
# Mirrors FEDERATED_PRIMARY_ADJUSTMENT in figures/figure_workflow.R and prepare_figure_data.py.
PRIMARY = "without"
COMPARATOR = "with" if PRIMARY == "without" else "without"
FIGURE = "S10_models_with_adjustment_terms"
OUTPUT_SUBDIR = "adjustment_terms"
FAMILY_DIRS = {"elastic_net_cox": "elastic_net", "xgboost_cox": "xgboost"}
BUNDLE_FILES = {"elastic_net_cox": "cox_federated_elasticnet_model_adt.json",
                "xgboost_cox": "xgboost_federated_model_adt.json"}
METRIC_FILES = {"elastic_net_cox": "cox_federated_elasticnet_metrics_adt.csv",
                "xgboost_cox": "xgboost_federated_metrics_adt.csv"}
POOLS = ("w_DFCI", "no_DFCI")
ADJUSTMENTS = ("with", "without")
CONFIGS = ("both", "baseline")
LANDMARKS = (0, 180)
FIGURE_ENDPOINTS = ("platinum", "nepc_t1_t2_t3", "avpc")
FILES = ("federated_heldout_metrics.csv", "transfer_metrics.csv", "transfer_paired_delta.csv")

HELDOUT_COLUMNS = ("n_train_val", "n_test", "n_events_train_val", "n_events_test", "test_c_index",
                   "test_c_index_ci_lower", "test_c_index_ci_upper", "test_mean_auc_t",
                   "test_mean_auc_t_ci_lower", "test_mean_auc_t_ci_upper", "test_integrated_brier",
                   "test_bootstrap_samples", "test_ci_method", "n_covariates", "n_adjust_only",
                   "adjust_only_mode")
TRANSFER_COLUMNS = ("n_patients", "n_events", "c_index", "c_index_lo", "c_index_hi", "mean_auc",
                    "mean_auc_lo", "mean_auc_hi", "uno_c", "mean_auc_baseline", "delta_auc_vs_baseline",
                    "delta_auc_lo", "delta_auc_hi", "hr_per_sd", "hr_per_sd_lo", "hr_per_sd_hi",
                    "n_auc_horizons_valid")


def is_wo_adjustment_path(path, root) -> bool:
    """True when ``path`` lies in a ``*_wo_adjustment_terms`` folder under ``root``."""
    return any(part.endswith(WO_SUFFIX) for part in Path(path).relative_to(root).parts)


def is_regular_family_path(path, root) -> bool:
    """True when ``path`` lies in a regular ``<pool>/elastic_net/`` or ``<pool>/xgboost/`` folder."""
    parts = Path(path).relative_to(root).parts
    return any(a in POOLS and b in FAMILY_DIRS.values() for a, b in zip(parts, parts[1:]))


def is_comparator_path(path, root, primary: str = PRIMARY) -> bool:
    """True for the non-primary copy of an elastic-net / XGBoost model (same file names).

    Notebook 04's bundle search skips these folders; only the S10 section reads them.
    """
    if primary not in ADJUSTMENTS:
        raise ValueError(f"unknown primary adjustment {primary!r}")
    return is_regular_family_path(path, root) if primary == "without" else is_wo_adjustment_path(path, root)


def check_primary_paths(family: str, paths, root, primary: str = PRIMARY) -> None:
    """Refuse a primary elastic-net / XGBoost bundle that is not the expected version."""
    if family not in FAMILY_DIRS:
        return
    if not paths:
        raise FileNotFoundError(f"no {family} bundle {'without' if primary == 'without' else 'with'} adjustment "
                                f"terms under {root}; expected {model_dir(root, 'no_DFCI', family, primary)}")
    wrong = [p for p in paths if is_wo_adjustment_path(p, root) != (primary == "without")]
    if wrong:
        raise ValueError(f"{family}: not the primary ({primary} adjustment terms) version: {wrong}")


def model_dir(root, pool: str, family: str, adjustment: str) -> Path:
    if pool not in POOLS or family not in FAMILY_DIRS or adjustment not in ADJUSTMENTS:
        raise ValueError(f"unknown pool/family/adjustment: {pool!r}, {family!r}, {adjustment!r}")
    return Path(root) / pool / (FAMILY_DIRS[family] + (WO_SUFFIX if adjustment == "without" else ""))


def bundle_paths(root, pool: str = "no_DFCI", adjustment: str = COMPARATOR) -> dict[str, Path]:
    """Delivered bundles of one pool and version, by family (a family not delivered is absent)."""
    paths = {f: model_dir(root, pool, f, adjustment) / BUNDLE_FILES[f] for f in FAMILY_DIRS}
    return {f: p for f, p in paths.items() if p.is_file()}


def heldout_metrics(root) -> pd.DataFrame:
    """Federated held-out test metrics (ADT, platinum, all test patients) of every pool x family x adjustment.

    One row per pool x family x adjustment x landmark x config (32 rows). A combination
    without a delivered metrics file keeps its row with ``delivered=False`` and empty metrics.
    """
    rows = []
    for pool in POOLS:
        for family in FAMILY_DIRS:
            for adjustment in ADJUSTMENTS:
                path = model_dir(root, pool, family, adjustment) / METRIC_FILES[family]
                found = pd.DataFrame(columns=["landmark_days", "config"])
                if path.is_file():
                    d = pd.read_csv(path)
                    needed = {"model", "cohort", "endpoint", "landmark_days", "config", "analysis_label",
                              "test_mean_auc_t", "n_test", "n_events_test"}
                    if missing := needed - set(d.columns):
                        raise ValueError(f"{path}: missing columns {sorted(missing)}")
                    found = d[d["analysis_label"].astype(str).str.lower().eq("adt")
                              & d["endpoint"].astype(str).str.lower().eq("platinum")
                              & d["cohort"].astype(str).str.lower().eq("all")
                              & d["model"].astype(str).str.lower().eq(family)
                              & d["landmark_days"].isin(LANDMARKS) & d["config"].isin(CONFIGS)]
                    if found.duplicated(["landmark_days", "config"]).any():
                        raise ValueError(f"{path}: duplicate landmark/config rows")
                    if adjustment == "without" and "adjust_only_mode" in found and \
                            not found["adjust_only_mode"].eq("drop").all():
                        raise ValueError(f"{path}: refit is not adjust_only_mode='drop'")
                for lm in LANDMARKS:
                    for config in CONFIGS:
                        hit = found[found["landmark_days"].eq(lm) & found["config"].eq(config)]
                        row = {"pool": pool, "model_family": family, "adjustment": adjustment,
                               "landmark_days": lm, "config": config, "delivered": path.is_file(),
                               "source": str(path.relative_to(root))}
                        for c in HELDOUT_COLUMNS:
                            row[c] = hit[c].iloc[0] if len(hit) and c in hit else np.nan
                        rows.append(row)
    out = pd.DataFrame(rows)
    auc = out["test_mean_auc_t"]
    if ((auc < 0) | (auc > 1)).any():
        raise ValueError("federated mean AUC(t) outside [0, 1]")
    return out


def transfer_table(with_metrics: pd.DataFrame, without_metrics: pd.DataFrame,
                   endpoints=FIGURE_ENDPOINTS) -> pd.DataFrame:
    """DFCI transfer metrics with (regular) and without (refit) adjustment terms, one row per cell."""
    frames = []
    for adjustment, d in (("with", with_metrics), ("without", without_metrics)):
        if d is None or d.empty:
            raise ValueError(f"no transfer metrics {adjustment} adjustment terms")
        d = d[d["model_family"].isin(FAMILY_DIRS) & d["endpoint"].isin(endpoints)
              & d["landmark_days"].isin(LANDMARKS) & d["config"].isin(CONFIGS)]
        keep = ["endpoint", "bundle", "model_family", "landmark_days", "config",
                *[c for c in TRANSFER_COLUMNS if c in d]]
        frames.append(d[keep].assign(adjustment=adjustment))
    out = pd.concat(frames, ignore_index=True)
    keys = ["model_family", "adjustment", "endpoint", "landmark_days", "config"]
    if out.duplicated(keys).any():
        raise ValueError("duplicate transfer rows: one bundle per family and adjustment expected")
    return out.sort_values(keys, kind="stable").reset_index(drop=True)


def paired_delta(scores_with: pd.DataFrame, scores_without: pd.DataFrame, *, n_bootstrap: int, seed: int,
                 endpoints=FIGURE_ENDPOINTS,
                 max_followup_days: int | None = fs.DEFAULT_MAX_FOLLOWUP_DAYS) -> pd.DataFrame:
    """Mean AUC(t) without minus with adjustment terms, per family x endpoint x landmark.

    Both scores are evaluated on the same patients, grid and stratified bootstrap
    resamples. Rows stay in the transfer frame's order, so the resamples (and the
    point estimates) are the ones ``evaluate_transfer`` used.
    """
    cols = [fs.ID_COL, "risk_score", fet.DURATION_COL, fet.EVENT_COL]
    rows = []
    for family in FAMILY_DIRS:
        for endpoint in endpoints:
            for lm in LANDMARKS:
                def pick(scores):
                    d = scores[scores["model_family"].eq(family) & scores["endpoint"].eq(endpoint)
                               & scores["landmark_days"].eq(lm) & scores["config"].eq("both")]
                    if d["bundle"].nunique() > 1:
                        raise ValueError(f"several {family} bundles for {endpoint} at day {lm}")
                    return d[cols]
                a, b = pick(scores_with), pick(scores_without)
                if a.empty or b.empty:
                    continue
                m = a.merge(b, on=fs.ID_COL, how="outer", suffixes=("_with", "_without"),
                            sort=False, indicator=True)
                if not m["_merge"].eq("both").all():
                    raise ValueError(f"{family} {endpoint} day {lm}: the two models scored different patients")
                for c in (fet.DURATION_COL, fet.EVENT_COL):
                    if not np.array_equal(m[f"{c}_with"].to_numpy(), m[f"{c}_without"].to_numpy()):
                        raise ValueError(f"{family} {endpoint} day {lm}: {c} differs between the two scorings")
                t = m[f"{fet.DURATION_COL}_with"].to_numpy(float)
                e = m[f"{fet.EVENT_COL}_with"].to_numpy(int)
                risks = {"with": m["risk_score_with"].to_numpy(float),
                         "without": m["risk_score_without"].to_numpy(float)}
                grid = fet.auc_horizon_grid(t, e, max_followup_days=max_followup_days)
                point = {k: fet.mean_auc(t, e, r, grid) for k, r in risks.items()}
                lo = hi = np.nan
                n_valid = 0
                if n_bootstrap > 0 and grid.size:
                    draws = fet.bootstrap_mean_auc(t, e, risks, grid, n_bootstrap, seed)
                    diff = draws["without"] - draws["with"]
                    n_valid = int(np.isfinite(diff).sum())
                    lo, hi = fet._ci(diff)
                rows.append({"model_family": family, "endpoint": endpoint, "landmark_days": lm,
                             "n_patients": len(m), "n_events": int(e.sum()),
                             "mean_auc_with": point["with"], "mean_auc_without": point["without"],
                             "delta_auc": point["without"] - point["with"], "delta_auc_lo": lo,
                             "delta_auc_hi": hi, "n_bootstrap_valid": n_valid})
    return pd.DataFrame(rows)


def export(out_dir, heldout: pd.DataFrame, transfer: pd.DataFrame, delta: pd.DataFrame, **metadata) -> dict:
    """Write the three aggregate tables, then figure_manifest.json (md5 per file) last."""
    from reviewer_v3 import write_figure_manifest   # federated_models/ is on sys.path in notebook 04

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in zip(FILES, (heldout, transfer, delta)):
        table.to_csv(out_dir / name, index=False)
    return write_figure_manifest(out_dir, list(FILES), figure=FIGURE, landmarks=list(LANDMARKS),
                                 config="both", endpoints=list(FIGURE_ENDPOINTS), primary=PRIMARY,
                                 **metadata)
