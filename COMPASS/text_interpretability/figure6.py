"""Desktop-derived lineage findings and continuous-score tests for Figure 6.

One parser and one post-landmark patient frame feed every descriptive percentage,
association and prediction analysis. No OncoPanel restriction or tail-only input.
The frozen score is evaluated, never retrained. Patient/report tables contain PHI.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

from . import lineage_regex as L

VERSION = "desktop-lineage-figure6-v2"
NE_MARKERS = {"SYP", "CHGA", "INSM1", "NE_MARKERS"}
MARKER_ROWS = [
    ("m_syp", "SYP", {"pos", "focal"}, "Synaptophysin positive"),
    ("m_chga", "CHGA", {"pos", "focal"}, "Chromogranin positive"),
    ("m_insm1", "INSM1", {"pos", "focal"}, "INSM1 positive"),
    ("m_ar_neg", "AR", {"neg"}, "AR negative"),
    ("m_ar_weak", "AR", {"focal"}, "AR weak/focal"),
    ("m_psa_neg", "PSA", {"neg"}, "PSA negative"),
    ("m_nkx_neg", "NKX3.1", {"neg"}, "NKX3.1 negative"),
    ("m_psap_neg", "PSAP", {"neg"}, "PSAP negative"),
    ("m_psma_neg", "PSMA", {"neg"}, "PSMA negative"),
]
BASE_FLAGS = ("ne_morph", "ne_stain_pos", "ne_stain_focal", "pr_neg", "pr_weak",
              "pr_discordant", "ar_neg", "ar_weak", "ihc_tested", "ne_tested",
              "full_panel", "any_no_origin", "ne_ihc_and_loss_same_part")
DERIVED_FLAGS = ("any", "ne_any", "ne_carcinoma", "ne_morph_only", "ne_focal_only",
                 "ne_ihc_positive", "pr_loss", "ar_loss", "ne_and_loss", "any_strict")
# key, label, family, definition. Definitions apply to all outputs, including ROC.
DEFINITIONS = [
    ("ihc_tested", "Lineage-panel IHC testing", "testing", "At least one AR, prostate-lineage or NE marker with an interpretable result in an eligible tumor part."),
    ("ne_tested", "NE IHC testing", "testing", "Synaptophysin, chromogranin, INSM1 or a generic NE-marker statement with an interpretable result; CD56/NSE excluded."),
    ("ne_ihc_positive", "NE-positive IHC (including focal/weak)", "testing", "At least one qualifying NE stain positive or focal/weak; morphology alone never qualifies."),
    ("any", "Any lineage finding", "lineage", "Any NE finding, prostate-lineage loss or AR loss."),
    ("ne_any", "Any NE finding", "lineage", "NE carcinoma morphology or positive/focal/weak NE IHC."),
    ("ne_carcinoma", "NE carcinoma signal", "lineage", "Explicit NE/small-cell carcinoma diagnosis or fully positive NE IHC; a signal, not a confirmed diagnosis from stains alone."),
    ("ne_morph", "NE carcinoma diagnosed", "lineage", "Affirmed NE/small-cell carcinoma diagnosis, excluding historical, negated, uncertain and other-primary statements."),
    ("ne_morph_only", "NE morphology without NE testing", "lineage", "NE carcinoma diagnosis and no NE marker result anywhere in the patient's window."),
    ("ne_stain_pos", "Fully positive NE IHC", "lineage", "A fully positive NE stain; explicit denial of NE carcinoma downgrades to focal/weak."),
    ("ne_focal_only", "Focal/weak NE finding only", "lineage", "Focal/weak NE IHC with no NE carcinoma diagnosis or fully positive NE IHC in the window."),
    ("pr_loss", "Prostate-lineage loss", "lineage", "All called prostate markers in a part negative or weak/focal, none fully positive; prostate-origin/full-panel and stain-reliability safeguards apply."),
    ("pr_neg", "Prostate markers all negative", "lineage", "At least one prostate marker called; all negative in the same eligible part."),
    ("pr_weak", "Prostate markers weak/focal only", "lineage", "At least one weak/focal prostate marker, none fully positive; no all-negative part elsewhere in the window."),
    ("ar_loss", "AR loss", "lineage", "AR negative or weak/focal, no fully positive AR in that part; safeguards apply."),
    ("ar_neg", "AR negative", "lineage", "AR called negative with no positive/focal result in the same eligible part."),
    ("ar_weak", "AR weak/focal only", "lineage", "AR weak/focal, no fully positive AR in that part; no AR-negative part elsewhere in the window."),
    ("any_strict", "Any finding, excluding weak/focal", "sensitivity", "NE morphology, fully positive NE IHC, all-negative prostate markers or negative AR."),
    ("any_no_origin", "Any finding, origin workups excluded", "sensitivity", "Any lineage finding on a part not flagged as an origin workup, or reviewer-confirmed NEPC."),
    ("pr_discordant", "Discordant prostate markers", "sensitivity", "Positive and negative/weak prostate markers in the same part; descriptive, not loss."),
    ("ne_and_loss", "NE finding and lineage/AR loss, ever", "sensitivity", "Patient has both in the window; may be different parts or dates."),
    ("ne_ihc_and_loss_same_part", "NE-positive IHC and loss, same part", "sensitivity", "Positive/focal NE IHC and prostate-lineage or AR loss in the same part."),
    *[(k, lab, "marker", f"{lab} in any eligible tumor part; NE positivity includes focal/weak; unreliable negatives excluded.")
      for k, _, _, lab in MARKER_ROWS],
]
MAIN_FINDINGS = ["any", "ne_any", "ne_carcinoma", "ne_morph_only", "ne_focal_only",
                 "pr_loss", "pr_neg", "pr_weak", "ar_loss", "ar_neg", "ar_weak"]
PREDICTION_FLAGS = {
    "ihc_tested": ("ihc_tested",),
    "ne_ihc_positive": ("ne_stain_pos", "ne_stain_focal"),
    "pr_loss": ("pr_neg", "pr_weak"),
    "ar_loss": ("ar_neg", "ar_weak"),
}
PREDICTION_OUTCOMES = tuple(PREDICTION_FLAGS)
PREDICTION_LABELS = {"ihc_tested": "Lineage-panel IHC testing", "ne_ihc_positive": "Documented NE-positive IHC",
                     "pr_loss": "Prostate-lineage loss", "ar_loss": "AR loss"}
PREDICTION_SHORT = {**PREDICTION_LABELS, "ihc_tested": "IHC testing", "ne_ihc_positive": "NE-positive IHC"}


def definition_table():
    return pd.DataFrame(DEFINITIONS, columns=["outcome", "label", "family", "definition"])


def prepare_scores(source, *, landmarks=(0, 180), endpoint="platinum", family="xgboost_cox",
                   config="both", tail_fraction=.20):
    """All finite scores in the extraction notebook's model/endpoint population.

    Cutoffs and SD are computed once per landmark, before any sensitivity subset.
    Ties stay together; if quintile cutoffs coincide no tails are assigned.
    """
    if not 0 < tail_fraction < .5:
        raise ValueError("tail_fraction must be between 0 and 0.5")
    raw = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, low_memory=False)
    required = {"person_id", "landmark_days", "risk_score", "model_family", "config", "endpoint"}
    if required - set(raw):
        raise ValueError(f"Scores missing columns: {sorted(required - set(raw))}")
    raw["landmark_days"] = pd.to_numeric(raw["landmark_days"], errors="raise")
    keep = (raw.model_family.eq(family) & raw.config.eq(config) & raw.endpoint.eq(endpoint)
            & raw.landmark_days.isin(landmarks))
    if "evaluation_horizon_days" in raw:
        keep &= raw.evaluation_horizon_days.isna()
    s = raw.loc[keep, ["person_id", "landmark_days", "risk_score"]].rename(columns={"person_id": "DFCI_MRN"})
    s["DFCI_MRN"] = pd.to_numeric(s.DFCI_MRN, errors="raise").astype("int64")
    if s.duplicated(["DFCI_MRN", "landmark_days"]).any():
        raise ValueError("Duplicate patient x landmark scores; select exactly one model arm")
    s["risk_score"] = pd.to_numeric(s.risk_score, errors="coerce")
    rows, audits = [], []
    for lm in landmarks:
        g = s[s.landmark_days.eq(lm)].copy()
        n_invalid = int((~np.isfinite(g.risk_score)).sum())
        g = g[np.isfinite(g.risk_score)].copy()
        if g.empty:
            raise ValueError(f"Landmark {lm}: no finite scores")
        mean, sd = g.risk_score.mean(), g.risk_score.std(ddof=0)
        lo, hi = g.risk_score.quantile([tail_fraction, 1 - tail_fraction])
        g["risk_z"] = (g.risk_score - mean) / sd if sd > 0 else 0.
        g["risk_percentile"] = g.risk_score.rank(pct=True, method="average")
        g["risk_group"] = "middle"
        if lo < hi:
            g.loc[g.risk_score.le(lo), "risk_group"] = "bottom"
            g.loc[g.risk_score.ge(hi), "risk_group"] = "top"
        audits.append(dict(landmark_days=lm, n_scored=len(g), n_invalid_score=n_invalid,
                           score_mean=mean, score_sd=sd, bottom_cutoff=lo, top_cutoff=hi,
                           n_bottom=int(g.risk_group.eq("bottom").sum()), n_top=int(g.risk_group.eq("top").sum()),
                           tail_note="" if lo < hi else "cutoffs coincide; tail percentages unavailable"))
        rows.append(g)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(audits)


def date_only(s):
    """Use report calendar date, consistent with the repo's IHC landmark clock."""
    return pd.to_datetime(s.astype("string").str.slice(0, 10), format="%Y-%m-%d", errors="coerce")


def load_anchors(source, ids):
    cols = ["DFCI_MRN", "TREATMENT_ANCHOR_DATE"]
    raw = source[cols].copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, usecols=cols)
    raw["DFCI_MRN"] = pd.to_numeric(raw.DFCI_MRN, errors="raise").astype("int64")
    raw = raw[raw.DFCI_MRN.isin(ids)].copy()
    raw["anchor_date"] = date_only(raw.TREATMENT_ANCHOR_DATE)
    raw = raw[["DFCI_MRN", "anchor_date"]].drop_duplicates()
    if raw.DFCI_MRN.duplicated().any():
        raise ValueError("Conflicting ADT anchors for scored patients")
    anchors = raw.set_index("DFCI_MRN").anchor_date.reindex(ids)
    if anchors.isna().any():
        raise ValueError(f"{int(anchors.isna().sum())} scored patients lack a valid ADT anchor")
    return anchors


def load_notes(path, ids):
    """Read original pathology source for all scored patients, not the tail-only JSON."""
    import polars as pl
    scan = pl.scan_parquet(path)
    required = {"DFCI_MRN", "EVENT_DATE", "RPT_TEXT"}
    names = set(scan.collect_schema().names())
    if required - names:
        raise ValueError(f"Pathology notes missing {sorted(required - names)}")
    columns = [c for c in ("DFCI_MRN", "RPT_ID", "EVENT_DATE", "PROC_DESC", "RPT_TEXT") if c in names]
    return (scan.select(columns).filter(pl.col("DFCI_MRN").cast(pl.Int64, strict=False).is_in(list(ids)))
            .collect().to_pandas())


def load_overrides(path=None):
    """Optional Desktop-format reviewer decisions; an explicit missing path is an error."""
    if path is None:
        return {}
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"note_rpt_id", "manual_status", "manual_lt_type"}
    if required - set(d):
        raise ValueError(f"Overrides missing {sorted(required - set(d))}")
    if d.note_rpt_id.str.strip().eq("").any() or d.note_rpt_id.str.strip().duplicated().any():
        raise ValueError("Missing or duplicate reviewer report IDs")
    if not d.manual_status.isin(["lt", "none", "nlt", "indeterminate"]).all():
        raise ValueError("Unknown manual_status")
    return {r["note_rpt_id"].strip(): r for r in d.to_dict("records")}


def part_findings(part, report_text):
    """Desktop part rules; all marker-based endpoints share this function."""
    _, flags, _, ctx = L.classify_part(part)
    if not ctx["tumor"] or flags["non_prostate_primary"]:
        return None
    markers = [m for m in L.extract_markers(part)
               if m["result"] in ("pos", "neg", "focal") and not L.NOT_INVOLVED.search(m["clause"])]
    ne = {m["result"] for m in markers if m["marker"] in NE_MARKERS}
    pr = {m["result"] for m in markers if m["group"] == "prost"}
    ar = {m["result"] for m in markers if m["group"] == "ar"}
    other = {m["result"] for m in markers if m["group"] == "other"}
    statements = [kind for kind, _ in L.ne_statements(part)]
    origin, report_origin = L.origin_flags(part), L.origin_flags(report_text)
    unreliable = bool(L.TECH_CAVEAT.search(report_text))
    full_panel = bool(ne and pr and ar)
    prostate_dx = (origin["prostate"] or report_origin["prostate"]) and not origin["uncertain"]
    # Other-primary exclusion is part-specific: another tumor elsewhere in the report
    # must not suppress prostate NE findings in this part.
    loss_ok = (full_panel or prostate_dx) and not unreliable
    ne_pos = "pos" in ne
    if ne_pos and ("negated" in statements or L.NE_FOCAL_STMT.search(part)):
        ne_pos, ne = False, ne | {"focal"}
    f = dict(ne_morph="affirmed" in statements, ne_stain_pos=ne_pos,
             ne_stain_focal="focal" in ne and not ne_pos,
             pr_neg=loss_ok and pr == {"neg"},
             pr_weak=loss_ok and "focal" in pr and "pos" not in pr,
             pr_discordant=bool(pr & {"neg", "focal"}) and "pos" in pr,
             ar_neg=loss_ok and ar == {"neg"},
             ar_weak=loss_ok and "focal" in ar and "pos" not in ar,
             ihc_tested=bool(ne or pr or ar), ne_tested=bool(ne), full_panel=full_panel,
             panel=("A" if ar else "") + ("P" if pr else "") + ("N" if ne else ""),
             unreliable_stains=unreliable, prostate_dx=prostate_dx,
             origin_workup=bool(other or L.ORIGIN_WORKUP.search(report_text)) and not L.LINEAGE_QUESTION.search(report_text))
    loss = any(f[k] for k in ("pr_neg", "pr_weak", "ar_neg", "ar_weak"))
    f["ne_ihc_and_loss_same_part"] = (f["ne_stain_pos"] or f["ne_stain_focal"]) and loss
    f["any_no_origin"] = not f["origin_workup"] and (f["ne_morph"] or f["ne_stain_pos"] or f["ne_stain_focal"] or loss)
    mk = defaultdict(set)
    for m in markers:
        if not (m["result"] == "neg" and unreliable):
            mk[m["marker"]].add(m["result"])
    for k, marker, wanted, _ in MARKER_ROWS:
        # Testing denominators include technically unreliable results; loss does not.
        f[k + "_tested"] = any(m["marker"] == marker for m in markers)
        f[k] = bool(mk[marker] & wanted)
    f["marker_evidence"] = json.dumps(markers, ensure_ascii=False)
    return f


MARKER_FLAGS = tuple(c for k, *_ in MARKER_ROWS for c in (k, k + "_tested"))
REPORT_FLAGS = (*BASE_FLAGS, *MARKER_FLAGS)


def classify_reports(notes, anchors, *, overrides=None):
    """Return report and eligible-part audit tables, including undated/prior reports."""
    notes = notes.copy()
    notes["DFCI_MRN"] = pd.to_numeric(notes.DFCI_MRN, errors="raise").astype("int64")
    notes = notes[notes.DFCI_MRN.isin(anchors.index)].copy()
    notes["RPT_TEXT"] = notes.RPT_TEXT.fillna("").astype(str)
    notes["note_date"] = date_only(notes.EVENT_DATE)
    for c in ("RPT_ID", "PROC_DESC"):
        if c not in notes:
            notes[c] = ""
        notes[c] = notes[c].fillna("").astype(str)
    notes = notes.drop_duplicates(["DFCI_MRN", "RPT_ID", "note_date", "PROC_DESC", "RPT_TEXT"]).reset_index(drop=True)
    notes["days_from_adt"] = (notes.note_date - notes.DFCI_MRN.map(anchors)).dt.days
    reports, parts = [], []
    overrides = overrides or {}
    for i, r in notes.iterrows():
        base = dict(report_key=i, DFCI_MRN=r.DFCI_MRN, RPT_ID=r.RPT_ID,
                    note_date=r.note_date, days_from_adt=r.days_from_adt)
        out = {**base, **dict.fromkeys(REPORT_FLAGS, False), "n_parts": 0,
               "manual_status": "", "excluded_reason": "", "RPT_TEXT": r.RPT_TEXT}
        override = overrides.get(r.RPT_ID)
        if override and override.get("DFCI_MRN") and str(override["DFCI_MRN"]) != str(r.DFCI_MRN):
            raise ValueError("Reviewer decision patient/report mismatch")
        if L.GENOMIC_PROC.search(r.PROC_DESC):
            out["excluded_reason"] = "genomic_or_lab_report"
        elif override and override["manual_status"] in ("none", "nlt"):
            out["manual_status"] = override["manual_status"]
            out["excluded_reason"] = "reviewer_excluded_report"
        else:
            text = L.clean(r.RPT_TEXT)
            for j, part in enumerate(L.split_parts(text)):
                f = part_findings(part, text)
                if f is None:
                    continue
                parts.append({**base, "part": j + 1, **f, "part_text": part})
                out["n_parts"] += 1
                for k in REPORT_FLAGS:
                    out[k] |= f[k]
            if override:
                out["manual_status"] = override["manual_status"]
                if override["manual_status"] == "lt" and override["manual_lt_type"] == "nepc":
                    out["ne_morph"] = out["any_no_origin"] = True
            if not out["n_parts"] and not out["ne_morph"]:
                out["excluded_reason"] = "no_eligible_tumor_part"
        reports.append(out)
    report_cols = ["report_key", "DFCI_MRN", "RPT_ID", "note_date", "days_from_adt", *REPORT_FLAGS,
                   "n_parts", "manual_status", "excluded_reason", "RPT_TEXT"]
    return pd.DataFrame(reports, columns=report_cols), pd.DataFrame(parts, columns=[
        *report_cols[:5], "part", *REPORT_FLAGS, "panel", "unreliable_stains", "prostate_dx",
        "origin_workup", "marker_evidence", "part_text"])


def build_patient_frame(scores, reports, *, max_days=3650):
    """Every scored patient stays in every main outcome, including no-note patients.

    Window: ADT + landmark < report date <= ADT + max_days. These are observed
    future/repeat findings, not incident transformation; prior findings are audited
    but do not remove patients. No clinical-event or OncoPanel filters are added.
    """
    if max_days <= scores.landmark_days.max():
        raise ValueError("Window end must be after every landmark")
    frames = []
    for lm, s in scores.groupby("landmark_days", sort=True):
        p = s.copy().set_index("DFCI_MRN")
        future = reports[reports.days_from_adt.gt(lm) & reports.days_from_adt.le(max_days)]
        prior = reports[reports.days_from_adt.le(lm)]
        agg = future.groupby("DFCI_MRN")[list(REPORT_FLAGS)].any()
        for k in REPORT_FLAGS:
            p[k] = p.index.map(agg[k]).fillna(False).astype(bool)
        p["n_reports_in_window"] = p.index.map(future.groupby("DFCI_MRN").size()).fillna(0).astype(int)
        p["n_undated_reports"] = p.index.map(reports[reports.days_from_adt.isna()].groupby("DFCI_MRN").size()).fillna(0).astype(int)
        for outcome, flags in PREDICTION_FLAGS.items():
            flags = list(flags)
            prior_ids = prior.loc[prior[flags].any(axis=1), "DFCI_MRN"]
            undated_ids = reports.loc[reports.days_from_adt.isna() & reports[flags].any(axis=1), "DFCI_MRN"]
            p["prior_" + outcome] = p.index.isin(prior_ids)
            p["undated_" + outcome] = p.index.isin(undated_ids)
            event = future[future[flags].any(axis=1)].groupby("DFCI_MRN").note_date.min()
            p["first_" + outcome + "_date"] = p.index.map(event)
        p["ne_ihc_positive"] = p.ne_stain_pos | p.ne_stain_focal
        p["ne_morph_only"] = p.ne_morph & ~p.ne_tested
        p["ne_carcinoma"] = p.ne_morph | p.ne_stain_pos
        p["ne_any"] = p.ne_morph | p.ne_ihc_positive
        p["ne_focal_only"] = p.ne_stain_focal & ~p.ne_carcinoma
        p["pr_loss"] = p.pr_neg | p.pr_weak
        p["ar_loss"] = p.ar_neg | p.ar_weak
        p["pr_weak"] &= ~p.pr_neg
        p["ar_weak"] &= ~p.ar_neg
        p["any"] = p.ne_any | p.pr_loss | p.ar_loss
        p["ne_and_loss"] = p.ne_any & (p.pr_loss | p.ar_loss)
        p["any_strict"] = p.ne_morph | p.ne_stain_pos | p.pr_neg | p.ar_neg
        if (p.ne_ihc_positive & ~p.ne_tested).any() or (p.ne_tested & ~p.ihc_tested).any():
            raise ValueError("Inconsistent nested testing/positivity definitions")
        frames.append(p.reset_index())
    return pd.concat(frames, ignore_index=True)


def fit_continuous(y, z, *, min_events=5):
    """Unpenalized binary logistic association; suppress sparse/separated estimates."""
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    out = dict(odds_ratio=np.nan, or_low=np.nan, or_high=np.nan, p_wald=np.nan,
               p_lrt=np.nan, coefficient=np.nan, se=np.nan, converged=False, fit_note="")
    if min(y.sum(), len(y) - y.sum()) < min_events:
        return {**out, "fit_note": f"fewer than {min_events} events or non-events"}
    if not np.isfinite(z).all() or np.std(z) == 0:
        return {**out, "fit_note": "nonfinite or constant score"}
    if z[y == 1].min() >= z[y == 0].max() or z[y == 0].min() >= z[y == 1].max():
        return {**out, "fit_note": "complete or quasi separation"}
    a = np.column_stack([np.ones(len(z)), z])
    def loss(b):
        eta = a @ b
        return np.sum(np.logaddexp(0, eta) - y * eta)
    def jac(b):
        return a.T @ (expit(a @ b) - y)
    b0 = np.array([np.log(y.mean() / (1 - y.mean())), 0.])
    fit = optimize.minimize(loss, b0, jac=jac, method="BFGS", options={"gtol": 1e-7, "maxiter": 200})
    b = fit.x
    prob = expit(a @ b)
    information = a.T @ (a * (prob * (1 - prob))[:, None])
    try:
        se = np.sqrt(np.linalg.inv(information)[1, 1])
    except np.linalg.LinAlgError:
        se = np.nan
    if (not fit.success and np.max(np.abs(jac(b))) > 1e-5) or abs(b[1]) > 15 or not np.isfinite(se) or se <= 0:
        return {**out, "fit_note": "separation, singular information or non-convergence"}
    bounds = b[1] + np.array([-1, 1]) * stats.norm.ppf(.975) * se
    if np.max(np.abs(bounds)) > 700:
        return {**out, "fit_note": "unbounded confidence interval"}
    return dict(odds_ratio=float(np.exp(b[1])), or_low=float(np.exp(bounds[0])), or_high=float(np.exp(bounds[1])),
                p_wald=float(2 * stats.norm.sf(abs(b[1] / se))),
                p_lrt=float(stats.chi2.sf(max(0, 2 * (loss(b0) - loss(b))), 1)),
                coefficient=float(b[1]), se=float(se), converged=True, fit_note="")


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    out[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1])
    return out


def percentage(k, n):
    if not n:
        return dict(n=k, N=n, pct=np.nan, pct_low=np.nan, pct_high=np.nan)
    rate, z = k / n, stats.norm.ppf(.975)
    d = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / d
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / d
    return dict(n=k, N=n, pct=100 * rate, pct_low=100 * (center - half), pct_high=100 * (center + half))


def association_table(patients, *, min_events=5):
    """Continuous OR is the test; high/low quintiles supply descriptive percentages."""
    rows = []
    for lm, p in patients.groupby("landmark_days", sort=True):
        for outcome, label, family, _ in DEFINITIONS:
            populations = {"all_scored": p}
            if family != "testing":
                populations.update(ihc_tested=p[p.ihc_tested], ne_tested=p[p.ne_tested], full_panel=p[p.full_panel])
            if family == "marker":
                populations["marker_tested"] = p[p[outcome + "_tested"]]
            if outcome == "ne_ihc_positive":
                populations.update(ihc_tested=p[p.ihc_tested], ne_tested=p[p.ne_tested])
            for pop, g in populations.items():
                row = dict(landmark_days=lm, population=pop, outcome=outcome, label=label, family=family,
                           n=len(g), events=int(g[outcome].sum()),
                           **fit_continuous(g[outcome], g.risk_z, min_events=min_events))
                for group, prefix in (("top", "high"), ("bottom", "low")):
                    q = g[g.risk_group.eq(group)]
                    row.update({prefix + "_" + k: v for k, v in percentage(int(q[outcome].sum()), len(q)).items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out["q_bh"] = out.groupby(["landmark_days", "population", "family"])["p_lrt"].transform(bh)
    return out


def prediction_tables(patients, *, n_bootstrap=500, seed=0):
    """Frozen raw-score AUC/ROC; stratified patient bootstrap within each landmark.

    No fitted LR probabilities are evaluated in-sample. Each patient occurs once
    per landmark; landmarks are never pooled into independent observations.
    """
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap cannot be negative")
    rows, curves = [], []
    for lm, p in patients.groupby("landmark_days", sort=True):
        for outcome in PREDICTION_OUTCOMES:
            populations = {"all_scored": p}
            if outcome == "ne_ihc_positive":
                populations["ne_tested"] = p[p.ne_tested]
            for pop, g in populations.items():
                y, x = g[outcome].to_numpy(int), g.risk_score.to_numpy(float)
                tags = dict(landmark_days=lm, population=pop, outcome=outcome)
                row = dict(**tags, n=len(g), events=int(y.sum()), auc=np.nan, auc_low=np.nan,
                           auc_high=np.nan, n_bootstrap_valid=0, note="")
                if len(np.unique(y)) != 2:
                    row["note"] = "requires events and non-events"
                else:
                    row["auc"] = roc_auc_score(y, x)
                    case, control = np.flatnonzero(y), np.flatnonzero(1 - y)
                    rng = np.random.default_rng(seed)
                    draws = []
                    for _ in range(n_bootstrap):
                        idx = np.r_[rng.choice(case, len(case), replace=True), rng.choice(control, len(control), replace=True)]
                        draws.append(roc_auc_score(y[idx], x[idx]))
                    row["n_bootstrap_valid"] = len(draws)
                    if len(draws) >= 10:
                        row["auc_low"], row["auc_high"] = np.percentile(draws, [2.5, 97.5])
                    else:
                        row["note"] = "fewer than 10 bootstrap draws; CI unavailable"
                    fpr, tpr, thresholds = roc_curve(y, x)
                    curves.extend({**tags, "fpr": f, "tpr": t, "threshold": h} for f, t, h in zip(fpr, tpr, thresholds))
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(curves, columns=["landmark_days", "population", "outcome", "fpr", "tpr", "threshold"])


def plot_associations(table, landmark, *, population="all_scored", outcomes=None):
    """Forest plot: continuous OR beside observed top/bottom-quintile percentages."""
    import matplotlib.pyplot as plt
    outcomes = MAIN_FINDINGS if outcomes is None else outcomes
    d = table[table.landmark_days.eq(landmark) & table.population.eq(population)].set_index("outcome").reindex(outcomes)
    fig, (ax, txt) = plt.subplots(1, 2, figsize=(13, max(3, .43 * len(d) + 1.7)), gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(len(d))
    ok = np.isfinite(d.odds_ratio) & d.or_low.gt(0)
    ax.errorbar(d.odds_ratio[ok], y[ok], xerr=np.vstack([d.odds_ratio[ok] - d.or_low[ok], d.or_high[ok] - d.odds_ratio[ok]]),
                fmt="o", color="#235789", capsize=3)
    ax.axvline(1, color=".6", linestyle="--")
    population_label = {"all_scored": "All scored patients", "ihc_tested": "Patients with lineage-panel IHC",
                        "ne_tested": "Patients with NE IHC", "full_panel": "Patients with a full panel",
                        "marker_tested": "Patients tested for each marker"}.get(population, population)
    ax.set(xscale="log", xlabel="Odds ratio per score SD (95% CI)", yticks=y, yticklabels=d.label,
           ylim=(len(d) - .5, -.8), title=f"ADT + {landmark} days · {population_label}")
    if not ok.any():
        ax.set_xlim(.1, 10)
    txt.set(xlim=(0, 1), ylim=ax.get_ylim())
    txt.axis("off")
    txt.text(.01, 1.02, "High quintile             Low quintile              Continuous p", transform=txt.transAxes, weight="bold")
    for i, (_, r) in enumerate(d.iterrows()):
        def count(prefix):
            n, N, pct = r[prefix + "_n"], r[prefix + "_N"], r[prefix + "_pct"]
            return f"{int(n)}/{int(N)} ({pct:.1f}%)" if N else "0/0 (unavailable)"
        txt.text(.01, i, count("high"), va="center")
        txt.text(.38, i, count("low"), va="center")
        txt.text(.76, i, f"{r.p_lrt:.3g}" if np.isfinite(r.p_lrt) else "not estimable", va="center")
    fig.tight_layout()
    return fig


def plot_predictions(summary, curves, landmark):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    labels = definition_table().set_index("outcome").label
    for ax, outcome in zip(axes.flat, PREDICTION_OUTCOMES):
        s = summary[summary.landmark_days.eq(landmark) & summary.population.eq("all_scored") & summary.outcome.eq(outcome)].iloc[0]
        c = curves[curves.landmark_days.eq(landmark) & curves.population.eq("all_scored") & curves.outcome.eq(outcome)]
        lab = f"AUC {s.auc:.2f} ({s.auc_low:.2f}–{s.auc_high:.2f})" if np.isfinite(s.auc_low) else f"AUC {s.auc:.2f}; CI unavailable"
        ax.plot(c.fpr, c.tpr, color="#235789", label=lab)
        ax.plot([0, 1], [0, 1], "--", color=".7")
        ax.set(xlabel="False-positive rate", ylabel="True-positive rate", xlim=(0, 1), ylim=(0, 1),
               title=f"{labels[outcome]}\n{int(s.events)}/{int(s.n)} patients · ADT + {landmark} d")
        ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def compiled_figure_data(associations, summary, *, landmarks=(0, 180), survival=None):
    """Pair the four all-scored endpoints; reject missing or inconsistent exports."""
    keys = ["outcome", "landmark_days"]
    wanted = pd.MultiIndex.from_product([PREDICTION_OUTCOMES, landmarks], names=keys)
    tables = []
    for name, table in (("associations", associations), ("prediction", summary)):
        d = table[table.population.eq("all_scored") & table.outcome.isin(PREDICTION_OUTCOMES)
                  & table.landmark_days.isin(landmarks)].copy()
        if d.duplicated(keys).any() or set(map(tuple, d[keys].to_numpy())) != set(wanted):
            raise ValueError(f"Missing or duplicate compiled-figure rows in {name}")
        tables.append(d.set_index(keys).reindex(wanted))
    association, prediction = tables
    if not np.array_equal(association[["n", "events"]].to_numpy(), prediction[["n", "events"]].to_numpy()):
        raise ValueError("Association and prediction populations/events disagree")
    out = association.join(prediction[["auc", "auc_low", "auc_high", "n_bootstrap_valid", "note"]]
                           .rename(columns={"note": "prediction_note"}))
    if survival is not None:
        s = survival[survival.population.eq("all_scored") & survival.outcome.isin(PREDICTION_OUTCOMES)
                     & survival.landmark_days.isin(landmarks)].copy()
        if s.duplicated(keys).any() or set(map(tuple, s[keys].to_numpy())) != set(wanted):
            raise ValueError("Missing or duplicate compiled-figure survival rows")
        s = s.set_index(keys).reindex(wanted)
        if not np.array_equal(s.n_scored.to_numpy(), association.n.to_numpy()):
            raise ValueError("Survival starting population differs from the binary population")
        if (s.n > s.n_scored).any() or (s.events > association.events).any() or (s.events > s.n).any():
            raise ValueError("Inconsistent survival population/event counts")
        out = out.join(s.drop(columns="population").add_prefix("tte_"))
    return out.reset_index()


def compiled_figure_caption(*, max_days=3650, tail_fraction=.20, include_survival=True):
    tail = f"{100 * tail_fraction:g}%"
    return (
        "Figure 6. Risk-score associations with subsequent IHC testing, documented NE-positive IHC, "
        "prostate-lineage loss and AR loss. "
        "All patients with finite frozen platinum-trained XGBoost scores are included at each ADT landmark; "
        "there is no OncoPanel or tested-patient restriction. "
        "(A) Unpenalized logistic odds ratios per score SD, with 95% Wald confidence intervals and "
        "two-sided likelihood-ratio p-values, use the full score distribution. P-values are nominal; "
        "the exported tables retain the prespecified family-specific BH q-values. Adjacent n/N (%) "
        f"describe the top and bottom {tail} of scores within each landmark; tied scores stay together. "
        "(B–E) ROC curves and AUCs evaluate the frozen raw score, with stratified patient-bootstrap "
        "95% confidence intervals, for lineage-panel IHC testing, NE-positive IHC, prostate-lineage loss "
        "and AR loss, respectively. "
        + ("(F) Time from each landmark to the first qualifying post-landmark report is analyzed using "
           "unpenalized cause-specific Cox regression on the continuous score, scaled by the same full-scored "
           "landmark SD as panel A. Hazard ratios have model-based 95% Wald intervals and nominal LRT p-values; "
           "these describe full-population association, not held-out fitted-Cox performance. Harrell's C-index "
           "evaluates the frozen raw score, with stratified patient-bootstrap 95% intervals. Follow-up ends at "
           f"the earliest of last contact, death or ADT + {max_days} days; an event on the censoring date counts. "
           "Patients with missing/nonpositive follow-up or undated qualifying reports are excluded and audited. "
           "Panel F reports events/analyzed patients; its counts can differ from panel A after censoring and "
           "exclusions. Prior positives are retained. Death is censored; this is not a competing-risk "
           "cumulative-incidence estimate. " if include_survival else "") +
        "IHC testing requires an interpretable AR, prostate-lineage or qualifying NE stain result in an "
        "eligible tumor part; Ki-67-only workups do not qualify. NE-positive IHC requires positive or "
        "focal/weak synaptophysin, chromogranin, INSM1 or a generic NE-marker statement; CD56/NSE and "
        "morphology-only diagnoses do not qualify. "
        "Prostate-lineage loss requires all called prostate markers in the same part to be negative or "
        "weak/focal, with none fully positive. AR loss requires negative or weak/focal AR with no fully "
        "positive AR in that part. Loss calls retain prostate-origin/full-panel and stain-reliability safeguards. "
        f"Reports must be dated strictly after the landmark and no later than ADT + {max_days} days. "
        "Prior findings do not exclude patients; these are future/repeat documented outcomes, not incident "
        "biological transformation. Testing opportunities and follow-up vary, and the binary analyses "
        "do not adjust for censoring or establish an association independent of testing."
    )


def plot_compiled_figure(associations, summary, curves, *, landmarks=(0, 180), tail_fraction=.20, survival=None):
    """Continuous associations, four ROCs and optional Cox/frozen-score C-index panel.

    Only all-scored rows are displayed. Landmark colors match manuscript Figure 6.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter

    data = compiled_figure_data(associations, summary, landmarks=landmarks, survival=survival)
    has_survival = survival is not None
    colors = {lm: ["#B58900", "#0072B2", "#009E73"][i % 3] for i, lm in enumerate(landmarks)}
    markers = {lm: ["o", "^", "s"][i % 3] for i, lm in enumerate(landmarks)}
    labels = PREDICTION_LABELS
    with plt.rc_context({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(13, 18 if has_survival else 13))
        outer = fig.add_gridspec(3 if has_survival else 2, 1,
                                height_ratios=[1, 2, 1] if has_survival else [1, 2], left=.045, right=.985,
                                bottom=.10 if has_survival else .13, top=.895 if has_survival else .86,
                                hspace=.40)
        top = outer[0].subgridspec(1, 3, width_ratios=[2.05, 1.3, 3.5], wspace=.06)
        label_ax, forest, table_ax = [fig.add_subplot(top[0, i]) for i in range(3)]
        y = np.arange(len(data), dtype=float) + np.repeat(np.arange(len(PREDICTION_OUTCOMES)) * .45, len(landmarks))
        for ax in (label_ax, forest, table_ax):
            ax.set_ylim(y[-1] + .55, -.65)
        for ax in (label_ax, table_ax):
            ax.set_xlim(0, 1)
            ax.axis("off")
        label_ax.text(0, 1.04, "Outcome / landmark\nEvents / all scored patients", transform=label_ax.transAxes,
                      weight="bold", fontsize=10)
        positions = (.01, .29, .57, .94)
        headers = (f"Top {100 * tail_fraction:g}% of scores", f"Bottom {100 * tail_fraction:g}%",
                   "OR (95% CI)", "P (LRT)")
        for x, h in zip(positions, headers):
            table_ax.text(x, 1.04, h, transform=table_ax.transAxes, weight="bold", fontsize=9,
                          ha="right" if x == positions[-1] else "left")
        forest.axvline(1, color=".65", linestyle="--", linewidth=1)
        for i, r in data.iterrows():
            color, marker = colors[r.landmark_days], markers[r.landmark_days]
            short = PREDICTION_SHORT[r.outcome]
            label_ax.text(0, y[i] - .22, f"{short} · day {int(r.landmark_days)}", weight="bold", va="center")
            label_ax.text(0, y[i] + .30, f"{int(r.events):,}/{int(r.n):,} patients", color=".35", fontsize=9, va="center")
            finite = np.isfinite([r.odds_ratio, r.or_low, r.or_high]).all() and r.or_low > 0
            if finite:
                forest.errorbar(r.odds_ratio, y[i], xerr=[[r.odds_ratio - r.or_low], [r.or_high - r.odds_ratio]],
                                fmt=marker, color=color, markersize=7, capsize=3, linewidth=1.5)
            for x, prefix in zip(positions[:2], ("high", "low")):
                n, N, pct = r[prefix + "_n"], r[prefix + "_N"], r[prefix + "_pct"]
                value = f"{int(n):,}/{int(N):,} ({pct:.1f}%)" if N else "Unavailable"
                table_ax.text(x, y[i], value, va="center", fontsize=9)
            estimate = f"{r.odds_ratio:.2f} ({r.or_low:.2f}–{r.or_high:.2f})" if finite else "Not estimable"
            table_ax.text(positions[2], y[i], estimate, va="center", fontsize=9)
            p = "<0.001" if r.p_lrt < .001 else f"{r.p_lrt:.3f}" if np.isfinite(r.p_lrt) else "—"
            table_ax.text(positions[3], y[i], p, va="center", ha="right", fontsize=9)
        forest.set_xscale("log")
        finite_bounds = data[["or_low", "or_high"]].to_numpy().ravel()
        finite_bounds = finite_bounds[np.isfinite(finite_bounds) & (finite_bounds > 0)]
        low = min(.8, finite_bounds.min() * .9) if len(finite_bounds) else .5
        high = max(2., finite_bounds.max() * 1.1) if len(finite_bounds) else 2.
        forest.set_xlim(low, high)
        ticks = [v for v in (.1, .25, .5, .75, 1, 1.5, 2, 3, 5, 10) if low <= v <= high]
        forest.xaxis.set_major_locator(FixedLocator(ticks))
        forest.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        forest.minorticks_off()
        forest.set(yticks=[], xlabel="OR per score SD")
        for side in ("left", "right", "top"):
            forest.spines[side].set_visible(False)
        fig.text(.045, .98 if has_survival else .965, "Subsequent IHC testing and documented lineage findings", fontsize=16, weight="bold")
        fig.text(.045, .945 if has_survival else .925, "A  Continuous-score associations in all scored patients", fontsize=12, weight="bold")
        bottom = outer[1].subgridspec(2, 2, wspace=.30, hspace=.40)
        for j, outcome in enumerate(PREDICTION_OUTCOMES):
            ax = fig.add_subplot(bottom[j // 2, j % 2])
            for lm in landmarks:
                row = data[data.outcome.eq(outcome) & data.landmark_days.eq(lm)].iloc[0]
                c = curves[curves.population.eq("all_scored") & curves.outcome.eq(outcome) & curves.landmark_days.eq(lm)]
                if np.isfinite(row.auc) and c.empty:
                    raise ValueError(f"Missing ROC curve for {outcome}, landmark {lm}")
                value = f"{row.auc:.2f} ({row.auc_low:.2f}–{row.auc_high:.2f})" if np.isfinite(row.auc_low) else (
                    f"{row.auc:.2f}; CI unavailable" if np.isfinite(row.auc) else "unavailable")
                ax.plot(c.fpr, c.tpr, color=colors[lm], linewidth=1.8,
                        linestyle="-" if lm == landmarks[0] else "--",
                        label=f"Day {lm}: {value}")
            ax.plot([0, 1], [0, 1], linestyle=":", color=".65", linewidth=1)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate")
            ax.set_title(f"{'BCDE'[j]}  {labels[outcome]}", loc="left", weight="bold", pad=12)
            ax.legend(loc="lower right", title="Frozen-score AUC (95% CI)", frameon=False, fontsize=9, title_fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
        if has_survival:
            grid = outer[2].subgridspec(1, 3, width_ratios=[2.05, 1.3, 3.5], wspace=.06)
            labels_ax, hr_ax, values_ax = [fig.add_subplot(grid[0, i]) for i in range(3)]
            for ax in (labels_ax, hr_ax, values_ax):
                ax.set_ylim(y[-1] + .55, -.65)
            for ax in (labels_ax, values_ax):
                ax.set_xlim(0, 1)
                ax.axis("off")
            labels_ax.text(0, 1.23, "F  Time to first post-landmark finding", transform=labels_ax.transAxes,
                           fontsize=12, weight="bold")
            labels_ax.text(0, 1.04, "Outcome / landmark\nEvents / analyzed patients", transform=labels_ax.transAxes,
                           fontsize=10, weight="bold")
            for x, header in ((.01, "Cox HR (95% CI)"), (.43, "P (LRT)"), (.62, "Harrell C (95% CI)")):
                values_ax.text(x, 1.04, header, transform=values_ax.transAxes, fontsize=9, weight="bold")
            hr_ax.axvline(1, color=".65", linestyle="--", linewidth=1)
            for i, r in data.iterrows():
                short = PREDICTION_SHORT[r.outcome]
                labels_ax.text(0, y[i] - .22, f"{short} · day {int(r.landmark_days)}", weight="bold", va="center")
                labels_ax.text(0, y[i] + .30, f"{int(r.tte_events):,}/{int(r.tte_n):,} patients", color=".35", fontsize=9, va="center")
                finite = np.isfinite([r.tte_hr_per_sd, r.tte_hr_low, r.tte_hr_high]).all() and r.tte_hr_low > 0
                if finite:
                    hr_ax.errorbar(r.tte_hr_per_sd, y[i],
                                   xerr=[[r.tte_hr_per_sd - r.tte_hr_low], [r.tte_hr_high - r.tte_hr_per_sd]],
                                   fmt=markers[r.landmark_days], color=colors[r.landmark_days], markersize=7,
                                   capsize=3, linewidth=1.5)
                estimate = f"{r.tte_hr_per_sd:.2f} ({r.tte_hr_low:.2f}–{r.tte_hr_high:.2f})" if finite else "Not estimable"
                p = "<0.001" if r.tte_p_lrt < .001 else f"{r.tte_p_lrt:.3f}" if np.isfinite(r.tte_p_lrt) else "—"
                c = (f"{r.tte_c_index:.2f} ({r.tte_c_low:.2f}–{r.tte_c_high:.2f})" if np.isfinite(r.tte_c_low) else
                     f"{r.tte_c_index:.2f}; CI unavailable" if np.isfinite(r.tte_c_index) else "Not estimable")
                for x, value in ((.01, estimate), (.43, p), (.62, c)):
                    values_ax.text(x, y[i], value, va="center", fontsize=9)
            bounds = data[["tte_hr_low", "tte_hr_high"]].to_numpy().ravel()
            bounds = bounds[np.isfinite(bounds) & (bounds > 0)]
            low = min(.8, bounds.min() * .9) if len(bounds) else .5
            high = max(2., bounds.max() * 1.1) if len(bounds) else 2.
            hr_ax.set(xscale="log", xlim=(low, high), yticks=[], xlabel="Hazard ratio per score SD")
            hr_ax.xaxis.set_major_locator(FixedLocator([v for v in (.1, .25, .5, .75, 1, 1.5, 2, 3, 5, 10) if low <= v <= high]))
            hr_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            hr_ax.minorticks_off()
            hr_ax.spines[["left", "right", "top"]].set_visible(False)
        fig.text(.045, .045 if has_survival else .065, "NE-positive IHC includes focal/weak staining; morphology-only diagnoses do not qualify.", fontsize=9, color=".3")
        fig.text(.045, .027 if has_survival else .041, "Outcomes reflect documented testing and findings after each landmark; testing opportunities and follow-up vary.", fontsize=9, color=".3")
    return fig


# Manuscript Figure 6 v2 (COMPASS/figures/reviewer_supplements.R, group ihc_validation_v2) reads these.
FIGURE_V2_FILES = ("figure6_compiled_data.csv", "roc_points.csv")


def write_figure_manifest(directory, *, landmarks, caption, **metadata):
    """figure_manifest.json for the R Figure 6 v2 renderer: md5 of each aggregate file, written last.

    Only aggregate tables are listed; the private/ audits are never read by the figure pipeline.
    """
    directory = Path(directory)
    missing = [f for f in FIGURE_V2_FILES if not (directory / f).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Figure 6 v2 inputs in {directory}: {missing}")
    def md5(path):
        digest = hashlib.md5()
        with Path(path).open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    manifest = {"schema_version": 1, "status": "complete", "figure": "06_ihc_validation_v2",
                "landmarks": [int(x) for x in landmarks], "caption": caption, **metadata,
                "files": [{"name": f, "md5": md5(directory / f)} for f in FIGURE_V2_FILES]}
    temporary = directory / "figure_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, default=str))
    temporary.replace(directory / "figure_manifest.json")
    return manifest


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
