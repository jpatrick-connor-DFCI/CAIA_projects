"""v2 inputs for the IHC LR / survival analysis (``notebooks/manuscript/05a_LR_for_IHC_v2.ipynb``).

Only the loader changes. :func:`load_oncopanel_ihc_v2` reads the v2 step-2 CSVs (``prostate_ihc/oncopanel_ihc_v2``)
and returns the same frame as :func:`ihc_lr.load_oncopanel_ihc`, so ``ihc_lr.build_ihc_frame`` / ``run_ihc_lr`` and
``ihc_survival`` run unchanged. The outcome keys keep their names; with v2 flags they mean:

* ``ihc_any``       -- matched report with >=1 lesional stain mention (unchanged definition, v2 stain rows).
* ``ne_marker_pos`` -- ``NE_pos_v2``: some part NE marker-positive (synaptophysin, chromogranin, INSM1, CD56, ASCL1,
                       NEUROD1, DLL3 or "neuroendocrine markers") **or** NE histology (small cell / NE carcinoma).
* ``ne_pos_ar_neg`` -- ``NE_pos_AR_neg_v2``: NE positive and AR-axis negative in the same part.
* ``ar_marker_neg`` -- ``AR_marker_neg_v2``: some part with an AR-axis marker (AR, PSA, NKX3.1, PSAP, PSMA, prostein,
                       HOXB13, "prostatic markers") negative and none strongly positive (weak / focal does not block).

A specimen is dated by its earliest lesional stain ``specimen_date``; a specimen with NE histology but no stain row
takes the histology part's date.
"""
from __future__ import annotations

import pandas as pd

from COMPASS.multivariable_models import ihc_lr as il

IHC_SOURCE_VERSION = "prostate-ihc-v2-part-level"
SPECIMEN_REQUIRED_V2 = [il.SOURCE_ID_COL, il.SPECIMEN_ID_COL, "path_matched", "collection_date", "NE_pos_v2",
                        "NE_marker_pos_v2", "NE_histology_v2", "AR_marker_neg_v2", "NE_pos_AR_neg_v2", "ARaxis_any_pos_v2"]
MARKER_COLUMNS_V2 = ['AR', 'PSA', 'NKX3.1', 'PSAP', 'PSMA', 'Prostein/P501S', 'HOXB13', 'Prostate markers (group)',
                     'Synaptophysin', 'Chromogranin', 'INSM1', 'CD56', 'ASCL1', 'NEUROD1', 'DLL3', 'NE markers (group)',
                     *[m for m in il.MARKER_COLUMNS if m not in ('AR', 'PSA', 'NKX3.1', 'PSAP', 'PSMA', 'Prostein/P501S',
                                                                  'Synaptophysin', 'Chromogranin', 'INSM1', 'CD56',
                                                                  'ASCL1', 'NEUROD1', 'DLL3')]]


def load_oncopanel_ihc_v2(specimen, long) -> pd.DataFrame:
    """One row per OncoPanel prostate specimen with the v2 outcome flags (same columns as ``il.load_oncopanel_ihc``)."""
    spec = il._read(specimen, "v2 OncoPanel specimen IHC table")
    lng = il._read(long, "v2 OncoPanel IHC long table")
    for df, req, what in ((spec, SPECIMEN_REQUIRED_V2, "specimen"), (lng, il.LONG_REQUIRED, "long")):
        missing = [c for c in req if c not in df.columns]
        if missing:
            raise ValueError(f"v2 OncoPanel {what} table lacks columns {missing}")
    if spec[il.SPECIMEN_ID_COL].isna().any() or spec[il.SPECIMEN_ID_COL].duplicated().any():
        raise ValueError(f"Missing or duplicate {il.SPECIMEN_ID_COL} in the v2 OncoPanel specimen table.")

    def flag(col):
        return il._as_bool(spec[col], col).to_numpy()

    out = pd.DataFrame({
        il.LOCAL_ID_COL: pd.to_numeric(spec[il.SOURCE_ID_COL], errors="raise").astype(int),
        il.SPECIMEN_ID_COL: spec[il.SPECIMEN_ID_COL].astype(str),
        "path_matched": il._as_bool(spec["path_matched"], "path_matched"),
    })
    target = lng["target"].astype(str)
    les = lng[target.eq("lesional")].copy()
    hist = lng[target.eq("histology")].copy()
    m = out["path_matched"]
    out["ihc_any"] = m & out[il.SPECIMEN_ID_COL].isin(les[il.SPECIMEN_ID_COL].astype(str))
    out["ne_marker_pos"] = m & flag("NE_pos_v2")
    out["ne_pos_ar_neg"] = m & flag("NE_pos_AR_neg_v2")
    out["ar_marker_neg"] = m & flag("AR_marker_neg_v2")
    out["ne_histology_only"] = out["ne_marker_pos"] & ~flag("NE_marker_pos_v2")
    out["ihc_phenotype"] = spec["ihc_phenotype_v2"].to_numpy() if "ihc_phenotype_v2" in spec.columns else None
    out["collection_date"] = il._dates(spec["collection_date"], "collection_date")

    def first_date(df):
        d = df.assign(specimen_date=il._dates(df["specimen_date"], "specimen_date"))
        return d.groupby(d[il.SPECIMEN_ID_COL].astype(str))["specimen_date"].min()

    sid = out[il.SPECIMEN_ID_COL]
    out["specimen_date"] = sid.map(first_date(les)) if len(les) else pd.NaT
    if len(hist):
        out["specimen_date"] = out["specimen_date"].fillna(sid.map(first_date(hist)))
    out["specimen_date"] = pd.to_datetime(out["specimen_date"])
    out.loc[~m, "specimen_date"] = pd.NaT

    has_hist = flag("NE_histology_v2")
    if (out["ar_marker_neg"] & ~out["ihc_any"]).any() or (out["ne_marker_pos"] & ~(out["ihc_any"] | has_hist)).any() \
            or (out["ne_pos_ar_neg"] & ~out["ne_marker_pos"]).any() or (out["ne_pos_ar_neg"] & ~out["ar_marker_neg"]).any():
        raise ValueError("Inconsistent v2 flags: AR marker-negative without a stain, NE positive without a stain or NE "
                         "histology, or NE+/AR- without NE positive and AR marker-negative.")
    return out


def marker_frequency_v2(specimen) -> pd.DataFrame:
    """Matched specimens per marker (pooled call across parts): stained, positive, weak-only, stained among NE positive."""
    spec = il._read(specimen, "v2 OncoPanel specimen IHC table")
    spec = spec[il._as_bool(spec["path_matched"], "path_matched")]
    ne = il._as_bool(spec["NE_pos_v2"], "NE_pos_v2")
    rows = []
    for mk in (c for c in MARKER_COLUMNS_V2 if c in spec.columns):
        call = spec[mk]
        if call.notna().sum() == 0:
            continue
        rows.append({"marker": mk, "specimens_stained": int(call.notna().sum()),
                     "specimens_positive": int(call.isin(["positive", "retained", "discordant"]).sum()),
                     "specimens_weak_only": int(call.eq("weak").sum()),
                     "stained_among_ne_pos": int((call.notna() & ne).sum())})
    cols = ["marker", "specimens_stained", "specimens_positive", "specimens_weak_only", "stained_among_ne_pos"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols].sort_values("specimens_stained", ascending=False).reset_index(drop=True)


def compare_v1_v2(v1_specimen, v2_specimen) -> dict:
    """v1 vs v2 flags on the same OncoPanel specimens: population check and cross-tabs (matched specimens)."""
    a = il._read(v1_specimen, "v1 OncoPanel specimen IHC table")
    b = il._read(v2_specimen, "v2 OncoPanel specimen IHC table")
    ids_a, ids_b = set(a[il.SPECIMEN_ID_COL].astype(str)), set(b[il.SPECIMEN_ID_COL].astype(str))
    mrn_a, mrn_b = set(a[il.SOURCE_ID_COL].astype(int)), set(b[il.SOURCE_ID_COL].astype(int))
    j = a.assign(**{il.SPECIMEN_ID_COL: a[il.SPECIMEN_ID_COL].astype(str)}).merge(
        b.assign(**{il.SPECIMEN_ID_COL: b[il.SPECIMEN_ID_COL].astype(str)}), on=il.SPECIMEN_ID_COL, suffixes=("_v1", "_v2"))
    matched_v1 = il._as_bool(j["path_matched_v1"], "path_matched")
    matched_v2 = il._as_bool(j["path_matched_v2"], "path_matched")
    population = pd.DataFrame([{
        "specimens_v1": len(ids_a), "specimens_v2": len(ids_b), "same_specimens": ids_a == ids_b,
        "patients_v1": len(mrn_a), "patients_v2": len(mrn_b), "same_patients": mrn_a == mrn_b,
        "same_path_matched": bool((matched_v1 == matched_v2).all()),
    }])
    jm = j[matched_v1 & matched_v2]
    v1_ar_low = il._as_bool(jm["ARaxis_any_neg"], "ARaxis_any_neg") & ~il._as_bool(jm["ARaxis_any_pos"], "ARaxis_any_pos")
    pairs = {"NE positive": (il._as_bool(jm["NE_any_pos"], "NE_any_pos"), il._as_bool(jm["NE_pos_v2"], "NE_pos_v2")),
             "AR marker-negative": (v1_ar_low, il._as_bool(jm["AR_marker_neg_v2"], "AR_marker_neg_v2")),
             "NE+/AR-": (il._as_bool(jm["NEPC_ihc"], "NEPC_ihc"), il._as_bool(jm["NE_pos_AR_neg_v2"], "NE_pos_AR_neg_v2"))}
    rows, xtabs = [], {}
    pid = jm[il.SOURCE_ID_COL + "_v1"].astype(int)
    for name, (v1, v2) in pairs.items():
        rows.append({"flag": name, "specimens_v1": int(v1.sum()), "specimens_v2": int(v2.sum()),
                     "both": int((v1 & v2).sum()), "v2_only": int((v2 & ~v1).sum()), "v1_only": int((v1 & ~v2).sum()),
                     "patients_v1": pid[v1].nunique(), "patients_v2": pid[v2].nunique()})
        xtabs[name] = pd.crosstab(v1.rename("v1"), v2.rename("v2"))
    return {"population": population, "flags": pd.DataFrame(rows), "crosstabs": xtabs}
