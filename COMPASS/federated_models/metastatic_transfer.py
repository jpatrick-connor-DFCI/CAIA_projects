"""Transfer of the frozen no-DFCI models within metastatic cohorts (Supplementary Figure S7).

Mean AUC(t) of the platinum-trained elastic-net Cox, XGBoost and dynamic DeepHit models for platinum,
NEPC (tiers 1-3) and strict AVPC at ADT days 0 and 180, in four cohorts:

    Full                      every scored patient (the Figure 5a risk set)
    Metastatic (LLM)          compass_pipeline cohort ``metastatic_llm``: LLM metastatic disease anywhere
                              in the record
    Metastatic (ADT intent)   compass_pipeline cohort ``metastatic_adt``: medication-based ADT intent
    Metastatic at landmark    subgroup_transfer.landmark_subgroups: a dated metastasis on or before ADT
                              start + landmark (the only definition available at prediction time)

Nothing is refit. A cohort is a row subset of the endpoint x landmark risk set, with the federated week
grid rebuilt on it; intervals are a patient bootstrap stratified by event status. Elastic-net Cox and
XGBoost use the transfer scores notebook 04 already holds. DeepHit is scored once per endpoint x landmark
frame (CIF(h) at each grid week), since its per-week CIF is not in the saved scores. A cell with fewer
than ``MIN_EVENTS`` events keeps its counts only.

Notebook 04 (manuscript) calls ``cohort_members``, ``run`` and ``export``; ``export`` writes
metastatic_mean_auc.csv, then figure_manifest.json, to ``<transfer no-DFCI>/metastatic_transfer/``, which
figures/reviewer_supplements.R (group ``metastatic_transfer``) reads. No manuscript figure reads the
testing notebooks.

The alternative S7 (figures/alt_figure_run.R) uses two metastatic definitions instead of three, each the
union of the LLM and the ADT-intent evidence (``union_members``, ``UNION_COHORTS``):

    Metastatic any            on either list above, or metastatic at a landmark: the whole record
    Metastatic at landmark    by ADT start + landmark, a dated LLM metastasis or the first definitive
                              escalation drug of the ADT-intent classifier

``export_union`` writes that table to ``<transfer no-DFCI>/metastatic_transfer_union/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _path in (str(_HERE), str(_HERE.parents[1]), str(_HERE.parent / "pipeline")):
    if _path not in sys.path:                      # siblings, survival_common (repo root), compass_pipeline
        sys.path.insert(0, _path)

FIGURE = "S7_metastatic_transfer"
OUTPUT_SUBDIR = "metastatic_transfer"
TABLE_FILE = "metastatic_mean_auc.csv"
CONFIG = "both"
SCORE_FAMILIES = ("elastic_net_cox", "xgboost_cox")     # read from the transfer scores
DEEPHIT_FAMILY, DEEPHIT_ARM = "dynamic_deephit", "dynamic"
FAMILIES = (*SCORE_FAMILIES, DEEPHIT_FAMILY)
ENDPOINTS = ("platinum", "nepc_t1_t2_t3", "avpc")
LANDMARKS = (0, 180)
FULL, AT_LANDMARK = "Full", "Metastatic at landmark"
COHORT_LISTS = {"Metastatic (LLM)": "metastatic_llm", "Metastatic (ADT intent)": "metastatic_adt"}
COHORTS = (FULL, *COHORT_LISTS, AT_LANDMARK)
MIN_EVENTS = 10
# LLM label tables under the annotations root (override the root with LLM_ANNOTATIONS_DATA_PATH in notebook 04).
DEFAULT_LLM_ROOT = Path("/data/gusev/USERS/jpconnor/data/LLM_annotations")
MCRPC_LABELS = "LLM_disease_course/mcrpc_labels.parquet"     # met_date, is_mcrpc, mcrpc_date
AVPC_LABELS = "LLM_avpc/avpc_labels.parquet"                 # is_metastatic
N_BOOTSTRAP = 1000
# Alternative S7: two definitions, each LLM or ADT intent.
UNION_FIGURE = "S7_metastatic_transfer_union"
UNION_SUBDIR = "metastatic_transfer_union"
ANY = "Metastatic any"
UNION_COHORTS = (FULL, ANY, AT_LANDMARK)
COLUMNS = ["model_family", "landmark_days", "endpoint", "cohort", "n", "events", "mean_auc", "lower", "upper",
           "uno_c"]


def _ids(values) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors="raise").astype("Int64").astype("string").reset_index(drop=True)


def cohort_members(local, mcrpc_labels, avpc_labels, *, data_root=None, landmarks=LANDMARKS) -> dict:
    """{cohort: patient ids} for the list cohorts, and {landmark: ids} under ``AT_LANDMARK``.

    ``local`` needs DFCI_MRN and TREATMENT_ANCHOR_DATE; the label frames are the LLM mCRPC and AVPC
    label tables (met_date and is_metastatic). The list cohorts are the Stage-3 MRN lists.
    """
    import compass_pipeline as cp
    import reviewer_sources as src
    import subgroup_transfer as st

    members = {name: set(src.ids(src.read(cp.cohort_mrn_list_path(key, data_root=data_root))).person_id)
               for name, key in COHORT_LISTS.items()}
    meta = st.patient_frame(local[["DFCI_MRN", "TREATMENT_ANCHOR_DATE"]].drop_duplicates(), mcrpc_labels, avpc_labels)
    members[AT_LANDMARK] = {
        int(lm): set(st.landmark_subgroups(meta, lm).query('metastatic_at_landmark == "yes"').person_id)
        for lm in landmarks}
    return members


def union_members(local, members, *, data_root=None, landmarks=LANDMARKS) -> dict:
    """The two union cohorts, from ``cohort_members`` and the ADT-intent label file.

    ADT_INTENT itself reads the whole medication history and carries no date, so it cannot say who was
    metastatic at a landmark. Its dated evidence can: FIRST_DEFINITIVE_ESCALATION_DATE, the first taxane,
    mitoxantrone, radium-223, sipuleucel-T or estramustine. ARPIs and platinum are not in it (the
    classifier leaves both out, the second because it is the endpoint).
    """
    import compass_pipeline as cp
    import reviewer_sources as src

    anchor = src.one_patient(local[["DFCI_MRN", "TREATMENT_ANCHOR_DATE"]].drop_duplicates(),
                             ["TREATMENT_ANCHOR_DATE"], "longitudinal data")
    labels = src.one_patient(src.read(Path(cp.cohort_mrn_list_path("metastatic_adt", data_root=data_root)).parent
                                      / cp.ADT_INTENT_LABELS_FILENAME),
                             ["FIRST_DEFINITIVE_ESCALATION_DATE"], "ADT-intent labels")
    both = anchor.merge(labels, on="person_id", how="left", validate="one_to_one")
    # Calendar dates only: either column may mix plain dates and timestamps.
    escalation, start = (pd.to_datetime(both[column].astype("string").str.slice(0, 10), format="%Y-%m-%d")
                         for column in ("FIRST_DEFINITIVE_ESCALATION_DATE", "TREATMENT_ANCHOR_DATE"))
    days = (escalation - start).dt.days
    at = {int(lm): members[AT_LANDMARK][int(lm)] | set(both.person_id[days <= int(lm)]) for lm in landmarks}
    # Dated evidence counts towards "any" too, so the landmark cohorts are always inside it.
    return {ANY: set().union(*(members[name] for name in COHORT_LISTS), *at.values()), AT_LANDMARK: at}


def _score_frame(scores, endpoint, family, landmark) -> pd.DataFrame:
    """One model's patients (person_id, event, duration_days, risk_score) from the transfer scores."""
    d = scores[scores["endpoint"].eq(endpoint) & scores["model_family"].eq(family)
               & scores["landmark_days"].eq(landmark) & scores["config"].eq(CONFIG)]
    d = pd.DataFrame({"person_id": _ids(d["person_id"]),
                      "event": pd.to_numeric(d["event"]).to_numpy(),
                      "duration_days": pd.to_numeric(d["duration_days"]).to_numpy(float),
                      "risk_score": pd.to_numeric(d["risk_score"]).to_numpy(float)})
    if d.empty:
        raise ValueError(f"No {family} {CONFIG!r} scores for {endpoint} at day {landmark}")
    if d.person_id.duplicated().any():
        raise ValueError(f"Several {family} models for {endpoint} at day {landmark}; select one bundle")
    if d.isna().any().any() or not d.event.isin([0, 1]).all() or (d.duration_days <= 0).any():
        raise ValueError(f"{family} {endpoint} day {landmark}: invalid scores, durations or events")
    return d.assign(event=d.event.astype(int))


def _cohort_rows(frame, members, landmark, auc, *, min_events, cohorts=COHORTS) -> list[dict]:
    """One row per cohort; ``auc(keep)`` returns the metrics of the row subset ``keep``."""
    rows = []
    for cohort in cohorts:
        who = (None if cohort == FULL else members[AT_LANDMARK][int(landmark)] if cohort == AT_LANDMARK
               else members[cohort])
        keep = np.ones(len(frame), bool) if who is None else frame.person_id.isin(who).to_numpy()
        row = dict(cohort=cohort, n=int(keep.sum()), events=int(frame.event[keep].sum()))
        if row["events"] >= min_events:
            row.update(auc(keep))
        rows.append(row)
    return rows


def run(scores, local, lab_mapping, deephit_bundle, members, *, endpoints=ENDPOINTS, landmarks=LANDMARKS,
        score_families=SCORE_FAMILIES, exclusion="none", min_events=MIN_EVENTS, n_bootstrap=N_BOOTSTRAP,
        seed=0, cohorts=COHORTS) -> pd.DataFrame:
    """The S7 table: model family x landmark x endpoint x cohort.

    ``scores`` are notebook 04's transfer scores (``res["scores"]``), ``deephit_bundle`` the dynamic-arm
    DeepHit bundle it scored for Figure 5a (None leaves DeepHit out), ``members`` from ``cohort_members``
    (or ``union_members`` with ``cohorts=UNION_COHORTS``).
    """
    import reviewer_v3 as v3

    out = []
    for family in score_families:
        for landmark in landmarks:
            for endpoint in endpoints:
                frame = _score_frame(scores, endpoint, family, int(landmark))
                rows = _cohort_rows(frame, members, landmark,
                                    lambda keep: v3.auc_curve(frame[keep], n_bootstrap, seed)[0],
                                    min_events=min_events, cohorts=cohorts)
                out += [dict(model_family=family, landmark_days=int(landmark), endpoint=endpoint, **r) for r in rows]
    if deephit_bundle is not None:
        for landmark in landmarks:
            for endpoint in endpoints:
                frame, model, cif = v3.deephit_landmark_cif(local, deephit_bundle, endpoint, int(landmark),
                                                            lab_mapping, exclusion=exclusion, arm=DEEPHIT_ARM)
                rows = _cohort_rows(
                    frame, members, landmark,
                    lambda keep: v3.deephit_auc_curve(frame[keep], cif[keep], model, n_bootstrap, seed)[0],
                    min_events=min_events, cohorts=cohorts)
                out += [dict(model_family=DEEPHIT_FAMILY, landmark_days=int(landmark), endpoint=endpoint, **r)
                        for r in rows]
    return pd.DataFrame(out).reindex(columns=COLUMNS)


def full_cohort_check(table: pd.DataFrame, metrics: pd.DataFrame, *, atol: float = 1e-6) -> pd.DataFrame:
    """The Full rows next to notebook 04's transfer metrics (Figure 5a); they are the same estimate.

    ``metrics`` is ``transfer_metrics.csv`` (or the frame behind it). DeepHit is matched on its dynamic
    arm. Returns one row per family x endpoint x landmark with ``agrees``; a model missing from
    ``metrics`` is left out.
    """
    ref = metrics[metrics["config"].eq(CONFIG)]
    if "training_arm" in ref:
        ref = ref[ref["model_family"].ne(DEEPHIT_FAMILY) | ref["training_arm"].eq(DEEPHIT_ARM)]
    if "evaluation_horizon_days" in ref:
        ref = ref[ref["evaluation_horizon_days"].isna()]
    keys = ["model_family", "endpoint", "landmark_days"]
    ref = ref[[*keys, "n_patients", "mean_auc"]].rename(columns={"mean_auc": "mean_auc_fig5"})
    both = table[table["cohort"].eq(FULL)][[*keys, "n", "mean_auc"]].merge(ref, on=keys)
    both["agrees"] = both["n"].eq(both["n_patients"]) & np.isclose(
        both["mean_auc"], both["mean_auc_fig5"], rtol=0, atol=atol, equal_nan=True)
    return both


def export(out_dir, table: pd.DataFrame, *, n_bootstrap: int, seed: int, min_events: int = MIN_EVENTS,
           figure: str = FIGURE, cohorts=COHORTS, cohort_sources=None, **metadata) -> dict:
    """Write the aggregate table, then figure_manifest.json (md5 per file) last.

    Refuses a table without every family x endpoint x cohort x landmark cell the figure draws.
    """
    from reviewer_v3 import write_figure_manifest

    keys = ["model_family", "endpoint", "landmark_days", "cohort"]
    have = set(table[keys].itertuples(index=False, name=None))
    missing = sorted((f, e, lm, c) for f in FAMILIES for e in ENDPOINTS for lm in LANDMARKS for c in cohorts
                     if (f, e, lm, c) not in have)
    if missing or table.duplicated(keys).any():
        raise ValueError(f"Incomplete or duplicated S7 cells; missing {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / TABLE_FILE, index=False)
    return write_figure_manifest(
        out_dir, [TABLE_FILE], figure=figure, model_families=list(FAMILIES), endpoints=list(ENDPOINTS),
        cohorts=list(cohorts), landmarks=[int(x) for x in LANDMARKS], config=CONFIG,
        n_bootstrap=int(n_bootstrap), seed=int(seed), min_events=int(min_events),
        cohort_sources=cohort_sources or {**COHORT_LISTS, AT_LANDMARK: "subgroup_transfer.landmark_subgroups"},
        auc_method="KM-weighted IPCW mean AUC(t) on the federated week grid rebuilt in each cohort; DeepHit scores CIF(h)",
        auc_bootstrap="stratified (within event status) patient bootstrap, fixed cohort grid", **metadata)


def export_union(out_dir, table: pd.DataFrame, **kwargs) -> dict:
    """``export`` for the two-definition table (``run`` with ``cohorts=UNION_COHORTS``)."""
    return export(out_dir, table, figure=UNION_FIGURE, cohorts=UNION_COHORTS, cohort_sources={
        ANY: "metastatic_llm list, metastatic_adt list, or metastatic at a landmark",
        AT_LANDMARK: "subgroup_transfer.landmark_subgroups, or FIRST_DEFINITIVE_ESCALATION_DATE by the landmark"},
        **kwargs)
