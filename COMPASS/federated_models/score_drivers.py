"""What drives the transferred XGBoost score (Supplementary Figure S10), as aggregate SHAP tables.

The frozen no-DFCI XGBoost Cox model (platinum-trained, "both" config, ADT day 180) is explained with
XGBoost's native TreeSHAP on the DFCI transfer risk sets of NEPC (tiers 1-3), strict AVPC and platinum.
Contributions are on the log-hazard (margin) scale: bias + the sum of a patient's contributions
reproduces the saved risk score, which ``explain`` checks for every patient.

**Flagged** means a score at or above the 80th percentile of the endpoint's eligible patients (ties
included). Two tables, one per figure row:

    score_driver_magnitude.csv   (a) mean |SHAP| per model input among flagged cases of each endpoint;
                                 the inputs with the largest value in any endpoint, ranked once.
    score_driver_gap.csv         (b) score gap by lab: for caught cases (flagged), missed cases (not
                                 flagged) and flagged patients without an event, the difference in mean
                                 contribution from all event-free patients. A lab sums all of its inputs.
                                 Rows add up to the gap in mean score (the bias cancels). 95% percentile
                                 bootstrap intervals resample patients within the four disjoint groups
                                 (caught, missed, flagged event-free, unflagged event-free); the reference
                                 is rebuilt from the last two in each draw.

Notebook 04 (manuscript) calls ``run`` with the transfer scores it holds and ``export`` writes both tables,
then figure_manifest.json, to ``<transfer no-DFCI>/score_drivers/``; figures/reviewer_supplements.R (group
``score_drivers``) draws supplement/S10_score_drivers.pdf. notebooks/testing/xgboost_case_shap.ipynb
(Section 9) builds the same tables from its own SHAP frames for a matplotlib preview.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _path in (str(_HERE), str(_HERE.parents[1])):   # reviewer_v3 (sibling) and survival_common (repo root)
    if _path not in sys.path:
        sys.path.insert(0, _path)

FIGURE = "S10_score_drivers"
OUTPUT_SUBDIR = "score_drivers"
MAGNITUDE_FILE = "score_driver_magnitude.csv"
GAP_FILE = "score_driver_gap.csv"
FAMILY, CONFIG, LANDMARK = "xgboost_cox", "both", 180
ENDPOINTS = ("nepc_t1_t2_t3", "avpc", "platinum")
QUANTILE = 0.80
N_BOOTSTRAP, MIN_N = 1000, 5
N_FEATURES, N_LABS = 12, 8      # rows of panels a and b; the strongest ALP and PSA labs are always in b
TOTAL, OTHER = "Score gap (total)", "All other inputs"
GAP_PARTS = {"All cases": ("Caught cases", "Missed cases"), "Caught cases": ("Caught cases",),
             "Missed cases": ("Missed cases",), "Flagged without event": ("Flagged without event",)}
EVENT_FREE = ("Flagged without event", "Unflagged without event")
FORCED_FAMILIES = ("Alkaline phosphatase", "PSA")

MAGNITUDE_COLUMNS = ["endpoint", "n_cases", "n_flagged_cases", "rank", "feature", "lab", "label",
                     "mean_abs_shap", "mean_shap", "pct_positive"]
GAP_COLUMNS = ["endpoint", "group", "n_group", "n_event_free", "row_type", "lab", "label", "mean_group",
               "mean_event_free", "difference", "ci_lo", "ci_hi"]

LAB_SHORT = {"Prostate specific Ag": "PSA", "Lactate dehydrogenase": "LDH", "Erythrocyte DistWidth": "RDW",
             "Alanine aminotransferase": "ALT", "Aspartate aminotransferase": "AST", "age": "Age"}
STAT_SHORT = {"mean": "mean", "min": "min", "max": "max", "last": "last", "delta": "change",
              "n_observations": "n obs.", "missing": "missing"}
_STAT = re.compile(r"__(mean|min|max|last|delta|n_observations)$")
_TAIL = re.compile(r"\s+(?:Enzymatic activity|Entitic|Mass volume|Moles volume|Units volume|volume in|"
                   r"in (?:Serum|Plasma|Blood|Red Blood|Urine)|by Automated)\b")
FEATURE_FAMILIES = (("PSA", ("prostate_specific", "psa")), ("Alkaline phosphatase", ("alkaline_phosphatase",)),
                    ("LDH", ("lactate_dehydrogenase", "ldh")))


# ----------------------------------------------------------------------------- names
def lab_name(feature: str) -> str:
    """The lab a model input belongs to: its name without the statistic or missing-indicator suffix."""
    return _STAT.sub("", str(feature).removesuffix("__missing"))


def feature_family(name: str) -> str:
    n = str(name).lower()
    if n == "age":
        return "Age"
    return next((family for family, prefixes in FEATURE_FAMILIES if n.startswith(prefixes)), "Other")


def short_lab(lab: str) -> str:
    """'Alkaline_phosphatase__Enzymatic_activity_volume__in_Serum_or_Plasma' -> 'Alkaline phosphatase'."""
    name = _TAIL.split(re.sub(r"_+", " ", str(lab)).strip())[0].strip()
    return LAB_SHORT.get(name, name)


def feature_label(feature: str) -> str:
    """'Alkaline phosphatase (max)', 'PSA (missing)', 'Age'."""
    feature = str(feature)
    stat = "missing" if feature.endswith("__missing") else (m.group(1) if (m := _STAT.search(feature)) else None)
    name = short_lab(lab_name(feature))
    return f"{name} ({STAT_SHORT[stat]})" if stat else name


def _unique_labels(keys, short):
    labels = {k: short(k) for k in keys}
    if len(set(labels.values())) < len(labels):      # a shortened name collides: keep the full name there
        seen = pd.Series(labels).duplicated(keep=False)
        labels = {k: re.sub(r"_+", " ", k).strip() if seen[k] else v for k, v in labels.items()}
    return labels


# ----------------------------------------------------------------------------- SHAP
def _ids(values) -> pd.Index:
    return pd.Index(pd.to_numeric(pd.Series(values)).astype("Int64").astype("string"), name="person_id")


def explain(local, lab_mapping, bundle, scores, endpoint, *, landmark=LANDMARK, exclusion="none",
            config=CONFIG, family=FAMILY, quantile=QUANTILE):
    """(frame, shap) for one endpoint's transfer risk set.

    frame: person_id index; event, duration_days, risk_score (the saved score), flagged.
    shap: person_id x model input, log-hazard contributions without the bias.
    Raises if the rebuilt risk set, outcomes or SHAP reconstruction differ from the saved scores.
    """
    from survival_common import federated_endpoint_transfer as fet, federated_scoring as fs
    from survival_common.federated_inference import select_model
    from reviewer_v3 import shap_frame

    s = scores[scores.endpoint.eq(endpoint) & scores.model_family.eq(family) & scores.landmark_days.eq(landmark)
               & scores.config.eq(config)]
    saved = s.assign(person_id=_ids(s.person_id)).set_index("person_id", verify_integrity=True)
    if saved.empty or not np.isfinite(saved.risk_score.astype(float)).all():
        raise ValueError(f"{endpoint} needs finite {family} transfer scores at day {landmark}")
    model = select_model(bundle, landmark, config)
    long, _ = fet.to_federated_long(local, endpoint, lab_mapping)
    long, _ = fs.apply_exclusion(long, exclusion)
    wide, _ = fs.build_landmark_frame(long, landmark)
    ids = _ids(wide[fs.ID_COL])
    if ids.hasnans or not ids.is_unique or len(ids) != len(saved) or not ids.isin(saved.index).all():
        raise ValueError(f"{endpoint} risk set differs from the saved transfer scores")
    d = saved.loc[ids, ["event", "duration_days", "risk_score"]].astype(float)
    if not (np.array_equal(d.event.to_numpy(), wide[fs.EVENT_COL].to_numpy(float)) and
            np.allclose(d.duration_days, wide[fs.DURATION_COL], rtol=0, atol=1e-6)):
        raise ValueError(f"{endpoint} outcomes differ from the saved transfer scores")
    d["event"] = d.event.astype(int)
    shap, design = shap_frame(wide, bundle, model)
    shap = shap.set_index("person_id", verify_integrity=True).loc[ids]
    design = design.set_index("person_id", verify_integrity=True)
    bias = shap.pop("bias").astype(float)
    shap.columns = design.columns                     # the booster may carry generic names; design order holds
    shap = shap.astype(float)
    error = (bias + shap.sum(axis=1, skipna=False) - d.risk_score).abs()
    if not np.isfinite(error).all() or error.max() > 1e-4:
        raise ValueError(f"{endpoint} SHAP does not reproduce the saved scores (max error {error.max():.3g})")
    d["flagged"] = d.risk_score.ge(d.risk_score.quantile(quantile))
    return d, shap


# ----------------------------------------------------------------------------- tables
def magnitude_table(explained, *, n_features=N_FEATURES, min_n=MIN_N) -> pd.DataFrame:
    """(a) Mean |SHAP| per input among each endpoint's flagged cases; the top inputs ranked across endpoints."""
    per = {}
    for ep, (d, shap) in explained.items():
        caught = d.event.eq(1) & d.flagged
        if caught.sum() >= min_n:
            x = shap[caught.to_numpy()]
            per[ep] = (pd.DataFrame({"mean_abs_shap": x.abs().mean(), "mean_shap": x.mean(),
                                     "pct_positive": 100 * x.gt(0).mean()}), int(d.event.sum()), int(caught.sum()))
    if not per:
        return pd.DataFrame(columns=MAGNITUDE_COLUMNS)
    strength = pd.concat([t.mean_abs_shap for t, *_ in per.values()], axis=1).max(axis=1)
    top = list(strength[strength > 0].sort_values(ascending=False).index[:n_features])
    labels = _unique_labels(top, feature_label)
    rows = [dict(endpoint=ep, n_cases=n, n_flagged_cases=k, rank=i + 1, feature=f, lab=lab_name(f),
                 label=labels[f], **t.loc[f].to_dict())
            for ep, (t, n, k) in per.items() for i, f in enumerate(top)]
    return pd.DataFrame(rows, columns=MAGNITUDE_COLUMNS)


def _lab_sums(shap):
    return shap.T.groupby(lab_name).sum().T


def _parts(d):
    case, flagged = d.event.eq(1).to_numpy(), d.flagged.to_numpy()
    return {"Caught cases": case & flagged, "Missed cases": case & ~flagged,
            "Flagged without event": ~case & flagged, "Unflagged without event": ~case & ~flagged}


def _group_means(values, parts):
    reference = values[parts[EVENT_FREE[0]] | parts[EVENT_FREE[1]]].mean()
    return {g: values[np.logical_or.reduce([parts[p] for p in members])].mean() - reference
            for g, members in GAP_PARTS.items() if sum(parts[p].sum() for p in members) >= MIN_N}


def gap_labs(explained, *, n_labs=N_LABS, min_n=MIN_N) -> list[str]:
    """Panel b rows: the labs with the largest group difference in any endpoint, plus the strongest ALP / PSA lab."""
    usable = {ep: x for ep, x in explained.items() if min(x[0].event.eq(1).sum(), x[0].event.eq(0).sum()) >= min_n}
    if not usable:
        return []
    strength = pd.concat([g.abs() for d, shap in usable.values()
                          for g in _group_means(_lab_sums(shap), _parts(d)).values()], axis=1).max(axis=1)
    ranked = list(strength.sort_values(ascending=False).index)
    forced = [next(lab for lab in ranked if feature_family(lab) == family)
              for family in FORCED_FAMILIES if any(feature_family(lab) == family for lab in ranked)]
    return [lab for lab in ranked if lab in {*ranked[:n_labs], *forced}]


def gap_table(explained, *, n_labs=N_LABS, n_bootstrap=N_BOOTSTRAP, seed=0, min_n=MIN_N) -> pd.DataFrame:
    """(b) Score gap by lab for caught / missed / flagged-without-event against all event-free patients."""
    labs = gap_labs(explained, n_labs=n_labs, min_n=min_n)
    labels = {**_unique_labels(labs, short_lab), OTHER: OTHER, TOTAL: TOTAL}
    out = []
    for ep, (d, shap) in explained.items():
        if min(d.event.eq(1).sum(), d.event.eq(0).sum()) < min_n:
            continue
        values = _lab_sums(shap)
        others = [c for c in values if c not in labs]
        values = values.reindex(columns=labs, fill_value=0.0).assign(
            **{OTHER: values[others].sum(axis=1), TOTAL: d.risk_score.to_numpy()})
        x, rng, parts = values.to_numpy(float), np.random.default_rng(seed), _parts(d)
        sizes = {p: int(m.sum()) for p, m in parts.items()}
        sums, draws = {}, {}
        for p, mask in parts.items():                 # resample patients within each disjoint group
            rows = x[mask]
            sums[p] = rows.sum(axis=0)
            draws[p] = (rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=n_bootstrap) @ rows
                        if len(rows) else np.zeros((n_bootstrap, x.shape[1])))
        def pooled(store, members):
            return sum(store[p] for p in members) / sum(sizes[p] for p in members)
        reference, reference_draws = pooled(sums, EVENT_FREE), pooled(draws, EVENT_FREE)
        n_event_free = sizes[EVENT_FREE[0]] + sizes[EVENT_FREE[1]]
        for group, members in GAP_PARTS.items():
            n = sum(sizes[p] for p in members)
            if n < min_n:
                continue
            mean = pooled(sums, members)
            point, boot = mean - reference, pooled(draws, members) - reference_draws
            if abs(point[:-1].sum() - point[-1]) > 1e-4:
                raise ValueError(f"{ep}, {group}: lab differences do not add up to the score gap")
            lo, hi = np.quantile(boot, [.025, .975], axis=0)
            for j, lab in enumerate(values.columns):
                out.append(dict(endpoint=ep, group=group, n_group=n, n_event_free=n_event_free,
                                row_type="total" if lab == TOTAL else "remainder" if lab == OTHER else "lab",
                                lab=lab, label=labels[lab], mean_group=mean[j], mean_event_free=reference[j],
                                difference=point[j], ci_lo=lo[j], ci_hi=hi[j]))
    return pd.DataFrame(out, columns=GAP_COLUMNS)


def run(local, lab_mapping, bundle, scores, *, endpoints=ENDPOINTS, landmark=LANDMARK, exclusion="none",
        n_bootstrap=N_BOOTSTRAP, seed=0):
    """(magnitude, gap) tables for the figure, from notebook 04's transfer scores and the frozen bundle."""
    explained = {ep: explain(local, lab_mapping, bundle, scores, ep, landmark=landmark, exclusion=exclusion)
                 for ep in endpoints}
    shared = None
    for ep, (d, _) in explained.items():              # one score per patient, whichever risk set holds them
        if shared is not None:
            common = shared.index.intersection(d.index)
            if not np.allclose(shared.loc[common], d.risk_score.loc[common], rtol=0, atol=1e-5):
                raise ValueError(f"{ep}: shared patients have inconsistent scores")
        shared = d.risk_score if shared is None else pd.concat([shared, d.risk_score[~d.index.isin(shared.index)]])
    return (magnitude_table(explained),
            gap_table(explained, n_bootstrap=n_bootstrap, seed=seed),
            {ep: (int(len(d)), int(d.event.sum())) for ep, (d, _) in explained.items()})


def export(out_dir, magnitude: pd.DataFrame, gap: pd.DataFrame, risk_sets: dict, *, n_bootstrap: int, seed: int,
           landmark: int = LANDMARK, **metadata) -> dict:
    """Write both tables, then figure_manifest.json (md5 per file) last."""
    from reviewer_v3 import write_figure_manifest

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if magnitude.empty or gap.empty:
        raise ValueError("No endpoint has enough flagged cases and event-free patients for Supplementary Figure S10")
    magnitude.to_csv(out_dir / MAGNITUDE_FILE, index=False)
    gap.to_csv(out_dir / GAP_FILE, index=False)
    return write_figure_manifest(
        out_dir, [MAGNITUDE_FILE, GAP_FILE], figure=FIGURE, landmarks=[int(landmark)], config=CONFIG,
        model_family=FAMILY, endpoints=list(dict.fromkeys(gap["endpoint"])),
        risk_sets={ep: {"n": n, "events": e} for ep, (n, e) in risk_sets.items()},
        flag_quantile=QUANTILE, n_bootstrap=int(n_bootstrap), seed=int(seed), min_n=MIN_N,
        n_features=N_FEATURES, n_labs=N_LABS, **metadata)
